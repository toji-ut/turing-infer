//! Command-line text generation and chat. Text goes to stdout, statistics to stderr.
use std::io::{BufRead, IsTerminal, Read, Write, stderr, stdin, stdout};
use std::time::Instant;
use turing_infer::engine::{Engine, MAX_TRY, PinnedLogits};
use turing_infer::gguf::{Error, Gguf};
use turing_infer::gpu;
use turing_infer::sampler::{Params, Sampler};
use turing_infer::tokenizer::{TextStream, Tokenizer};

const USAGE: &str = "\
Usage: turing-infer -m MODEL.gguf [options]

Without -p it starts a chat, or answers standard input if that is not a terminal.

  -m, --model FILE         Qwen3 or Qwen3.5 GGUF in Q8_0 or Q4_0
  -p, --prompt TEXT        answer one message and exit
      --raw                continue the text as is, without the chat format
  -s, --system TEXT        system message
      --think              let the model reason before answering
  -n, --max-tokens N       most tokens to generate per answer (default 1024)
  -c, --ctx N              context length (default 4096)
  -t, --temperature T      0 always picks the most likely token (default 0.7)
      --top-k N            default 20, 0 disables
      --top-p P            default 0.8, 1 disables
      --min-p P            default 0 (disabled)
      --repeat-penalty R   default 1 (disabled)
      --presence-penalty R default 0 (disabled)
      --seed N             default 0
      --guesses N          most tokens to guess per step if the model has a drafting layer, 0 to 7
                           (default 7); does not change which tokens are likely, only the speed
      --confidence P       stop guessing when all guesses are right with less than this
                           probability (default 0.4)
      --guess-vocab N      guess only among the first N tokens of the vocabulary, which are
                           the most common ones (default 32000)
      --ignore-eos         keep generating after the end of the answer (for benchmarks)
      --json               print statistics as one JSON line";

struct Options {
    model: String,
    prompt: Option<String>,
    raw: bool,
    system: Option<String>,
    think: bool,
    max_tokens: usize,
    ctx: usize,
    ignore_eos: bool,
    json: bool,
    sampling: Params,
    guesses: usize,
    guess_vocab: usize,
    confidence: f32,
}

fn parse() -> Result<Options, Error> {
    let mut o = Options {
        model: String::new(),
        prompt: None,
        raw: false,
        system: None,
        think: false,
        max_tokens: 1024,
        ctx: 4096,
        ignore_eos: false,
        json: false,
        sampling: Params::default(),
        guesses: 7,
        confidence: 0.4,
        guess_vocab: 32000,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "-m" | "--model" => o.model = value()?,
            "-p" | "--prompt" => o.prompt = Some(value()?),
            "--raw" => o.raw = true,
            "-s" | "--system" => o.system = Some(value()?),
            "--think" => o.think = true,
            "-n" | "--max-tokens" => o.max_tokens = value()?.parse()?,
            "-c" | "--ctx" => o.ctx = value()?.parse()?,
            "-t" | "--temperature" => o.sampling.temperature = value()?.parse()?,
            "--top-k" => o.sampling.top_k = value()?.parse()?,
            "--top-p" => o.sampling.top_p = value()?.parse()?,
            "--min-p" => o.sampling.min_p = value()?.parse()?,
            "--repeat-penalty" => o.sampling.repeat_penalty = value()?.parse()?,
            "--presence-penalty" => o.sampling.presence_penalty = value()?.parse()?,
            "--seed" => o.sampling.seed = value()?.parse()?,
            "--guesses" => o.guesses = value()?.parse()?,
            "--confidence" => o.confidence = value()?.parse()?,
            "--guess-vocab" => o.guess_vocab = value()?.parse()?,
            "--ignore-eos" => o.ignore_eos = true,
            "--json" => o.json = true,
            _ => return Err(format!("unknown option {a}\n\n{USAGE}").into()),
        }
    }
    if o.guesses >= MAX_TRY {
        return Err(format!("--guesses is at most {}", MAX_TRY - 1).into());
    }
    if o.model.is_empty() {
        return Err(format!("no model given\n\n{USAGE}").into());
    }
    Ok(o)
}

struct Session {
    engine: Engine,
    tokenizer: Tokenizer,
    sampler: Sampler,
    logits: PinnedLogits,
    o: Options,
}

impl Session {
    /// Processes `prompt` and prints the continuation. Returns the generated tokens without the
    /// final end-of-text token. The caller may later truncate the context to the first `keep`
    /// tokens of the prompt.
    fn generate(&mut self, prompt: &[u32], keep: usize) -> Result<Vec<u32>, Error> {
        let room = self
            .o
            .ctx
            .saturating_sub(self.engine.position() + prompt.len());
        if room == 0 {
            return Err(format!(
                "the prompt does not fit into {} tokens; see --ctx",
                self.o.ctx
            )
            .into());
        }
        let end = [self.tokenizer.eos, self.tokenizer.special("<|endoftext|>")?];
        let greedy = self.sampler.is_greedy();
        let (mut out, mut text) = (vec![], TextStream::default());
        let start = Instant::now();
        if keep > 0 && self.engine.cfg.delta.is_some() {
            self.engine.prompt(&prompt[..keep])?;
            self.engine.checkpoint()?;
            self.engine.prompt(&prompt[keep..])?;
        } else {
            self.engine.prompt(prompt)?;
        }
        let mut token = if greedy {
            self.engine.greedy_token()?
        } else {
            self.engine.logits_into(&mut self.logits)?;
            self.sampler.sample(self.logits.as_slice()?)
        };
        let first = start.elapsed();
        let (mut guessed, mut right) = (0, 0);
        let drafts = self.o.guesses > 0 && self.engine.can_draft();
        // The last position needs no step after it, so `room` tokens fit.
        let limit = self.o.max_tokens.min(room);
        while out.len() < limit && (self.o.ignore_eos || !end.contains(&token)) {
            self.sampler.accept(token);
            out.push(token);
            print!("{}", text.push(self.tokenizer.bytes(token)));
            stdout().flush()?;
            let left = limit - out.len();
            if left == 0 {
                break;
            }
            if !drafts {
                if !greedy {
                    self.engine.set_token(token)?;
                }
                self.engine.step()?;
                token = if greedy {
                    self.engine.greedy_token()?
                } else {
                    self.engine.logits_into(&mut self.logits)?;
                    self.sampler.sample(self.logits.as_slice()?)
                };
                continue;
            }
            // A guess is kept if it is what the model's own logits lead to, so the result has the
            // same distribution as without guesses.
            let guesses = self.o.guesses.min(left - 1);
            let c = (self.engine).speculate(token, guesses, self.o.confidence, !greedy)?;
            let vocab = c.logits.len() / c.tokens.len();
            guessed += c.tokens.len() - 1;
            let mut kept = 1;
            loop {
                token = match greedy {
                    true => c.best[kept - 1],
                    false => (self.sampler).sample(&c.logits[(kept - 1) * vocab..kept * vocab]),
                };
                let stop = end.contains(&token) && !self.o.ignore_eos;
                if stop || c.tokens.get(kept) != Some(&token) {
                    break;
                }
                self.sampler.accept(token);
                out.push(token);
                print!("{}", text.push(self.tokenizer.bytes(token)));
                kept += 1;
            }
            stdout().flush()?;
            self.engine.accept(kept)?;
            right += kept - 1;
        }
        self.engine.synchronize()?;
        println!();
        let total = start.elapsed();
        let rate = (out.len().max(1) - 1) as f64 / (total - first).as_secs_f64();
        if self.o.json {
            let j = serde_json::json!({"prompt_tokens": prompt.len(), "generated_tokens": out.len(),
                "first_token_ms": first.as_secs_f64() * 1e3, "decode_tokens_per_s": rate,
                "guessed_tokens": guessed, "right_guesses": right,
                "context_used": self.engine.position()});
            eprintln!("{j}");
        } else if stderr().is_terminal() {
            eprintln!(
                "\x1b[2m[{} prompt tokens, first token after {:.0} ms, {} tokens at {rate:.0}/s, context {}/{}]\x1b[0m",
                prompt.len(),
                first.as_secs_f64() * 1e3,
                out.len(),
                self.engine.position(),
                self.o.ctx
            );
        }
        Ok(out)
    }

    /// One message in Qwen's chat format. The text cannot contain control tokens.
    fn message(&self, role: &str, text: &str) -> Result<Vec<u32>, Error> {
        let t = &self.tokenizer;
        let mut v = vec![t.special("<|im_start|>")?];
        v.extend(t.encode(&format!("{role}\n{text}"), false)?);
        v.push(t.special("<|im_end|>")?);
        v.extend(t.encode("\n", false)?);
        Ok(v)
    }

    /// Answers one user message. With `more` to come, the context then holds the conversation as
    /// Qwen's template would render it, which drops the reasoning of earlier answers.
    fn answer(&mut self, user: &str, more: bool) -> Result<(), Error> {
        let mut prompt = vec![];
        if let (0, Some(s)) = (self.engine.position(), self.o.system.clone()) {
            prompt = self.message("system", &s)?;
        }
        prompt.extend(self.message("user", user)?);
        let (keep, start) = (prompt.len(), self.engine.position());
        // Qwen3.5 expects the opening tag from the prompt, Qwen3 writes it itself.
        let opening = match (self.o.think, self.engine.cfg.delta.is_some()) {
            (false, _) => "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            (true, true) => "<|im_start|>assistant\n<think>\n",
            (true, false) => "<|im_start|>assistant\n",
        };
        prompt.extend(self.tokenizer.encode(opening, true)?);
        let out = self.generate(&prompt, keep)?;
        if !more {
            return Ok(());
        }
        let close = self.tokenizer.special("</think>")?;
        let answer = match out.iter().rposition(|&t| t == close) {
            Some(i) => &out[i + 1..],
            // The limit was reached while the model was still reasoning.
            None if self.o.think => &[],
            None => &out[..],
        };
        let text = self.tokenizer.decode(answer);
        let history = self.message("assistant", text.trim_start_matches('\n'))?;
        self.engine.truncate(start + keep)?;
        self.engine.prompt(&history)
    }
}

fn main() -> Result<(), Error> {
    let mut o = parse()?;
    if o.prompt.is_none() && !stdin().is_terminal() {
        let mut text = String::new();
        stdin().read_to_string(&mut text)?;
        o.prompt = Some(text);
    }
    let g = Gguf::open(&o.model)?;
    let mut engine = Engine::load(&gpu::open()?, &g, o.ctx.next_multiple_of(256))?;
    engine.limit_guesses(o.guess_vocab);
    let mut s = Session {
        logits: engine.pinned_logits()?,
        engine,
        tokenizer: Tokenizer::load(&g)?,
        sampler: Sampler::new(o.sampling.clone()),
        o,
    };
    if let Some(p) = s.o.prompt.take() {
        if s.o.raw {
            let prompt = s.tokenizer.encode(&p, true)?;
            return s.generate(&prompt, 0).map(|_| ());
        }
        return s.answer(&p, false);
    }
    eprintln!(
        "Chat with {}. Ctrl-D ends, /clear forgets the conversation.",
        s.o.model
    );
    loop {
        eprint!("\n> ");
        let mut line = String::new();
        if stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        match line.trim() {
            "" => {}
            "/clear" => s.engine.reset()?,
            text => {
                if let Err(e) = s.answer(text, true) {
                    eprintln!("{e}");
                }
            }
        }
    }
}
