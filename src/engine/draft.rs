//! Guessing and checking tokens (speculative decoding). Decoding is limited by reading the weights,
//! so a step for several tokens costs little more than for one. The model's drafting layer guesses
//! the next tokens, the model processes all of them at once, and the caller keeps those that the
//! model would have chosen itself. Guesses do not change how tokens are chosen, but rounding can
//! differ from single steps and decide between nearly equal tokens (E11).
//!
//! Unlike single steps, these are not recorded as a CUDA graph: their sizes vary, and launching
//! from the host costs about 1% (E8).
use super::prompt::rows_together;
use super::{Engine, Layer, Matrix, Res, per_warp};
use crate::gguf::Gguf;
use crate::gpu::Arg::{F, U};
use crate::gpu::{self, Arg, Kernel, kernel, launch, p};
use crate::reference::{Config, DELTA_DIM, Delta};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, PinnedHostSlice};
use std::sync::Arc;

/// Most tokens checked at once: the last chosen one and the guesses after it. Also in
/// kernels/delta.cu and several.cu.
pub const MAX_TRY: usize = 8;

const NO_DRAFTS: &str = "the model has no drafting layer";

/// Times that a warp of the output kernel repeats, so that fewer blocks compete for the maximum.
const HEAD_ROUNDS: u32 = 4;

/// Marks a pass whose tokens may be rejected. `accepted` tokens of the previous one were not.
#[derive(Clone, Copy)]
pub(super) struct Trial {
    pub accepted: usize,
}

/// Length of `DeltaNet::log`.
pub(super) fn log_len(c: &Config, d: &Delta) -> usize {
    c.drafts as usize * d.heads * MAX_TRY * (3 * DELTA_DIM + 2) + 1
}

pub(super) struct Draft {
    layer: Layer,
    /// Input matrix, split into the half for the token's embedding and the one for the hidden state
    /// before it.
    from_embd: Matrix,
    from_hidden: Matrix,
    embd_norm: CudaSlice<f32>,
    hidden_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    /// Normalized hidden states of the tokens before the next ones the layer has to process:
    /// those in `behind`, and then the one after the last processed token.
    hidden: CudaSlice<f32>,
    behind: Vec<u32>,
    /// `hidden` at the checkpoint.
    saved: CudaSlice<f32>,
    /// Hidden state of the last guess.
    own: CudaSlice<f32>,
    /// Tokens being tried; the first is not a guess.
    tokens: CudaSlice<u32>,
    logits: CudaSlice<f32>,
    best: CudaSlice<u64>,
    host_logits: PinnedHostSlice<f32>,
    /// Guesses are chosen among the first `vocab` tokens, which are the most common ones.
    pub vocab: u32,
    /// Accepted tokens of the last trial, which DeltaNet states do not contain yet.
    accepted: usize,
    /// Tokens of a trial that waits for [`Engine::accept`].
    trying: Vec<u32>,
    /// Whether the layer has processed the first token of the trial, which guessing does.
    seen_first: bool,
    /// Single steps have left the drafting layer without some tokens.
    lost: bool,
    norm_rows: Kernel,
    pick: Kernel,
    confidence: Kernel,
    /// Output of `confidence`.
    sum: CudaSlice<u64>,
    head: Kernel,
}

/// What the model thinks of the tokens on trial.
pub struct Checked<'a> {
    /// The chosen token and the guesses after it.
    pub tokens: Vec<u32>,
    /// The model's most likely token after each of them.
    pub best: Vec<u32>,
    /// Logits after each of them, one row per token. Empty unless asked for.
    pub logits: &'a [f32],
}

impl Matrix {
    /// Splits the matrix into its left and right half.
    fn load_halves(s: &Arc<CudaStream>, g: &Gguf, name: &str) -> Res<[Self; 2]> {
        let whole = Self::load(s, g, &[name.into()], false)?;
        if whole.format == 6 || whole.cols % 1024 != 0 {
            return Err(format!("unsupported format or size of {name}").into());
        }
        let (w, scales) = (s.clone_dtoh(&whole.w)?, s.clone_dtoh(&whole.s)?);
        fn half<T: Copy>(v: &[T], rows: usize, right: usize) -> Vec<T> {
            let half = v.len() / rows / 2;
            let parts = v.chunks_exact(half).skip(right).step_by(2);
            parts.flatten().copied().collect()
        }
        let rows = whole.rows as usize;
        let part = |right| -> Res<Self> {
            Ok(Self {
                w: s.clone_htod(&half(&w, rows, right))?,
                s: s.clone_htod(&half(&scales, rows, right))?,
                rows: whole.rows,
                cols: whole.cols / 2,
                format: whole.format,
            })
        };
        Ok([part(0)?, part(1)?])
    }
}

impl Draft {
    pub fn load(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        g: &Gguf,
        c: &Config,
        layer: Layer,
        head: &Matrix,
    ) -> Res<Self> {
        let name = |t: &str| format!("blk.{}.nextn.{t}.weight", c.layers);
        let vector = |t: &str| -> Res<_> { Ok(s.clone_htod(&g.f32s(&name(t))?)?) };
        let [from_embd, from_hidden] = Matrix::load_halves(s, g, &name("eh_proj"))?;
        if from_embd.format != layer.qkv.format {
            return Err("the drafting layer mixes weight formats".into());
        }
        let m = gpu::module(ctx, "draft")?;
        let heads = gpu::module(ctx, &format!("several_{}", head.format))?;
        Ok(Self {
            layer,
            from_embd,
            from_hidden,
            embd_norm: vector("enorm")?,
            hidden_norm: vector("hnorm")?,
            output_norm: vector("shared_head_norm")?,
            hidden: s.alloc_zeros((super::BATCH + 1) * c.embd)?,
            behind: vec![],
            saved: s.alloc_zeros(c.embd)?,
            own: s.alloc_zeros(c.embd)?,
            tokens: s.alloc_zeros(MAX_TRY)?,
            logits: s.alloc_zeros(MAX_TRY * c.vocab)?,
            best: s.alloc_zeros(MAX_TRY)?,
            // SAFETY: only read after a copy has filled it.
            host_logits: unsafe { ctx.alloc_pinned_with_flags(MAX_TRY * c.vocab, 0)? },
            vocab: c.vocab as u32,
            accepted: 0,
            trying: vec![],
            seen_first: false,
            lost: false,
            norm_rows: kernel(&m, "norm_rows")?,
            pick: kernel(&m, "pick")?,
            confidence: kernel(&m, "confidence")?,
            sum: s.alloc_zeros(1)?,
            head: kernel(&heads, "several_head")?,
        })
    }
}

impl Engine {
    pub fn can_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Limits guesses to the first `n` tokens of the vocabulary.
    pub fn limit_guesses(&mut self, n: usize) {
        if let Some(d) = &mut self.draft {
            d.vocab = n.clamp(1, self.cfg.vocab) as u32;
        }
    }

    /// Guesses up to `most` tokens after `token`, the one chosen last, and lets the model process
    /// all of them. Stops guessing when the probability that all guesses so far are right, as the
    /// drafting layer sees it, falls below `confidence`. [`Self::accept`] must follow.
    pub fn speculate(
        &mut self,
        token: u32,
        most: usize,
        confidence: f32,
        logits: bool,
    ) -> Res<Checked<'_>> {
        self.start_trial(token, most + 1)?;
        let (mut guesses, mut all_right) = (0, 1.0);
        while guesses < most && all_right >= confidence {
            // Nothing depends on how sure the last possible guess is.
            let ask = confidence > 0.0 && guesses + 1 < most;
            all_right *= self.guess(guesses, ask)?;
            guesses += 1;
        }
        self.check(guesses + 1, logits)
    }

    /// Like [`Self::speculate`] with given guesses. For tests and measurements.
    pub fn try_tokens(&mut self, tokens: &[u32], logits: bool) -> Res<Checked<'_>> {
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(format!("token {t} is out of range").into());
        }
        self.start_trial(*tokens.first().ok_or("no tokens")?, tokens.len())?;
        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        let mut all = [0; MAX_TRY];
        all[..tokens.len()].copy_from_slice(tokens);
        self.stream.memcpy_htod(&all, &mut d.tokens)?;
        self.check(tokens.len(), logits)
    }

    /// Keeps the first `n` tokens on trial, at least the one that was not a guess.
    pub fn accept(&mut self, n: usize) -> Res<()> {
        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        if n == 0 || n > d.trying.len() {
            return Err(format!("cannot accept {n} of {} tokens", d.trying.len()).into());
        }
        d.behind = d.trying[1..n].to_vec();
        d.trying.clear();
        d.accepted = n;
        self.pos += n;
        Ok(())
    }

    fn start_trial(&mut self, token: u32, count: usize) -> Res<()> {
        let room = self.max_ctx - self.pos;
        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        if count > MAX_TRY || count > room || token as usize >= self.cfg.vocab {
            return Err(format!("cannot try {count} tokens from {token}").into());
        }
        if d.lost {
            return Err(
                "guessing needs all tokens since the last reset to be prompts or trials".into(),
            );
        }
        if !d.trying.is_empty() {
            return Err("the last trial was not accepted".into());
        }
        d.seen_first = false;
        let mut tokens = [0; MAX_TRY];
        tokens[0] = token;
        Ok(self.stream.memcpy_htod(&tokens, &mut d.tokens)?)
    }

    /// Lets the drafting layer choose token `i + 1` of the trial. Returns its probability if asked,
    /// which waits for the GPU.
    fn guess(&mut self, i: usize, ask: bool) -> Res<f32> {
        let mut row = 0;
        if i == 0 {
            // Together with the tokens that the last trial added.
            let d = self.draft.as_ref().ok_or(NO_DRAFTS)?;
            row = d.behind.len();
            let mut tokens = d.behind.clone();
            tokens.resize(row + 1, 0);
            self.stream.memcpy_htod(&tokens, &mut self.prompt.tokens)?;
            let mut last = self.prompt.tokens.slice_mut(row..row + 1);
            self.stream.memcpy_dtod(&d.tokens.slice(0..1), &mut last)?;
        }
        let (s, b, c) = (&*self.stream, &self.prompt, &self.cfg);
        let d = self.draft.as_ref().ok_or(NO_DRAFTS)?;
        if i == 0 {
            let first = self.pos - row;
            self.draft_input(d, p(&b.tokens, s), p(&d.hidden, s), &b.h, row + 1)?;
            self.layer_batch(&d.layer, first, row + 1, None)?;
        } else {
            let token = p(&d.tokens, s).offset(i * 4);
            self.draft_input(d, token, p(&d.own, s), &b.h, 1)?;
            self.layer_batch(&d.layer, self.pos + i, 1, None)?;
        }
        let h = p(&b.h, s).offset(row * c.embd * 4);
        self.norm_rows(d, h, &d.output_norm, p(&d.own, s), 1)?;
        self.norm_batch(h, &d.output_norm, 1)?;
        let m = self.output.as_ref().unwrap_or(&self.embd);
        self.draft_head(d, m, d.vocab, 1)?;
        if ask {
            const ROWS: u32 = 4096;
            let a = [
                p(&d.logits, s),
                p(&d.best, s),
                p(&d.sum, s),
                U(d.vocab),
                U(ROWS),
            ];
            launch(s, &d.confidence, d.vocab.div_ceil(ROWS), &a)?;
        }
        let a = [p(&d.tokens, s).offset((i + 1) * 4), p(&d.best, s)];
        launch(s, &d.pick, 1, &a)?;
        if i == 0 {
            // The layer's cache now has all tokens up to the chosen one. `check` replaces `hidden`.
            let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
            d.behind.clear();
            d.seen_first = true;
        }
        if !ask {
            return Ok(1.0);
        }
        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        let sum = self.stream.clone_dtoh(&d.sum)?[0];
        self.stream.memset_zeros(&mut d.sum)?;
        Ok((2f64.powi(32) / sum as f64) as f32)
    }

    fn check(&mut self, n: usize, logits: bool) -> Res<Checked<'_>> {
        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        if !d.seen_first {
            let first = self.stream.clone_dtoh(&d.tokens)?[0];
            d.behind.push(first);
            self.feed(self.pos + 1)?;
        }
        let (s, b) = (&*self.stream, &self.prompt);
        let d = self.draft.as_ref().ok_or(NO_DRAFTS)?;
        self.embed_batch(p(&d.tokens, s), &b.h, n)?;
        let trial = Some(Trial {
            accepted: d.accepted,
        });
        for l in &self.layers {
            self.layer_batch(l, self.pos, n, trial)?;
        }
        self.norm_rows(d, p(&b.h, s), &self.output_norm, p(&d.hidden, s), n)?;
        self.norm_batch(p(&b.h, s), &self.output_norm, n)?;
        let m = self.output.as_ref().unwrap_or(&self.embd);
        self.draft_head(d, m, m.rows, n)?;

        let d = self.draft.as_mut().ok_or(NO_DRAFTS)?;
        let vocab = self.cfg.vocab;
        if logits {
            let host = d.host_logits.as_mut_slice()?;
            let host = &mut host[..n * vocab];
            self.stream
                .memcpy_dtoh(&d.logits.slice(0..n * vocab), host)?;
        }
        let mut tokens = self.stream.clone_dtoh(&d.tokens)?;
        tokens.truncate(n);
        let best = self.stream.clone_dtoh(&d.best)?;
        self.stream.memset_zeros(&mut d.best)?;
        d.accepted = 0;
        d.trying = tokens.clone();
        Ok(Checked {
            tokens,
            best: best[..n].iter().map(|b| !(*b as u32)).collect(),
            logits: match logits {
                true => &d.host_logits.as_slice()?[..n * vocab],
                false => &[],
            },
        })
    }

    /// h = input of the drafting layer for `n` tokens and the hidden states before them.
    fn draft_input(
        &self,
        d: &Draft,
        tokens: Arg,
        hidden: Arg,
        h: &CudaSlice<f32>,
        n: usize,
    ) -> gpu::Result<()> {
        self.embed_batch(tokens, h, n)?;
        self.norm_batch(p(h, &self.stream), &d.embd_norm, n)?;
        self.gemm(&d.from_embd, h, n, false)?;
        self.norm_batch(hidden, &d.hidden_norm, n)?;
        self.gemm(&d.from_hidden, h, n, true)
    }

    fn norm_rows(
        &self,
        d: &Draft,
        h: Arg,
        weight: &CudaSlice<f32>,
        out: Arg,
        n: usize,
    ) -> gpu::Result<()> {
        let s = &*self.stream;
        let (embd, eps) = (U(self.cfg.embd as u32), F(self.cfg.rms_eps));
        launch(
            s,
            &d.norm_rows,
            n as u32,
            &[h, p(weight, s), out, embd, eps],
        )
    }

    /// Logits and best tokens for `n` rows of quantized hidden states, for the first `rows` tokens.
    fn draft_head(&self, d: &Draft, m: &Matrix, rows: u32, n: usize) -> gpu::Result<()> {
        let (s, b) = (&*self.stream, &self.prompt);
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&b.xq, s),
            p(&b.xs, s),
            p(&d.logits, s),
            p(&d.best, s),
            U(rows),
            U(m.cols),
            U(n as u32),
            U(HEAD_ROUNDS),
        ];
        let rows_per_warp = HEAD_ROUNDS * rows_together(m.format, n);
        launch(s, &d.head, per_warp(rows, rows_per_warp), &a)
    }

    /// Lets DeltaNet states take in the accepted tokens of the last trial.
    pub(super) fn settle(&mut self) -> Res<()> {
        let Some(d) = &self.draft else { return Ok(()) };
        if !d.trying.is_empty() {
            return Err("the last trial was not accepted".into());
        }
        let accepted = d.accepted;
        if accepted == 0 {
            return Ok(());
        }
        let b = &self.prompt;
        for l in &self.layers {
            if let super::Mixer::Delta(d) = &l.mixer {
                self.record_delta(d, &b.m, &b.xq, &b.xs, 0, Some(Trial { accepted }))?;
            }
        }
        self.stream
            .memcpy_htod(&[self.pos as u32], &mut self.st.pos)?;
        if let Some(d) = &mut self.draft {
            d.accepted = 0;
        }
        Ok(())
    }

    /// Lets the drafting layer process the tokens of the last trial.
    pub(super) fn catch_up(&mut self) -> Res<()> {
        self.feed(self.pos)
    }

    /// Lets the drafting layer process the tokens of `behind`, which end before position `end`.
    fn feed(&mut self, end: usize) -> Res<()> {
        let Some(d) = &self.draft else { return Ok(()) };
        let n = d.behind.len();
        if n == 0 {
            return Ok(());
        }
        self.stream
            .memcpy_htod(&d.behind, &mut self.prompt.tokens)?;
        let (s, b) = (&*self.stream, &self.prompt);
        self.draft_input(d, p(&b.tokens, s), p(&d.hidden, s), &b.m, n)?;
        self.fill_cache(&d.layer, &b.m, end - n, n)?;
        self.keep_hidden(n)
    }

    /// Makes row `n` of `hidden` the first one.
    fn keep_hidden(&mut self, n: usize) -> Res<()> {
        let e = self.cfg.embd;
        let Some(d) = &mut self.draft else {
            return Ok(());
        };
        let (mut first, rest) = d.hidden.split_at_mut(e);
        self.stream
            .memcpy_dtod(&rest.slice((n - 1) * e..n * e), &mut first)?;
        d.behind.clear();
        Ok(())
    }

    /// After a batch of a prompt: puts its `n` tokens into the drafting layer's cache. `pos` is
    /// still the position of the first.
    pub(super) fn remember(&mut self, n: usize) -> Res<()> {
        let (s, b) = (&*self.stream, &self.prompt);
        let Some(d) = &self.draft else { return Ok(()) };
        let next = p(&d.hidden, s).offset(self.cfg.embd * 4);
        self.norm_rows(d, p(&b.h, s), &self.output_norm, next, n)?;
        self.draft_input(d, p(&b.tokens, s), p(&d.hidden, s), &b.m, n)?;
        self.fill_cache(&d.layer, &b.m, self.pos, n)?;
        self.keep_hidden(n)
    }

    pub(super) fn reset_draft(&mut self) -> Res<()> {
        let Some(d) = &mut self.draft else {
            return Ok(());
        };
        self.stream.memset_zeros(&mut d.hidden)?;
        (d.accepted, d.lost) = (0, false);
        d.behind.clear();
        d.trying.clear();
        Ok(())
    }

    /// Single steps do not involve the drafting layer.
    pub(super) fn leave_draft(&mut self) {
        if let Some(d) = &mut self.draft {
            d.lost = true;
        }
    }

    pub(super) fn save_draft(&mut self) -> Res<()> {
        let e = self.cfg.embd;
        let Some(d) = &mut self.draft else {
            return Ok(());
        };
        Ok(self
            .stream
            .memcpy_dtod(&d.hidden.slice(0..e), &mut d.saved)?)
    }

    pub(super) fn restore_draft(&mut self) -> Res<()> {
        let e = self.cfg.embd;
        let Some(d) = &mut self.draft else {
            return Ok(());
        };
        Ok(self
            .stream
            .memcpy_dtod(&d.saved, &mut d.hidden.slice_mut(0..e))?)
    }
}
