//! Speed tests comparable to llama-bench. Prints one JSON line per test.
//!
//! Usage: bench MODEL.gguf TEST... [--reps 5] [--off SWITCH]...
//!
//! Tests, each optionally followed by `@DEPTH` to start with DEPTH random tokens in the context:
//!   ppN      process a prompt of N tokens and copy the last logits to the host. Its duration is
//!            also the time to the first token, without sampling.
//!   tgN      decode N tokens; the host supplies every token and receives all logits
//!   devN     decode N tokens greedily on the GPU; the host waits only at the end
//!   pgP+N    a prompt of P tokens followed by tgN, timed together
//!
//! --off removes an optimization (ablation study): align, merge, fuse, split, graph, or all.
use serde_json::json;
use std::time::Instant;
use turing_infer::engine::{Engine, PinnedLogits, Tuning};
use turing_infer::{gguf::Gguf, gpu};

type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Clone, Copy)]
struct Test {
    prompt: usize,
    generate: usize,
    device: bool,
    depth: usize,
}

fn parse(s: &str) -> Result<Test, Error> {
    let (test, depth) = s.split_once('@').unwrap_or((s, "0"));
    let at = test
        .find(|c: char| c.is_ascii_digit())
        .ok_or("test without a number")?;
    let (kind, n) = test.split_at(at);
    let (prompt, generate) = match kind {
        "pp" => (n.parse()?, 0),
        "tg" | "dev" => (0, n.parse()?),
        "pg" => {
            let (p, n) = n.split_once('+').ok_or("use pgP+N")?;
            (p.parse()?, n.parse()?)
        }
        _ => return Err(format!("unknown test {s}").into()),
    };
    Ok(Test {
        prompt,
        generate,
        device: kind == "dev",
        depth: depth.parse()?,
    })
}

struct Random(u64, u64);

impl Random {
    fn token(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % self.1) as u32
    }
    fn tokens(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|_| self.token()).collect()
    }
}

/// Seconds for one run.
fn run(e: &mut Engine, t: Test, r: &mut Random, logits: &mut PinnedLogits) -> Result<f64, Error> {
    e.reset()?;
    if t.depth > 0 {
        e.prompt(&r.tokens(t.depth))?;
    }
    let prompt = r.tokens(t.prompt);
    if t.device {
        e.set_token(r.token())?;
    }
    e.synchronize()?;
    let start = Instant::now();
    if t.prompt > 0 {
        e.prompt(&prompt)?;
        e.logits_into(logits)?;
    }
    for _ in 0..t.generate {
        if t.device {
            e.step()?;
        } else {
            e.set_token(r.token())?;
            e.step()?;
            e.logits_into(logits)?;
            assert!(logits.as_slice()?[0].is_finite());
        }
    }
    e.synchronize()?;
    Ok(start.elapsed().as_secs_f64())
}

fn main() -> Result<(), Error> {
    let (mut names, mut reps, mut off) = (vec![], 5usize, vec![]);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--reps" => reps = args.next().ok_or("--reps N")?.parse()?,
            "--off" => off.push(args.next().ok_or("--off SWITCH")?),
            _ => names.push(a),
        }
    }
    if names.len() < 2 || reps == 0 {
        return Err("usage: bench MODEL.gguf TEST... [--reps N] [--off SWITCH]...".into());
    }
    let model = names.remove(0);
    let mut tune = Tuning::DEFAULT;
    for o in &off {
        let all = o == "all";
        if !all && !["align", "merge", "fuse", "split", "graph"].contains(&o.as_str()) {
            return Err(format!("unknown switch {o}").into());
        }
        tune.interleaved |= all || o == "align";
        tune.separate_matrices |= all || o == "merge";
        tune.separate_ops |= all || o == "fuse";
        tune.no_graph |= all || o == "graph";
        if all || o == "split" {
            tune.max_splits = 1;
        }
    }
    let tests = names
        .iter()
        .map(|n| parse(n))
        .collect::<Result<Vec<_>, _>>()?;
    let ctx = gpu::open()?;
    let most = tests
        .iter()
        .map(|t| t.prompt + t.generate + t.depth)
        .max()
        .unwrap();
    let mut e = Engine::load_tuned(&ctx, &Gguf::open(&model)?, most.next_multiple_of(256), tune)?;
    let mut logits = e.pinned_logits()?;
    let (free, total) = ctx.mem_get_info()?;
    let mut random = Random(1, e.cfg.vocab as u64);
    for (name, &t) in names.iter().zip(&tests) {
        // The first run is a warm-up.
        run(&mut e, t, &mut random, &mut logits)?;
        let seconds = (0..reps)
            .map(|_| run(&mut e, t, &mut random, &mut logits))
            .collect::<Result<Vec<_>, _>>()?;
        let tokens = (t.prompt + t.generate) as f64;
        let rates: Vec<f64> = seconds.iter().map(|s| tokens / s).collect();
        println!(
            "{}",
            json!({"model": model, "test": name, "off": off, "seconds": seconds,
                   "tokens_per_s": rates, "mean": rates.iter().sum::<f64>() / reps as f64,
                   "kernels_per_step": e.kernels_per_step, "vram_used_mib": (total - free) >> 20})
        );
    }
    Ok(())
}
