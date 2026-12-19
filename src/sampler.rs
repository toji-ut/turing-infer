//! Token sampling on the CPU from full logits.
use std::cmp::Ordering;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct Params {
    /// 0 or less selects the most likely token.
    pub temperature: f32,
    /// 0 disables.
    pub top_k: usize,
    /// 1 disables.
    pub top_p: f32,
    /// 0 disables.
    pub min_p: f32,
    /// Divides positive and multiplies negative logits of recent tokens. 1 disables.
    pub repeat_penalty: f32,
    /// Subtracted from the logits of recent tokens. 0 disables.
    pub presence_penalty: f32,
    /// How many recent tokens the penalties look at.
    pub penalty_window: usize,
    pub seed: u64,
}

impl Default for Params {
    /// Qwen's recommendation for non-thinking mode.
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            penalty_window: 256,
            seed: 0,
        }
    }
}

/// Larger logits first, then smaller ids.
fn order(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// The `n` first entries by [`order`], unsorted. Nearly all logits fail the comparison with the
/// n-th best so far, which the compiler vectorizes.
fn largest(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    let all = |l: &[f32]| (0..).zip(l.iter().copied()).collect::<Vec<_>>();
    if n >= logits.len() {
        return all(logits);
    }
    let (first, rest) = logits.split_at(n);
    let mut best = all(first);
    let mut limit = first.iter().copied().fold(f32::INFINITY, f32::min);
    for (i, chunk) in rest.chunks(64).enumerate() {
        if !chunk.iter().fold(false, |any, &v| any | (v > limit)) {
            continue;
        }
        let ids = (n + i * 64) as u32..;
        best.extend(ids.zip(chunk.iter().copied()).filter(|x| x.1 > limit));
        if best.len() >= 2 * n + 64 {
            limit = best.select_nth_unstable_by(n - 1, order).1.1;
            best.truncate(n);
        }
    }
    best.select_nth_unstable_by(n - 1, order);
    best.truncate(n);
    best
}

pub struct Sampler {
    p: Params,
    recent: VecDeque<u32>,
    rng: u64,
}

impl Sampler {
    pub fn new(p: Params) -> Self {
        let rng = p.seed;
        Self {
            p,
            recent: VecDeque::new(),
            rng,
        }
    }

    /// Whether the result is always the largest logit, which the GPU finds by itself.
    pub fn is_greedy(&self) -> bool {
        self.p.temperature <= 0.0 && self.p.repeat_penalty == 1.0 && self.p.presence_penalty == 0.0
    }

    /// Records a token that the penalties should see.
    pub fn accept(&mut self, token: u32) {
        self.recent.push_back(token);
        if self.recent.len() > self.p.penalty_window {
            self.recent.pop_front();
        }
    }

    /// SplitMix64, uniform in [0, 1).
    fn random(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Candidates with their probabilities, most likely first. The filters run in llama.cpp's
    /// order: penalties, top-k, top-p, min-p, temperature.
    pub fn distribution(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let p = &self.p;
        let k = match (p.temperature <= 0.0, p.top_k) {
            (true, _) => 1,
            (_, 0) => logits.len(),
            (_, k) => k.min(logits.len()),
        };
        // Penalties only change recent tokens, so the k best are among those and the best of the
        // unchanged logits.
        let mut seen: Vec<u32> = vec![];
        if p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 {
            seen.extend(&self.recent);
            seen.sort_unstable();
            seen.dedup();
        }
        let mut c = largest(logits, k + seen.len());
        c.retain(|x| seen.binary_search(&x.0).is_err());
        c.extend(seen.iter().map(|&t| {
            let l = logits[t as usize];
            let scaled = if l > 0.0 {
                l / p.repeat_penalty
            } else {
                l * p.repeat_penalty
            };
            (t, scaled - p.presence_penalty)
        }));
        c.sort_unstable_by(order);
        c.truncate(k);
        let softmax = |c: &[(u32, f32)], t: f32| -> Vec<f32> {
            let e: Vec<f32> = c.iter().map(|x| ((x.1 - c[0].1) / t).exp()).collect();
            let sum: f32 = e.iter().sum();
            e.into_iter().map(|v| v / sum).collect()
        };
        if p.top_p < 1.0 || p.min_p > 0.0 {
            let probs = softmax(&c, 1.0);
            let mut total = 0.0;
            // Keeps the token that crosses top_p, so at least one remains.
            let keep = (probs.iter())
                .take_while(|&&q| {
                    let more = total < p.top_p && q >= p.min_p * probs[0];
                    total += q;
                    more
                })
                .count();
            c.truncate(keep.max(1));
        }
        let probs = softmax(
            &c,
            if p.temperature > 0.0 {
                p.temperature
            } else {
                1.0
            },
        );
        c.iter().zip(probs).map(|(x, q)| (x.0, q)).collect()
    }

    /// Picks a token. Call [`Self::accept`] with it afterwards.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let d = self.distribution(logits);
        let mut r = self.random() as f32;
        for (t, q) in &d {
            r -= q;
            if r < 0.0 {
                return *t;
            }
        }
        d[0].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain() -> Params {
        Params {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        }
    }

    fn ids(p: Params, logits: &[f32]) -> Vec<u32> {
        Sampler::new(p)
            .distribution(logits)
            .iter()
            .map(|x| x.0)
            .collect()
    }

    // Probabilities 0.5, 0.25, 0.15, 0.1 for tokens 2, 0, 3, 1.
    fn logits() -> Vec<f32> {
        [0.25f32, 0.1, 0.5, 0.15].iter().map(|p| p.ln()).collect()
    }

    #[test]
    fn filters_keep_the_right_tokens() {
        let l = logits();
        assert_eq!(ids(plain(), &l), [2, 0, 3, 1]);
        assert_eq!(
            ids(
                Params {
                    top_k: 2,
                    ..plain()
                },
                &l
            ),
            [2, 0]
        );
        assert_eq!(
            ids(
                Params {
                    top_p: 0.7,
                    ..plain()
                },
                &l
            ),
            [2, 0]
        );
        assert_eq!(
            ids(
                Params {
                    top_p: 0.8,
                    ..plain()
                },
                &l
            ),
            [2, 0, 3]
        );
        assert_eq!(
            ids(
                Params {
                    min_p: 0.28,
                    ..plain()
                },
                &l
            ),
            [2, 0, 3]
        );
        assert_eq!(
            ids(
                Params {
                    temperature: 0.0,
                    ..plain()
                },
                &l
            ),
            [2]
        );
        assert_eq!(
            ids(
                Params {
                    top_p: 0.0,
                    ..plain()
                },
                &l
            ),
            [2]
        );
    }

    #[test]
    fn penalties_change_the_order() {
        let mut s = Sampler::new(Params {
            presence_penalty: 1.0,
            ..plain()
        });
        s.accept(2);
        assert_eq!(s.distribution(&logits())[0].0, 0);
        let mut s = Sampler::new(Params {
            repeat_penalty: 3.0,
            ..plain()
        });
        s.accept(2);
        s.accept(2);
        assert_eq!(s.distribution(&logits())[0].0, 0);
    }

    #[test]
    fn sampling_follows_the_distribution_and_the_seed() {
        let l = logits();
        let mut s = Sampler::new(plain());
        let mut n = [0; 4];
        (0..100_000).for_each(|_| n[s.sample(&l) as usize] += 1);
        for (n, p) in n.iter().zip([0.25, 0.1, 0.5, 0.15]) {
            assert!((*n as f64 / 1e5 - p).abs() < 0.01, "{n} vs {p}");
        }
        let run = |seed| {
            let mut s = Sampler::new(Params { seed, ..plain() });
            (0..50).map(|_| s.sample(&l)).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn largest_matches_a_full_sort() {
        let mut rng = Sampler::new(plain());
        // Few distinct values, so ties are common.
        let logits: Vec<f32> = (0..5000)
            .map(|_| (rng.random() * 900.0).floor() as f32)
            .collect();
        let mut all: Vec<(u32, f32)> = (0..).zip(logits.iter().copied()).collect();
        all.sort_by(order);
        for n in [1, 2, 20, 300, 4999, 5000] {
            let mut got = largest(&logits, n);
            got.sort_by(order);
            assert_eq!(got, all[..n]);
        }
    }
}
