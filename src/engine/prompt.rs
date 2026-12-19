//! Batched prompt processing with the kernels in kernels/prompt.cu.
use super::draft::{MAX_TRY, Trial};
use super::{Attention, Engine, Layer, Matrix, Mixer, Res, WARPS, attention_shape, per_warp};
use crate::gpu::Arg::{F, U};
use crate::gpu::{self, Arg, Kernel, THREADS, kernel, launch, p};
use crate::reference::Config;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use std::sync::Arc;

/// Most tokens processed together.
pub const BATCH: usize = 512;
/// Fewer tokens than this are faster one by one (measured on 0.6B).
const MIN_BATCH: usize = 4;
/// Tokens whose full logits are computed together when scoring.
const SCORE_BATCH: usize = 128;

/// Most blocks that share the attention of a batch: two for each of the 24 SMs.
const MAX_BLOCKS: usize = 48;

/// Block shapes of the matrix kernels, as tokens, rows, and time of a wave: one block on each of the
/// `SMS`, in microseconds per 1000 columns. An SM has room for one block, so the last wave takes as
/// long as a full one, and the best shape depends on the matrix. Measured with gemmbench (E12); the
/// times differ by less than 10% between the weight formats.
const SHAPES: [(usize, u32, f32); 6] = [
    (128, 96, 55.0),
    (64, 96, 35.0),
    (64, 128, 43.0),
    (64, 192, 61.0),
    (32, 128, 30.0),
    (32, 192, 38.0),
];
const SMS: u32 = 24;
/// Most tokens of `gang_gemm` and `gang_swiglu`, and their rows per block.
const GANG: (usize, u32) = (16, 16);

/// How to multiply some tokens with one launch.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Piece {
    /// Index in `SHAPES`.
    Block(usize),
    Gang,
    /// The kernels for up to `MAX_TRY` tokens.
    Few,
}

impl Piece {
    fn tokens(self) -> usize {
        match self {
            Piece::Block(i) => SHAPES[i].0,
            Piece::Gang => GANG.0,
            Piece::Few => MAX_TRY,
        }
    }

    /// Estimated time for a matrix with `rows` rows, in the unit of `SHAPES`.
    fn cost(self, format: u32, rows: u32) -> f32 {
        // These have many small blocks, so their time is proportional to the rows.
        let smooth = |per_wave: f32| per_wave * rows as f32 / (128 * SMS) as f32;
        match (self, format) {
            (Piece::Block(i), _) => rows.div_ceil(SHAPES[i].1).div_ceil(SMS) as f32 * SHAPES[i].2,
            (Piece::Gang, 8) => smooth(24.0),
            (Piece::Gang, _) => smooth(18.0),
            (Piece::Few, 8) => smooth(17.0),
            (Piece::Few, _) => smooth(10.0),
        }
    }
}

/// The cheapest way to cover `n` tokens with pieces of at most `largest` tokens, larger ones first,
/// and its cost.
fn cover(format: u32, rows: u32, n: usize, largest: usize) -> (f32, Vec<Piece>) {
    if n == 0 {
        return (0.0, vec![]);
    }
    if n <= MAX_TRY {
        return (Piece::Few.cost(format, rows), vec![Piece::Few]);
    }
    let blocks = (0..SHAPES.len()).map(Piece::Block);
    let options = blocks
        .chain([Piece::Gang])
        .filter(|p| p.tokens() <= largest);
    let plans = options.map(|p| {
        let (rest, mut pieces) = cover(format, rows, n.saturating_sub(p.tokens()), p.tokens());
        pieces.insert(0, p);
        (p.cost(format, rows) + rest, pieces)
    });
    plans
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("the gang fits everywhere")
}

/// Rows per warp of the kernels for a few tokens, `ROWS` in kernels/several.cu.
pub(super) fn rows_together(format: u32, tokens: usize) -> u32 {
    match (tokens, format) {
        (1, _) => 8,
        (2, 8) => 8,
        (2, _) => 16,
        (3, 8) => 5,
        (3, _) => 10,
        (5, _) => 3,
        (6, _) => 5,
        _ => 4,
    }
}

/// Matrix kernels of one weight format, each as product and SwiGLU.
struct Products {
    blocks: Vec<[Kernel; 2]>,
    gang: [Kernel; 2],
    few: [Kernel; 2],
}

impl Products {
    fn new(ctx: &Arc<CudaContext>, format: u32) -> gpu::Result<Self> {
        let m = gpu::module(ctx, &format!("prompt_{format}"))?;
        let several = gpu::module(ctx, &format!("several_{format}"))?;
        let blocks = SHAPES.iter().map(|(tokens, rows, _)| {
            let gemm = kernel(&m, &format!("gemm_{tokens}x{rows}"))?;
            Ok([gemm, kernel(&m, &format!("swiglu_{tokens}x{rows}"))?])
        });
        Ok(Self {
            blocks: blocks.collect::<gpu::Result<_>>()?,
            gang: [
                kernel(&several, "gang_gemm")?,
                kernel(&several, "gang_swiglu")?,
            ],
            few: [
                kernel(&several, "several_gemm")?,
                kernel(&several, "several_swiglu")?,
            ],
        })
    }
}

pub(super) struct Prompt {
    embed: Kernel,
    norm: Kernel,
    quant: Kernel,
    prepare_qkv: Kernel,
    attention: Kernel,
    attention_split: Kernel,
    partials: CudaSlice<f32>,
    arrived: CudaSlice<u32>,
    products: Products,
    /// For the output matrix if its format differs. `None` if it has no batched kernel.
    head: Option<Products>,
    head_format: u32,
    pub tokens: CudaSlice<u32>,
    pub h: CudaSlice<f32>,
    pub xq: CudaSlice<i8>,
    pub xs: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    q: CudaSlice<f32>,
    pub m: CudaSlice<f32>,
}

impl Prompt {
    /// `qkv` is the most values per token that the stacked projections of a layer have.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        c: &Config,
        qkv: usize,
        format: u32,
        embd: &Matrix,
        output: Option<&Matrix>,
    ) -> Res<Self> {
        // The batched kernels have no variant for interleaved weights, and never see them.
        let batched = |f: u32| if f == 80 { 8 } else { f };
        let (format, head_format) = (batched(format), batched(output.unwrap_or(embd).format));
        let module = gpu::module(ctx, &format!("prompt_{format}"))?;
        let embed = gpu::module(ctx, &format!("prompt_{}", batched(embd.format)))?;
        let attention = gpu::module(ctx, &format!("attention_{}", attention_shape(c)?))?;
        let widest = c.head_outputs().max(c.ff).max(c.embd);
        Ok(Self {
            embed: kernel(&embed, "embed_batch")?,
            norm: kernel(&module, "norm_batch")?,
            quant: kernel(&module, "quant_batch")?,
            prepare_qkv: kernel(&attention, "prepare_qkv")?,
            attention: kernel(&attention, "attention_batch")?,
            attention_split: kernel(&attention, "attention_split")?,
            partials: s.alloc_zeros(MAX_BLOCKS * 8 * 1024 + MAX_BLOCKS * 128)?,
            arrived: s.alloc_zeros(MAX_BLOCKS)?,
            products: Products::new(ctx, format)?,
            head: match head_format != format && head_format != 6 {
                true => Some(Products::new(ctx, head_format)?),
                false => None,
            },
            head_format,
            tokens: s.alloc_zeros(BATCH)?,
            h: s.alloc_zeros(BATCH * c.embd)?,
            xq: s.alloc_zeros(BATCH * widest)?,
            xs: s.alloc_zeros(BATCH * widest / 32)?,
            qkv: s.alloc_zeros(BATCH * qkv)?,
            q: s.alloc_zeros(BATCH * c.heads * c.head_dim)?,
            m: s.alloc_zeros(BATCH * c.ff)?,
        })
    }
}

impl Engine {
    /// Processes `tokens` after those already in the context. Afterwards the engine is in the same
    /// state as after feeding them to [`Engine::step`] one by one: `logits` and the greedy choice
    /// belong to the last token. Does not wait for the GPU.
    pub fn prompt(&mut self, tokens: &[u32]) -> Res<()> {
        // The batched kernels need aligned weights. Single steps would leave out the drafting layer.
        let short = (1..MIN_BATCH).contains(&tokens.len()) && self.draft.is_none();
        if short || self.tune.interleaved {
            for &t in tokens {
                self.set_token(t)?;
                self.step()?;
            }
            return Ok(());
        }
        let mut last = 0;
        self.prompt_batches(tokens, |_, n| {
            last = n - 1;
            Ok(())
        })?;
        let d = self.cfg.embd;
        let row = self.prompt.h.slice(last * d..(last + 1) * d);
        self.stream.memcpy_dtod(&row, &mut self.st.h)?;
        let pos = [self.pos as u32 - 1];
        self.stream.memcpy_htod(&pos, &mut self.st.pos)?;
        Ok(self.record_head()?)
    }

    /// Processes `tokens` and passes the logits of each one to `f(index, logits)`.
    pub fn score(&mut self, tokens: &[u32], mut f: impl FnMut(usize, &[f32])) -> Res<()> {
        if self.tune.interleaved {
            return Err("scoring needs aligned weights".into());
        }
        let vocab = self.cfg.vocab;
        let logits: CudaSlice<f32> = self.stream.alloc_zeros(SCORE_BATCH * vocab)?;
        // SAFETY: only read after a copy has filled it.
        let mut host = unsafe {
            (self.stream.context()).alloc_pinned_with_flags::<f32>(SCORE_BATCH * vocab, 0)?
        };
        let mut done = 0;
        self.prompt_batches(tokens, |e, n| {
            let (s, b, d) = (&*e.stream, &e.prompt, e.cfg.embd);
            e.norm_batch(p(&b.h, s), &e.output_norm, n)?;
            let m = e.output.as_ref().unwrap_or(&e.embd);
            for first in (0..n).step_by(SCORE_BATCH) {
                let count = SCORE_BATCH.min(n - first);
                let x = [
                    p(&b.xq, s).offset(first * d),
                    p(&b.xs, s).offset(first * d / 32 * 4),
                ];
                if b.head_format == 6 {
                    e.score_one_by_one(m, x, &logits, count)?;
                } else {
                    let products = b.head.as_ref().unwrap_or(&b.products);
                    e.product(products, 0, m, x, &logits, m.rows, count, Some(false))?;
                }
                e.stream.memcpy_dtoh(&logits, &mut host)?;
                e.synchronize()?;
                for (i, row) in host.as_slice()?.chunks(vocab).take(count).enumerate() {
                    f(done + first + i, row);
                }
            }
            done += n;
            Ok(())
        })?;
        // `lm_head` may have left a candidate for the greedy choice.
        self.stream.memset_zeros(&mut self.st.best)?;
        let pos = [self.pos as u32];
        Ok(self.stream.memcpy_htod(&pos, &mut self.st.pos)?)
    }

    fn prompt_batches(
        &mut self,
        tokens: &[u32],
        mut after: impl FnMut(&Self, usize) -> Res<()>,
    ) -> Res<()> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(format!(
                "{} tokens do not fit: {} of {} positions are used",
                tokens.len(),
                self.pos,
                self.max_ctx
            )
            .into());
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(format!("token {t} is out of range").into());
        }
        self.settle()?;
        self.catch_up()?;
        for batch in tokens.chunks(BATCH) {
            self.stream.memcpy_htod(batch, &mut self.prompt.tokens)?;
            let n = batch.len();
            let (s, b) = (&*self.stream, &self.prompt);
            self.embed_batch(p(&b.tokens, s), &b.h, n)?;
            for l in &self.layers {
                self.layer_batch(l, self.pos, n, None)?;
            }
            after(self, n)?;
            self.remember(n)?;
            self.pos += n;
        }
        Ok(())
    }

    /// xq, xs = quant(norm(h))
    pub(super) fn norm_batch(&self, h: Arg, weight: &CudaSlice<f32>, n: usize) -> gpu::Result<()> {
        let (s, b) = (&*self.stream, &self.prompt);
        let a = [
            h,
            p(weight, s),
            p(&b.xq, s),
            p(&b.xs, s),
            U(self.cfg.embd as u32),
            F(self.cfg.rms_eps),
        ];
        launch(s, &b.norm, n as u32, &a)
    }

    /// Runs product kernel `which` for `n` tokens. `rows` is the width of y, and `add` the last
    /// argument of `gemm`. Full blocks of 128 tokens go first, then the rest as `cover` plans it.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        k: &Products,
        which: usize,
        m: &Matrix,
        x: [Arg; 2],
        y: &CudaSlice<f32>,
        rows: u32,
        n: usize,
        add: Option<bool>,
    ) -> gpu::Result<()> {
        let s = &*self.stream;
        let run = |kernel: &Kernel, blocks: u32, first: usize, count: usize| {
            let mut a = vec![
                p(&m.w, s),
                p(&m.s, s),
                x[0].offset(first * m.cols as usize),
                x[1].offset(first * m.cols as usize / 32 * 4),
                p(y, s).offset(first * rows as usize * 4),
                U(rows),
                U(m.cols),
                U(count as u32),
            ];
            a.extend(add.map(|v| U(v as u32)));
            launch(s, kernel, blocks, &a)
        };
        let (largest, per_block, _) = SHAPES[0];
        let mut first = n / largest * largest;
        if first > 0 {
            let blocks = m.rows.div_ceil(per_block) * (first / largest) as u32;
            run(&k.blocks[0][which], blocks, 0, first)?;
        }
        for piece in cover(m.format, m.rows, n - first, largest).1 {
            let count = piece.tokens().min(n - first);
            let (kernel, blocks) = match piece {
                // Half of a SwiGLU block's rows belong to the gate, so it needs m.rows / per_block too.
                Piece::Block(i) => (&k.blocks[i], m.rows.div_ceil(SHAPES[i].1)),
                Piece::Gang => (&k.gang, rows.div_ceil(GANG.1)),
                Piece::Few => (&k.few, per_warp(rows, rows_together(m.format, count))),
            };
            run(&kernel[which], blocks, first, count)?;
            first += count;
        }
        Ok(())
    }

    /// y = W x for each token, or y += W x, with x in the batch's quantized buffer.
    pub(super) fn gemm(
        &self,
        m: &Matrix,
        y: &CudaSlice<f32>,
        n: usize,
        add: bool,
    ) -> gpu::Result<()> {
        let (s, b) = (&*self.stream, &self.prompt);
        let x = [p(&b.xq, s), p(&b.xs, s)];
        self.product(&b.products, 0, m, x, y, m.rows, n, Some(add))
    }

    /// Logits of `n` tokens with the decode kernel, for output matrices in Q6_K.
    fn score_one_by_one(
        &self,
        m: &Matrix,
        x: [Arg; 2],
        logits: &CudaSlice<f32>,
        n: usize,
    ) -> gpu::Result<()> {
        let s = &*self.stream;
        for i in 0..n {
            let a = [
                p(&m.w, s),
                p(&m.s, s),
                x[0].offset(i * m.cols as usize),
                x[1].offset(i * m.cols as usize / 32 * 4),
                p(logits, s).offset(i * m.rows as usize * 4),
                p(&self.st.best, s),
                U(m.rows),
                U(m.cols),
                U(16),
            ];
            launch(s, &self.kernels.lm_head, per_warp(m.rows, 16), &a)?;
        }
        Ok(())
    }

    /// Runs one layer on the first `n` rows of the batch's hidden states, from position `pos`.
    /// With a trial, DeltaNet layers do not let the tokens into their state yet.
    pub(super) fn layer_batch(
        &self,
        l: &Layer,
        pos: usize,
        n: usize,
        trial: Option<Trial>,
    ) -> gpu::Result<()> {
        let (s, b, c) = (&*self.stream, &self.prompt, &self.cfg);
        self.norm_batch(p(&b.h, s), &l.attn_norm, n)?;
        self.gemm(&l.qkv, &b.qkv, n, false)?;
        match &l.mixer {
            Mixer::Attention(a) => self.attention_batch(a, pos, n)?,
            Mixer::Delta(d) => self.record_delta(d, &b.qkv, &b.xq, &b.xs, n, trial)?,
        }
        self.gemm(&l.o, &b.h, n, true)?;

        self.norm_batch(p(&b.h, s), &l.ffn_norm, n)?;
        let (x, ff, nt) = ([p(&b.xq, s), p(&b.xs, s)], c.ff as u32, n as u32);
        self.product(&b.products, 1, &l.gate_up, x, &b.m, ff, n, None)?;
        let a = [p(&b.m, s), p(&b.xq, s), p(&b.xs, s), U(ff), U(nt)];
        launch(s, &b.quant, (ff * nt).div_ceil(THREADS), &a)?;
        self.gemm(&l.down, &b.h, n, true)
    }

    /// Adds the keys and values of `n` tokens to the cache and prepares their queries.
    fn cache_batch(&self, l: &Attention, pos: usize, n: usize) -> gpu::Result<()> {
        let (s, b, c) = (&*self.stream, &self.prompt, &self.cfg);
        let (kv, ctx, nt) = (c.kv_heads as u32, self.max_ctx as u32, n as u32);
        let a = [
            p(&b.qkv, s),
            p(&l.q_norm, s),
            p(&l.k_norm, s),
            p(&self.st.freq, s),
            p(&b.q, s),
            p(&l.k_cache, s),
            p(&l.v_cache, s),
            U(kv),
            U(ctx),
            F(c.rms_eps),
            U(pos as u32),
            U(nt),
        ];
        launch(s, &b.prepare_qkv, (nt * kv).div_ceil(WARPS), &a)
    }

    /// The part of [`Self::layer_batch`] that fills an attention layer's cache, for hidden states
    /// in `h`.
    pub(super) fn fill_cache(
        &self,
        l: &Layer,
        h: &CudaSlice<f32>,
        pos: usize,
        n: usize,
    ) -> gpu::Result<()> {
        let Mixer::Attention(a) = &l.mixer else {
            unreachable!("the drafting layer has attention")
        };
        self.norm_batch(p(h, &self.stream), &l.attn_norm, n)?;
        self.gemm(&l.qkv, &self.prompt.qkv, n, false)?;
        self.cache_batch(a, pos, n)
    }

    fn attention_batch(&self, l: &Attention, pos: usize, n: usize) -> gpu::Result<()> {
        self.cache_batch(l, pos, n)?;
        let (s, b, c) = (&*self.stream, &self.prompt, &self.cfg);
        let (kv, ctx, nt) = (c.kv_heads as u32, self.max_ctx as u32, n as u32);
        // Each of the 8 warps of a block has registers for 1024 query values.
        let block_tokens = (8 * 1024 / (c.head_dim * c.heads / c.kv_heads)) as u32;
        let a = [
            p(&b.qkv, s),
            p(&b.q, s),
            p(&l.k_cache, s),
            p(&l.v_cache, s),
            p(&b.xq, s),
            p(&b.xs, s),
            U(kv),
            U(ctx),
            U(pos as u32),
            U(nt),
        ];
        let groups = kv * nt.div_ceil(block_tokens);
        let splits = (MAX_BLOCKS / groups as usize).min((pos + n) / self.tune.split_size as usize);
        if splits < 2 {
            return launch(s, &b.attention, groups, &a);
        }
        let more = [U(splits as u32), p(&b.partials, s), p(&b.arrived, s)];
        launch(
            s,
            &b.attention_split,
            groups * splits as u32,
            &[&a[..], &more].concat(),
        )
    }

    /// Embeddings of `tokens`. For tests.
    pub fn embed(&mut self, tokens: &[u32]) -> Res<Vec<f32>> {
        self.stream.memcpy_htod(tokens, &mut self.prompt.tokens)?;
        let (s, b) = (&*self.stream, &self.prompt);
        self.embed_batch(p(&b.tokens, s), &b.h, tokens.len())?;
        let mut out = self.stream.clone_dtoh(&self.prompt.h)?;
        out.truncate(tokens.len() * self.cfg.embd);
        Ok(out)
    }

    pub(super) fn embed_batch(&self, tokens: Arg, h: &CudaSlice<f32>, n: usize) -> gpu::Result<()> {
        let (s, b) = (&*self.stream, &self.prompt);
        let a = [
            p(&self.embd.w, s),
            p(&self.embd.s, s),
            tokens,
            p(h, s),
            U(self.cfg.embd as u32),
        ];
        launch(s, &b.embed, n as u32, &a)
    }

    /// Runs layer `i` on given hidden states, `[token][embd]`, from position `pos`. For tests.
    pub fn run_layer_batch(&mut self, i: usize, pos: usize, h: &[f32]) -> Res<Vec<f32>> {
        let n = h.len() / self.cfg.embd;
        self.stream.memcpy_htod(h, &mut self.prompt.h)?;
        self.layer_batch(&self.layers[i], pos, n, None)?;
        let mut out = self.stream.clone_dtoh(&self.prompt.h)?;
        out.truncate(h.len());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_cover_every_token_in_bounds() {
        for format in [8, 4] {
            for rows in [1024, 2048, 4096, 12352, 24576] {
                for n in 1..128 {
                    let mut first = 0;
                    for p in cover(format, rows, n, 128).1 {
                        assert!(first < n);
                        // The gang reads the activations of all its tokens.
                        assert!(p != Piece::Gang || first.is_multiple_of(GANG.0));
                        first += p.tokens();
                    }
                    assert!(first >= n, "{format} {rows} {n}");
                }
            }
        }
    }
}
