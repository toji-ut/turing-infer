//! GPU engine for Qwen3 and Qwen3.5 models in Q8_0 and Q4_0. One CUDA graph runs a whole decode step;
//! token, position and greedy selection live on the device, so consecutive steps need no host input.
//! Prompts are processed in batches by `prompt.rs`, guesses by `draft.rs`.
mod ablation;
mod draft;
mod prompt;

use crate::gguf::{Dtype, Error, Gguf, q6_k_block};
use crate::gpu::{self, Arg, Kernel, LAUNCHES, THREADS, launch, p};
use crate::reference::{CONV, Config, DELTA_DIM, Delta};
use cudarc::driver::{
    CudaContext, CudaGraph, CudaSlice, CudaStream, DeviceRepr, PinnedHostSlice, ValidAsZeroBits,
    sys,
};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

type Res<T> = Result<T, Error>;

pub use draft::{Checked, MAX_TRY};
pub use prompt::BATCH;

const WARPS: u32 = THREADS / 32;

/// A quantized matrix, or several stacked by rows, as the kernels expect it.
struct Matrix {
    w: CudaSlice<i8>,
    s: CudaSlice<u16>,
    rows: u32,
    cols: u32,
    /// FORMAT in kernels/format.cuh, which also describes the two arrays.
    format: u32,
}

impl Matrix {
    /// Stacks the named tensors, which must share column count and type. With `interleaved`, `w`
    /// gets the GGUF blocks unchanged and `s` stays unused.
    fn load(stream: &Arc<CudaStream>, g: &Gguf, names: &[String], interleaved: bool) -> Res<Self> {
        let (mut w, mut s) = (vec![], vec![]);
        let (mut rows, mut cols, mut format) = (0, 0, 0);
        for name in names {
            let (t, data) = g.tensor(name)?;
            let this = match t.dtype {
                Dtype::Q8_0 if interleaved => 80,
                Dtype::Q8_0 => 8,
                Dtype::Q4_0 => 4,
                Dtype::Q6_K => 6,
                other => return Err(format!("{name}: type {other:?} is not supported").into()),
            };
            if t.dims.len() != 2 || (cols != 0 && (cols, format) != (t.dims[0], this)) {
                return Err(format!("{name}: shape or type differs from the stack").into());
            }
            (cols, format) = (t.dims[0], this);
            rows += t.dims[1];
            let start = w.len();
            match format {
                80 => w.extend(data.iter().map(|&b| b as i8)),
                6 => {
                    w.resize(start + t.elements() / 2, 0);
                    let extra = (cols / 4 + cols / 16 + cols / 128).next_multiple_of(8) / 2;
                    let first = s.len();
                    s.resize(first + t.dims[1] * extra, 0);
                    (w[start..].par_chunks_exact_mut(cols / 2))
                        .zip(s[first..].par_chunks_exact_mut(extra))
                        .zip(data.par_chunks_exact(cols / 256 * 210))
                        .for_each(|((w, s), row)| split_q6_k(row, w, s));
                }
                _ => {
                    // A block is an f16 scale and then 32 values of 8 or 4 bits.
                    let (size, mask) = if format == 4 { (16, 0x88) } else { (32, 0) };
                    let blocks = data.par_chunks_exact(size + 2);
                    s.par_extend((blocks.clone()).map(|b| u16::from_le_bytes([b[0], b[1]])));
                    w.resize(start + blocks.len() * size, 0);
                    (w[start..].par_chunks_exact_mut(size).zip(blocks)).for_each(|(o, b)| {
                        // Nibbles are stored as value + 8; flipping the top bit gives two's
                        // complement.
                        o.iter_mut()
                            .zip(&b[2..])
                            .for_each(|(o, &v)| *o = (v ^ mask) as i8);
                    });
                }
            }
        }
        if interleaved {
            s.push(0);
        }
        Ok(Self {
            w: stream.clone_htod(&w)?,
            s: stream.clone_htod(&s)?,
            rows: rows as u32,
            cols: cols as u32,
            format,
        })
    }
}

/// Rearranges one Q6_K matrix row for FORMAT 6 in kernels/format.cuh.
fn split_q6_k(row: &[u8], w: &mut [i8], extra: &mut [u16]) {
    let cols = w.len() * 2;
    let (scales, block_scales) = (cols / 8, cols / 8 + cols / 32);
    for (n, block) in row.as_chunks::<210>().0.iter().enumerate() {
        let (q, sc, d) = q6_k_block(block);
        for (i, v) in q.into_iter().enumerate() {
            let (at, j) = (n * 256 + i, i % 32);
            w[at / 32 * 16 + j % 16] |= (v & 15) << (j / 16 * 4);
            // Two high bits per value in a 32-bit word per 16 values, here as two halves.
            let bit = j % 4 * 8 + j % 16 / 4 * 2;
            extra[at / 32 * 4 + j / 16 * 2 + bit / 16] |= ((v >> 4 & 3) as u16) << (bit % 16);
        }
        for (i, c) in sc.as_chunks::<2>().0.iter().enumerate() {
            extra[scales + n * 8 + i] = u16::from_le_bytes([c[0] as u8, c[1] as u8]);
        }
        extra[block_scales + n] = d;
    }
}

struct Layer {
    attn_norm: CudaSlice<f32>,
    /// All projections of the input, stacked: q, k, v, and for DeltaNet also gate, alpha and beta.
    qkv: Matrix,
    mixer: Mixer,
    o: Matrix,
    ffn_norm: CudaSlice<f32>,
    gate_up: Matrix,
    down: Matrix,
}

/// The part of a layer that combines tokens, with its memory of earlier ones.
enum Mixer {
    Attention(Attention),
    Delta(DeltaNet),
}

struct Attention {
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    k_cache: CudaSlice<u16>,
    v_cache: CudaSlice<u16>,
}

/// See kernels/delta.cu.
struct DeltaNet {
    sizes: Delta,
    conv: CudaSlice<f32>,
    alpha_bias: CudaSlice<f32>,
    alpha_scale: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    memory: DeltaMemory,
    /// Inputs of tokens on trial. Empty if the model cannot draft.
    log: CudaSlice<f32>,
}

struct DeltaMemory {
    /// Matrices of all heads, in the order of kernels/delta.cu; see `delta_position`.
    state: CudaSlice<f32>,
    /// Last `CONV - 1` inputs of the convolution, oldest first: `[head][token][q, k, v][dimension]`
    past: CudaSlice<f32>,
}

/// Where value `i` of `DeltaMemory::state` belongs in `[head][value dimension][key dimension]`.
fn delta_position(i: usize) -> usize {
    let (four, lane) = (i / 4, i / 4 % 32);
    let (half, row, warp) = (four / 32 % 2, four / 64 % 8, four / 512);
    let row = (warp * 2 + lane / 16) * 8 + row;
    row * DELTA_DIM + lane % 16 * 8 + half * 4 + i % 4
}

impl DeltaMemory {
    fn new(s: &Arc<CudaStream>, d: &Delta) -> gpu::Result<Self> {
        Ok(Self {
            state: s.alloc_zeros(d.heads * DELTA_DIM * DELTA_DIM)?,
            past: s.alloc_zeros(d.heads * (CONV - 1) * 3 * DELTA_DIM)?,
        })
    }
}

/// Device buffers shared by all layers.
struct State {
    h: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    zq: CudaSlice<i8>,
    zs: CudaSlice<f32>,
    mq: CudaSlice<i8>,
    ms: CudaSlice<f32>,
    xq: CudaSlice<i8>,
    xs: CudaSlice<f32>,
    freq: CudaSlice<f32>,
    /// Partial attention results, a head and 2 more floats per query head and block, and arrival
    /// counts per KV head.
    partials: CudaSlice<f32>,
    arrived: CudaSlice<u32>,
    logits: CudaSlice<f32>,
    best: CudaSlice<u64>,
    token: CudaSlice<u32>,
    pos: CudaSlice<u32>,
    history: CudaSlice<u32>,
}

struct Kernels {
    embed: Kernel,
    gemv_norm: Kernel,
    gemv_residual: Kernel,
    gemv_swiglu: Kernel,
    attention: Kernel,
    /// DeltaNet, and its version for tokens on trial.
    delta: Option<[Kernel; 2]>,
    final_norm: Kernel,
    lm_head: Kernel,
    advance: Kernel,
}

/// Page-locked host buffer for logits.
pub struct PinnedLogits(PinnedHostSlice<f32>);

impl PinnedLogits {
    pub fn as_slice(&self) -> Res<&[f32]> {
        Ok(self.0.as_slice()?)
    }
}

/// Launch-shape parameters, tuned by measurement.
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    /// Most blocks that may share one KV head's positions.
    pub max_splits: u32,
    /// Past positions per additional block.
    pub split_size: u32,
    /// Do not load the drafting layer.
    pub no_drafts: bool,
    // The rest is for the ablation study (E8): each switch removes one optimization.
    /// Keep weights in GGUF's interleaved, 2-byte aligned blocks.
    pub interleaved: bool,
    /// Run q, k, v and gate, up as separate mat-vecs.
    pub separate_matrices: bool,
    /// Run norms, quantization, SwiGLU and residual additions as their own kernels.
    pub separate_ops: bool,
    /// Launch every kernel from the host instead of one CUDA graph per step.
    pub no_graph: bool,
}

impl Tuning {
    pub const DEFAULT: Self = Self {
        max_splits: 8,
        split_size: 32,
        no_drafts: false,
        interleaved: false,
        separate_matrices: false,
        separate_ops: false,
        no_graph: false,
    };
}

pub struct Engine {
    tune: Tuning,
    pub cfg: Config,
    pub max_ctx: usize,
    // Dropped before the buffers it refers to.
    graph: Option<CudaGraph>,
    layers: Vec<Layer>,
    embd: Matrix,
    output: Option<Matrix>,
    output_norm: CudaSlice<f32>,
    st: State,
    kernels: Kernels,
    prompt: prompt::Prompt,
    /// Present if the model has a drafting layer.
    draft: Option<draft::Draft>,
    /// Present when any ablation switch is on.
    ablation: Option<ablation::Ablation>,
    /// Kernels launched per decode step.
    pub kernels_per_step: usize,
    /// Host copy of the position, for bounds checks.
    pos: usize,
    /// DeltaNet memories at an earlier position, to return to it. Empty without such layers.
    saved: Vec<DeltaMemory>,
    saved_pos: Option<usize>,
    stream: Arc<CudaStream>,
}

/// Blocks needed for `rows` rows at `rpw` rows per warp.
fn per_warp(rows: u32, rpw: u32) -> u32 {
    rows.div_ceil(WARPS * rpw)
}

/// SHAPE in kernels/heads.cuh.
fn attention_shape(c: &Config) -> Res<usize> {
    let per_kv = c.heads / c.kv_heads;
    let shape = per_kv * 1000 + c.head_dim;
    let known = match c.delta {
        None => [2128, 4128].contains(&shape) && c.rope_dims == c.head_dim,
        Some(_) => shape == 4256 && c.rope_dims == 64,
    };
    match known && c.heads == per_kv * c.kv_heads {
        true => Ok(shape),
        false => Err(format!(
            "unsupported attention: {} heads of {}, {} KV heads, {} rotated dimensions",
            c.heads, c.head_dim, c.kv_heads, c.rope_dims
        )
        .into()),
    }
}

fn delta_memories(layers: &mut [Layer]) -> impl Iterator<Item = &mut DeltaMemory> {
    layers.iter_mut().filter_map(|l| match &mut l.mixer {
        Mixer::Delta(d) => Some(&mut d.memory),
        Mixer::Attention(_) => None,
    })
}

impl Engine {
    pub fn load(ctx: &Arc<CudaContext>, g: &Gguf, max_ctx: usize) -> Res<Self> {
        Self::load_tuned(ctx, g, max_ctx, Tuning::DEFAULT)
    }

    pub fn load_tuned(ctx: &Arc<CudaContext>, g: &Gguf, max_ctx: usize, tune: Tuning) -> Res<Self> {
        let mut cfg = Config::read(g)?;
        cfg.drafts &= !tune.no_drafts;
        let shape = attention_shape(&cfg)?;
        if cfg.embd % 256 != 0 || cfg.embd > 4096 || cfg.ff % 256 != 0 {
            return Err("unsupported embedding or feed-forward size".into());
        }
        let ablating = tune.interleaved || tune.separate_matrices || tune.separate_ops;
        if ablating && (cfg.embd % 1024 != 0 || shape != 2128) {
            return Err("the ablation kernels only support Qwen3-0.6B and 1.7B".into());
        }
        let s = ctx.new_stream()?;
        let vector = |name: &str| -> Res<CudaSlice<f32>> { Ok(s.clone_htod(&g.f32s(name)?)?) };
        let cache = cfg.kv_heads * max_ctx * cfg.head_dim;
        // The drafting layer is stored like one more layer.
        let mut layers = (0..cfg.layers + cfg.drafts as usize)
            .map(|i| {
                let n = |t: &str| format!("blk.{i}.{t}.weight");
                let m = |t: &[&str]| {
                    Matrix::load(
                        &s,
                        g,
                        &t.iter().map(|t| n(t)).collect::<Vec<_>>(),
                        tune.interleaved,
                    )
                };
                let (qkv, mixer, o) = match cfg.delta_layer(i) {
                    Some(sizes) => (
                        m(&["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"])?,
                        Mixer::Delta(DeltaNet {
                            sizes,
                            conv: vector(&n("ssm_conv1d"))?,
                            alpha_bias: vector(&format!("blk.{i}.ssm_dt.bias"))?,
                            alpha_scale: vector(&format!("blk.{i}.ssm_a"))?,
                            norm: vector(&n("ssm_norm"))?,
                            memory: DeltaMemory::new(&s, &sizes)?,
                            log: s.alloc_zeros(draft::log_len(&cfg, &sizes))?,
                        }),
                        m(&["ssm_out"])?,
                    ),
                    None => (
                        m(&["attn_q", "attn_k", "attn_v"])?,
                        Mixer::Attention(Attention {
                            q_norm: vector(&n("attn_q_norm"))?,
                            k_norm: vector(&n("attn_k_norm"))?,
                            k_cache: s.alloc_zeros(cache)?,
                            v_cache: s.alloc_zeros(cache)?,
                        }),
                        m(&["attn_output"])?,
                    ),
                };
                Ok(Layer {
                    attn_norm: vector(&n("attn_norm"))?,
                    qkv,
                    mixer,
                    o,
                    ffn_norm: vector(&n(cfg.ffn_norm()))?,
                    gate_up: m(&["ffn_gate", "ffn_up"])?,
                    down: m(&["ffn_down"])?,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        let single = |name: &str| Matrix::load(&s, g, &[name.into()], tune.interleaved);
        let embd = single("token_embd.weight")?;
        let output = match g.tensors.contains_key("output.weight") {
            true => Some(single("output.weight")?),
            false => None,
        };
        let format = layers[0].qkv.format;
        let same = |l: &Layer| {
            [&l.qkv, &l.o, &l.gate_up, &l.down]
                .iter()
                .all(|m| m.format == format)
        };
        if !layers.iter().all(same) || format == 6 {
            return Err("all layers must be Q8_0 or all Q4_0".into());
        }
        if ablating && format == 4 {
            return Err("the ablation kernels only support Q8_0".into());
        }
        let draft = match cfg.drafts {
            true => {
                let layer = layers.pop().ok_or("the model has no layers")?;
                let head = output.as_ref().unwrap_or(&embd);
                Some(draft::Draft::load(ctx, &s, g, &cfg, layer, head)?)
            }
            false => None,
        };
        let module = match ablating {
            true => gpu::module(ctx, &format!("ablation_{format}"))?,
            false => gpu::module(ctx, &format!("decode_{format}"))?,
        };
        let module_for = |m: &Matrix| match m.format == format {
            true => Ok(module.clone()),
            false => gpu::module(ctx, &format!("decode_{}", m.format)),
        };
        let attention = gpu::module(ctx, &format!("attention_step_{shape}"))?;
        let kernels = Kernels {
            embed: gpu::kernel(&module_for(&embd)?, "embed")?,
            gemv_norm: gpu::kernel(&module, "gemv_norm")?,
            gemv_residual: gpu::kernel(&module, "gemv_residual")?,
            gemv_swiglu: gpu::kernel(&module, "gemv_swiglu")?,
            attention: gpu::kernel(&attention, "attention_step")?,
            delta: match cfg.delta {
                Some(_) => {
                    let m = gpu::module(ctx, "delta")?;
                    Some([gpu::kernel(&m, "delta_net")?, gpu::kernel(&m, "delta_try")?])
                }
                None => None,
            },
            final_norm: gpu::kernel(&module, "final_norm")?,
            lm_head: gpu::kernel(&module_for(output.as_ref().unwrap_or(&embd))?, "lm_head")?,
            advance: gpu::kernel(&module, "advance")?,
        };
        let half = cfg.rope_dims / 2;
        let freq: Vec<f32> = (0..half)
            .map(|i| (cfg.rope_base as f64).powf(-(i as f64) / half as f64) as f32)
            .collect();
        fn zeros<T: DeviceRepr + ValidAsZeroBits>(
            s: &Arc<CudaStream>,
            n: usize,
        ) -> gpu::Result<CudaSlice<T>> {
            s.alloc_zeros(n)
        }
        let z = cfg.head_outputs();
        let widest = layers.iter().map(|l| l.qkv.rows as usize).max();
        let widest = widest.ok_or("the model has no layers")?;
        let saved = (0..cfg.layers)
            .filter_map(|i| cfg.delta_layer(i))
            .map(|d| DeltaMemory::new(&s, &d))
            .collect::<gpu::Result<_>>()?;
        let st = State {
            h: zeros(&s, cfg.embd)?,
            qkv: zeros(&s, widest)?,
            zq: zeros(&s, z)?,
            zs: zeros(&s, z / 32)?,
            mq: zeros(&s, cfg.ff)?,
            ms: zeros(&s, cfg.ff / 32)?,
            xq: zeros(&s, cfg.embd)?,
            xs: zeros(&s, cfg.embd / 32)?,
            freq: s.clone_htod(&freq)?,
            partials: zeros(
                &s,
                cfg.heads * tune.max_splits as usize * (cfg.head_dim + 2),
            )?,
            arrived: zeros(&s, cfg.kv_heads)?,
            logits: zeros(&s, cfg.vocab)?,
            best: zeros(&s, 1)?,
            token: zeros(&s, 1)?,
            pos: zeros(&s, 1)?,
            history: zeros(&s, max_ctx)?,
        };
        let mut e = Self {
            tune,
            cfg,
            max_ctx,
            graph: None,
            layers,
            prompt: prompt::Prompt::new(ctx, &s, &cfg, widest, format, &embd, output.as_ref())?,
            draft,
            embd,
            output,
            output_norm: vector("output_norm.weight")?,
            st,
            kernels,
            ablation: match ablating {
                true => Some(ablation::Ablation::new(&module, &s, &cfg)?),
                false => None,
            },
            kernels_per_step: 0,
            pos: 0,
            saved,
            saved_pos: None,
            stream: s,
        };
        e.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
        let before = LAUNCHES.load(Relaxed);
        let recorded = e.record_step();
        let graph = e.stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
        recorded?;
        e.kernels_per_step = LAUNCHES.load(Relaxed) - before;
        e.graph = graph.filter(|_| !tune.no_graph);
        Ok(e)
    }

    /// Issues the kernels of one decode step.
    fn record_step(&self) -> gpu::Result<()> {
        use Arg::U;
        let (s, k, st, c) = (&*self.stream, &self.kernels, &self.st, self.cfg);

        launch(
            s,
            &k.embed,
            (c.embd as u32).div_ceil(THREADS),
            &[
                p(&self.embd.w, s),
                p(&self.embd.s, s),
                p(&st.token, s),
                p(&st.h, s),
                U(c.embd as u32),
            ],
        )?;
        for l in &self.layers {
            self.record_layer(l)?;
        }
        self.record_head()
    }

    /// Logits and greedy choice from the hidden state, then the move to the next position.
    fn record_head(&self) -> gpu::Result<()> {
        use Arg::{F, U};
        let (s, k, st, c) = (&*self.stream, &self.kernels, &self.st, self.cfg);
        let eps = F(c.rms_eps);
        let a = [
            p(&st.h, s),
            p(&self.output_norm, s),
            p(&st.xq, s),
            p(&st.xs, s),
            U(c.embd as u32),
            eps,
        ];
        launch(s, &k.final_norm, 1, &a)?;
        let m = self.output.as_ref().unwrap_or(&self.embd);
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&st.xq, s),
            p(&st.xs, s),
            p(&st.logits, s),
            p(&st.best, s),
            U(m.rows),
            U(m.cols),
            U(16),
        ];
        launch(s, &k.lm_head, per_warp(m.rows, 16), &a)?;
        launch(
            s,
            &k.advance,
            1,
            &[
                p(&st.token, s),
                p(&st.pos, s),
                p(&st.history, s),
                p(&st.best, s),
            ],
        )
    }

    fn record_layer(&self, l: &Layer) -> gpu::Result<()> {
        use Arg::{F, U};
        if let Some(a) = &self.ablation {
            return self.record_layer_ablated(a, l);
        }
        let (s, k, st, c) = (&*self.stream, &self.kernels, &self.st, self.cfg);
        let eps = F(c.rms_eps);
        let m = &l.qkv;
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&st.h, s),
            p(&l.attn_norm, s),
            p(&st.qkv, s),
            U(m.rows),
            U(m.cols),
            eps,
            U(4),
        ];
        launch(s, &k.gemv_norm, per_warp(m.rows, 4), &a)?;

        match &l.mixer {
            Mixer::Attention(a) => self.record_attention(a)?,
            Mixer::Delta(d) => self.record_delta(d, &st.qkv, &st.zq, &st.zs, 1, None)?,
        }

        let m = &l.o;
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&st.zq, s),
            p(&st.zs, s),
            p(&st.h, s),
            U(m.rows),
            U(m.cols),
            U(1),
        ];
        launch(s, &k.gemv_residual, per_warp(m.rows, 1), &a)?;

        let m = &l.gate_up;
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&st.h, s),
            p(&l.ffn_norm, s),
            p(&st.mq, s),
            p(&st.ms, s),
            U(c.ff as u32),
            U(m.cols),
            eps,
        ];
        launch(s, &k.gemv_swiglu, c.ff as u32 / 32, &a)?;

        let m = &l.down;
        let a = [
            p(&m.w, s),
            p(&m.s, s),
            p(&st.mq, s),
            p(&st.ms, s),
            p(&st.h, s),
            U(m.rows),
            U(m.cols),
            U(1),
        ];
        launch(s, &k.gemv_residual, per_warp(m.rows, 1), &a)?;
        Ok(())
    }

    /// DeltaNet for `tokens` consecutive tokens, for decoding and prompts alike. With a trial, the
    /// state only takes in the tokens of the previous trial that were accepted.
    fn record_delta(
        &self,
        l: &DeltaNet,
        qkv: &CudaSlice<f32>,
        zq: &CudaSlice<i8>,
        zs: &CudaSlice<f32>,
        tokens: usize,
        trial: Option<draft::Trial>,
    ) -> gpu::Result<()> {
        use Arg::{F, U};
        let s = &*self.stream;
        let mut a = vec![
            p(qkv, s),
            p(&l.conv, s),
            p(&l.alpha_bias, s),
            p(&l.alpha_scale, s),
            p(&l.norm, s),
            p(&l.memory.state, s),
            p(&l.memory.past, s),
            p(zq, s),
            p(zs, s),
            U(l.sizes.heads as u32),
            U(l.sizes.key_heads as u32),
            U(tokens as u32),
            F(self.cfg.rms_eps),
        ];
        let kernels = self.kernels.delta.as_ref();
        let [settled, trying] = kernels.expect("loaded for this architecture");
        let kernel = match trial {
            None => settled,
            Some(t) => {
                a.extend([p(&l.log, s), U(t.accepted as u32)]);
                trying
            }
        };
        launch(s, kernel, l.sizes.heads as u32, &a)
    }

    fn record_attention(&self, l: &Attention) -> gpu::Result<()> {
        use Arg::{F, U};
        let (s, k, st, c) = (&*self.stream, &self.kernels, &self.st, self.cfg);
        let eps = F(c.rms_eps);
        let a = [
            p(&st.qkv, s),
            p(&l.q_norm, s),
            p(&l.k_norm, s),
            p(&st.freq, s),
            p(&l.k_cache, s),
            p(&l.v_cache, s),
            p(&st.pos, s),
            p(&st.partials, s),
            p(&st.arrived, s),
            p(&st.zq, s),
            p(&st.zs, s),
            U(c.kv_heads as u32),
            U(self.max_ctx as u32),
            eps,
            U(self.tune.max_splits),
            U(self.tune.split_size),
        ];
        launch(
            s,
            &k.attention,
            c.kv_heads as u32 * self.tune.max_splits,
            &a,
        )
    }

    /// Runs one layer on a given hidden state at position `pos`, outside the graph. For tests.
    pub fn run_layer(&mut self, i: usize, pos: u32, h: &[f32]) -> Res<Vec<f32>> {
        self.stream.memcpy_htod(&[pos], &mut self.st.pos)?;
        self.stream.memcpy_htod(h, &mut self.st.h)?;
        self.record_layer(&self.layers[i])?;
        Ok(self.stream.clone_dtoh(&self.st.h)?)
    }

    /// Norm and quantization of `h` with the attention or feed-forward norm of layer `i`. For tests.
    pub fn quantized_norm(&mut self, i: usize, ffn: bool, h: &[f32]) -> Res<(Vec<i8>, Vec<f32>)> {
        self.stream.memcpy_htod(h, &mut self.st.h)?;
        let (s, l) = (&*self.stream, &self.layers[i]);
        let w = if ffn { &l.ffn_norm } else { &l.attn_norm };
        let a = [
            p(&self.st.h, s),
            p(w, s),
            p(&self.st.xq, s),
            p(&self.st.xs, s),
            Arg::U(self.cfg.embd as u32),
            Arg::F(self.cfg.rms_eps),
        ];
        launch(s, &self.kernels.final_norm, 1, &a)?;
        Ok((
            self.stream.clone_dtoh(&self.st.xq)?,
            self.stream.clone_dtoh(&self.st.xs)?,
        ))
    }

    /// KV cache of layer `i` as f16 bits, `[kv_head][position][head_dim]`. For tests.
    pub fn cache(&self, i: usize) -> Res<(Vec<u16>, Vec<u16>)> {
        let Mixer::Attention(l) = &self.layers[i].mixer else {
            return Err(format!("layer {i} has no KV cache").into());
        };
        Ok((
            self.stream.clone_dtoh(&l.k_cache)?,
            self.stream.clone_dtoh(&l.v_cache)?,
        ))
    }

    pub fn set_cache(&mut self, i: usize, k: &[u16], v: &[u16]) -> Res<()> {
        let Mixer::Attention(l) = &mut self.layers[i].mixer else {
            return Err(format!("layer {i} has no KV cache").into());
        };
        self.stream.memcpy_htod(k, &mut l.k_cache)?;
        Ok(self.stream.memcpy_htod(v, &mut l.v_cache)?)
    }

    /// State matrices, `[head][value dimension][key dimension]`, and convolution inputs, see
    /// `DeltaMemory`, of DeltaNet layer `i`. For tests.
    pub fn delta_memory(&self, i: usize) -> Res<(Vec<f32>, Vec<f32>)> {
        let Mixer::Delta(l) = &self.layers[i].mixer else {
            return Err(format!("layer {i} is not a DeltaNet layer").into());
        };
        let (s, m) = (&self.stream, &l.memory);
        let stored = s.clone_dtoh(&m.state)?;
        let mut state = vec![0.0; stored.len()];
        (stored.iter().enumerate()).for_each(|(i, v)| state[delta_position(i)] = *v);
        Ok((state, s.clone_dtoh(&m.past)?))
    }

    pub fn set_delta_memory(&mut self, i: usize, state: &[f32], past: &[f32]) -> Res<()> {
        let Mixer::Delta(l) = &mut self.layers[i].mixer else {
            return Err(format!("layer {i} is not a DeltaNet layer").into());
        };
        let state: Vec<f32> = (0..state.len()).map(|i| state[delta_position(i)]).collect();
        self.stream.memcpy_htod(&state, &mut l.memory.state)?;
        Ok(self.stream.memcpy_htod(past, &mut l.memory.past)?)
    }

    /// Quantized attention output and SwiGLU output of the last layer run: (zq, zs, mq, ms).
    #[allow(clippy::type_complexity)]
    pub fn activations(&self) -> Res<(Vec<i8>, Vec<f32>, Vec<i8>, Vec<f32>)> {
        let (s, st) = (&self.stream, &self.st);
        Ok((
            s.clone_dtoh(&st.zq)?,
            s.clone_dtoh(&st.zs)?,
            s.clone_dtoh(&st.mq)?,
            s.clone_dtoh(&st.ms)?,
        ))
    }

    /// Number of tokens processed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) -> Res<()> {
        self.stream.memset_zeros(&mut self.st.pos)?;
        self.stream.memset_zeros(&mut self.st.best)?;
        for m in delta_memories(&mut self.layers) {
            self.stream.memset_zeros(&mut m.state)?;
            self.stream.memset_zeros(&mut m.past)?;
        }
        self.pos = 0;
        self.saved_pos = None;
        self.reset_draft()
    }

    /// Remembers the current position, so that [`Self::truncate`] can return to it. Only needed
    /// for models with DeltaNet layers, whose memory cannot be rewound.
    pub fn checkpoint(&mut self) -> Res<()> {
        self.settle()?;
        self.catch_up()?;
        self.save_draft()?;
        for (m, saved) in delta_memories(&mut self.layers).zip(&mut self.saved) {
            self.stream.memcpy_dtod(&m.state, &mut saved.state)?;
            self.stream.memcpy_dtod(&m.past, &mut saved.past)?;
        }
        self.saved_pos = Some(self.pos);
        Ok(())
    }

    /// Forgets everything after the first `pos` tokens. The logits become meaningless until the next
    /// step or prompt. With DeltaNet layers, `pos` must be 0 or the last checkpoint.
    pub fn truncate(&mut self, pos: usize) -> Res<()> {
        if pos > self.pos {
            return Err(format!("cannot truncate to {pos}: only {} tokens", self.pos).into());
        }
        if pos == 0 {
            return self.reset();
        }
        self.settle()?;
        self.catch_up()?;
        if self.cfg.delta.is_some() && pos != self.pos {
            if self.saved_pos != Some(pos) {
                return Err(format!("cannot truncate to {pos}: no checkpoint there").into());
            }
            for (m, saved) in delta_memories(&mut self.layers).zip(&self.saved) {
                self.stream.memcpy_dtod(&saved.state, &mut m.state)?;
                self.stream.memcpy_dtod(&saved.past, &mut m.past)?;
            }
            self.restore_draft()?;
        }
        if self.saved_pos > Some(pos) {
            self.saved_pos = None;
        }
        self.stream.memcpy_htod(&[pos as u32], &mut self.st.pos)?;
        self.pos = pos;
        Ok(())
    }

    /// Greedy choice after the last processed token. Waits for queued work.
    pub fn greedy_token(&self) -> Res<u32> {
        Ok(self.stream.clone_dtoh(&self.st.token)?[0])
    }

    /// Sets the token that the next step processes, instead of the greedy choice.
    pub fn set_token(&mut self, token: u32) -> Res<()> {
        if token as usize >= self.cfg.vocab {
            return Err(format!("token {token} is out of range").into());
        }
        Ok(self.stream.memcpy_htod(&[token], &mut self.st.token)?)
    }

    /// Queues one decode step without waiting for it.
    pub fn step(&mut self) -> Res<()> {
        if self.pos >= self.max_ctx {
            return Err("context is full".into());
        }
        self.settle()?;
        self.leave_draft();
        match &self.graph {
            Some(g) => g.launch()?,
            None => self.record_step()?,
        }
        self.pos += 1;
        Ok(())
    }

    pub fn synchronize(&self) -> Res<()> {
        Ok(self.stream.synchronize()?)
    }

    /// Logits of the last step. Waits for it to finish.
    pub fn logits(&self) -> Res<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.st.logits)?)
    }

    /// Copies the logits of the last step into pinned memory and waits for them.
    pub fn logits_into(&self, out: &mut PinnedLogits) -> Res<()> {
        self.stream.memcpy_dtoh(&self.st.logits, &mut out.0)?;
        self.synchronize()
    }

    pub fn pinned_logits(&self) -> Res<PinnedLogits> {
        // SAFETY: the buffer is only read after `logits_into` has filled it.
        Ok(PinnedLogits(unsafe {
            self.stream
                .context()
                .alloc_pinned_with_flags(self.cfg.vocab, 0)?
        }))
    }

    /// Greedy choice after each processed position. Waits for queued steps.
    pub fn greedy_tokens(&self) -> Res<Vec<u32>> {
        let mut v = self.stream.clone_dtoh(&self.st.history)?;
        v.truncate(self.pos);
        Ok(v)
    }
}
