//! Less optimized ways to run a decode layer, for the ablation study. Same values, more kernels.
use super::{Engine, Layer, Matrix, Mixer, Res, per_warp};
use crate::gpu::Arg::{F, U};
use crate::gpu::{self, Arg, Kernel, THREADS, launch, p};
use crate::reference::Config;
use cudarc::driver::{CudaModule, CudaSlice, CudaStream};
use std::sync::Arc;

pub(super) struct Ablation {
    gemv: Kernel,
    gemv_up: Kernel,
    norm: Kernel,
    quant: Kernel,
    swiglu: Kernel,
    add: Kernel,
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    gate_up: CudaSlice<f32>,
    m: CudaSlice<f32>,
}

impl Ablation {
    pub fn new(module: &Arc<CudaModule>, s: &Arc<CudaStream>, c: &Config) -> Res<Self> {
        let f = |n: &str| gpu::kernel(module, n);
        Ok(Self {
            gemv: f("gemv")?,
            gemv_up: f("gemv_up")?,
            norm: f("norm_only")?,
            quant: f("quant_only")?,
            swiglu: f("swiglu_only")?,
            add: f("add_only")?,
            x: s.alloc_zeros(c.embd)?,
            y: s.alloc_zeros(c.embd)?,
            gate_up: s.alloc_zeros(c.ff * 2)?,
            m: s.alloc_zeros(c.ff)?,
        })
    }
}

impl Engine {
    /// Rows `first..first + rows` of a matrix: pointers to weights and scales.
    fn rows_at(&self, m: &Matrix, first: usize) -> [Arg; 2] {
        let (s, values) = (&*self.stream, first * m.cols as usize);
        match self.tune.interleaved {
            true => [p(&m.w, s).offset(values / 32 * 34), p(&m.s, s)],
            false => [
                p(&m.w, s).offset(values),
                p(&m.s, s).offset(values / 32 * 2),
            ],
        }
    }

    pub(super) fn record_layer_ablated(&self, a: &Ablation, l: &Layer) -> gpu::Result<()> {
        let (s, k, st, c) = (&*self.stream, &self.kernels, &self.st, self.cfg);
        let (d, ff, eps) = (c.embd as u32, c.ff as u32, F(c.rms_eps));
        let attn = c.heads * c.head_dim;
        let (one, split) = (!self.tune.separate_matrices, self.tune.separate_ops);
        let values = |n: u32| n.div_ceil(THREADS);

        // xq, xs = quant(norm(h))
        let norm_quant = |weight: &CudaSlice<f32>| {
            let args = [p(&st.h, s), p(weight, s), p(&a.x, s), U(d), eps];
            launch(s, &a.norm, 1, &args)?;
            launch(
                s,
                &a.quant,
                values(d),
                &[p(&a.x, s), p(&st.xq, s), p(&st.xs, s), U(d)],
            )
        };
        // y = W x for some rows of W and a quantized x.
        let gemv = |m: &Matrix, first: usize, rows: usize, x: [Arg; 2], y: Arg, rpw: u32| {
            let [w, ws] = self.rows_at(m, first);
            let r = rows as u32;
            let args = [w, ws, x[0], x[1], y, U(r), U(m.cols), U(rpw)];
            launch(s, &a.gemv, per_warp(r, rpw), &args)
        };
        // The same with x = quant(norm(h)) computed inside the kernel.
        let gemv_norm = |m: &Matrix, first: usize, rows: usize, norm, y: Arg| {
            let [w, ws] = self.rows_at(m, first);
            let r = rows as u32;
            let args = [w, ws, p(&st.h, s), norm, y, U(r), U(m.cols), eps, U(4)];
            launch(s, &k.gemv_norm, per_warp(r, 4), &args)
        };
        // h += W x
        let residual = |m: &Matrix, x: [Arg; 2]| {
            if !split {
                let [w, ws] = self.rows_at(m, 0);
                let args = [w, ws, x[0], x[1], p(&st.h, s), U(m.rows), U(m.cols), U(1)];
                return launch(s, &k.gemv_residual, per_warp(m.rows, 1), &args);
            }
            gemv(m, 0, m.rows as usize, x, p(&a.y, s), 1)?;
            launch(s, &a.add, values(d), &[p(&st.h, s), p(&a.y, s), U(d)])
        };
        let x = [p(&st.xq, s), p(&st.xs, s)];

        let qkv: &[(usize, usize)] = match one {
            true => &[(0, attn * 2)],
            false => &[(0, attn), (attn, attn / 2), (attn * 3 / 2, attn / 2)],
        };
        if split {
            norm_quant(&l.attn_norm)?;
        }
        for &(first, rows) in qkv {
            let y = p(&st.qkv, s).offset(first * 4);
            match split {
                true => gemv(&l.qkv, first, rows, x, y, 4)?,
                false => gemv_norm(&l.qkv, first, rows, p(&l.attn_norm, s), y)?,
            }
        }
        match &l.mixer {
            Mixer::Attention(a) => self.record_attention(a)?,
            Mixer::Delta(_) => unreachable!("refused when loading"),
        }
        residual(&l.o, [p(&st.zq, s), p(&st.zs, s)])?;

        let m = [p(&st.mq, s), p(&st.ms, s)];
        if split {
            norm_quant(&l.ffn_norm)?;
            let parts: &[(usize, usize)] = match one {
                true => &[(0, c.ff * 2)],
                false => &[(0, c.ff), (c.ff, c.ff)],
            };
            for &(first, rows) in parts {
                gemv(
                    &l.gate_up,
                    first,
                    rows,
                    x,
                    p(&a.gate_up, s).offset(first * 4),
                    4,
                )?;
            }
            launch(
                s,
                &a.swiglu,
                values(ff),
                &[p(&a.gate_up, s), p(&a.m, s), U(ff)],
            )?;
            launch(s, &a.quant, values(ff), &[p(&a.m, s), m[0], m[1], U(ff)])?;
        } else if one {
            let [w, ws] = self.rows_at(&l.gate_up, 0);
            let (h, norm) = (p(&st.h, s), p(&l.ffn_norm, s));
            let args = [w, ws, h, norm, m[0], m[1], U(ff), U(d), eps];
            launch(s, &k.gemv_swiglu, ff / 32, &args)?;
        } else {
            let gate = p(&a.gate_up, s);
            gemv_norm(&l.gate_up, 0, c.ff, p(&l.ffn_norm, s), gate)?;
            let [w, ws] = self.rows_at(&l.gate_up, c.ff);
            let (h, norm) = (p(&st.h, s), p(&l.ffn_norm, s));
            launch(
                s,
                &a.gemv_up,
                ff / 32,
                &[w, ws, h, norm, gate, m[0], m[1], U(d), eps],
            )?;
        }
        residual(&l.down, m)
    }
}
