//! Straightforward CPU implementation of Qwen3 and Qwen3.5, used only to check the GPU engine.
//! Written for clarity: weights are fully dequantized and nothing is fused or approximated.
use crate::gguf::{Error, Gguf, Value};
use half::f16;
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub layers: usize,
    pub embd: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    /// Leading dimensions of each head that are rotated by position.
    pub rope_dims: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    /// Only in Qwen3.5.
    pub delta: Option<Delta>,
    /// Whether the file has a layer after the others that guesses the token after the next one.
    pub drafts: bool,
}

/// Qwen3.5 replaces most attention layers by Gated DeltaNet layers, whose memory of the past is a
/// matrix of fixed size per head. Its remaining attention layers have an output gate.
#[derive(Debug, Clone, Copy)]
pub struct Delta {
    /// Every `interval`-th layer is an attention layer.
    pub interval: usize,
    /// Value heads. Head `i` takes query and key from key head `i % key_heads`.
    pub heads: usize,
    pub key_heads: usize,
}

/// Width of a DeltaNet head.
pub const DELTA_DIM: usize = 128;
/// Tokens a DeltaNet layer's convolution sees, including the current one.
pub const CONV: usize = 4;

impl Delta {
    /// Width of the merged q, k, v projection.
    pub fn qkv(&self) -> usize {
        (2 * self.key_heads + self.heads) * DELTA_DIM
    }
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Self, Error> {
        let arch = match g.meta.get("general.architecture") {
            Some(Value::Str(a)) if a == "qwen3" || a == "qwen35" => a,
            other => return Err(format!("unsupported architecture {other:?}").into()),
        };
        let int = |key: &str| g.int(&format!("{arch}.{key}"));
        let head_dim = int("attention.key_length")?;
        let (mut layers, mut rope_dims, mut delta) = (int("block_count")?, head_dim, None);
        let mut drafts = false;
        if arch == "qwen35" {
            // Layers for multi-token prediction come last and are not part of the model proper.
            let extra = int("nextn_predict_layers").unwrap_or(0);
            layers -= extra;
            drafts = extra == 1
                && g.tensors
                    .contains_key(&format!("blk.{layers}.nextn.eh_proj.weight"));
            rope_dims = int("rope.dimension_count")?;
            let sizes = [int("ssm.state_size")?, int("ssm.conv_kernel")?];
            if sizes != [DELTA_DIM, CONV] {
                return Err(format!("unsupported DeltaNet sizes {sizes:?}").into());
            }
            delta = Some(Delta {
                interval: int("full_attention_interval")?,
                heads: int("ssm.time_step_rank")?,
                key_heads: int("ssm.group_count")?,
            });
        }
        Ok(Self {
            layers,
            embd: int("embedding_length")?,
            ff: int("feed_forward_length")?,
            heads: int("attention.head_count")?,
            kv_heads: int("attention.head_count_kv")?,
            head_dim,
            vocab: g.tensor("token_embd.weight")?.0.dims[1],
            rope_dims,
            rope_base: g.float(&format!("{arch}.rope.freq_base"))?,
            rms_eps: g.float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?,
            delta,
            drafts,
        })
    }

    /// The DeltaNet sizes if layer `i` is such a layer. The drafting layer, number `layers`, is not.
    pub fn delta_layer(&self, i: usize) -> Option<Delta> {
        self.delta
            .filter(|d| i < self.layers && !(i + 1).is_multiple_of(d.interval))
    }

    /// Outputs of all heads of a layer, for the widest kind of layer.
    pub fn head_outputs(&self) -> usize {
        let delta = self.delta.map_or(0, |d| d.heads * DELTA_DIM);
        delta.max(self.heads * self.head_dim)
    }

    /// Name of the norm before the feed-forward part.
    pub fn ffn_norm(&self) -> &'static str {
        match self.delta {
            Some(_) => "post_attention_norm",
            None => "ffn_norm",
        }
    }
}

/// The part of a layer that combines tokens.
enum Mixer {
    Attention {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
    Delta(DeltaWeights),
}

struct DeltaWeights {
    sizes: Delta,
    qkv: Vec<f32>,
    /// Output gate, one value per output of the heads.
    gate: Vec<f32>,
    /// One value per head: how fast the state decays, and how strongly it is updated.
    alpha: Vec<f32>,
    beta: Vec<f32>,
    alpha_bias: Vec<f32>,
    alpha_scale: Vec<f32>,
    /// `CONV` weights per channel of qkv, oldest token first.
    conv: Vec<f32>,
    norm: Vec<f32>,
}

/// What a DeltaNet layer remembers.
#[derive(Clone, Default)]
pub struct DeltaState {
    /// `[head][value dimension][key dimension]`
    pub s: Vec<f32>,
    /// The last `CONV - 1` outputs of the qkv projection, oldest first.
    pub conv: Vec<f32>,
}

struct Layer {
    attn_norm: Vec<f32>,
    mixer: Mixer,
    o: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

/// What turns an attention layer into one that drafts tokens (multi-token prediction). Its input is
/// `eh * [norm(embedding of a token), norm(hidden state before that token)]`, and its output
/// predicts the token after that one. Hidden states are taken after the model's output norm.
struct Draft {
    eh: Vec<f32>,
    embd_norm: Vec<f32>,
    hidden_norm: Vec<f32>,
    output_norm: Vec<f32>,
}

/// Intermediate values of one layer, after any rounding.
#[derive(Default)]
pub struct LayerTrace {
    /// Attention output before the output matrix, all heads.
    pub z: Vec<f32>,
    /// SwiGLU output before the down matrix.
    pub m: Vec<f32>,
}

/// Clones share the weights, which take several GB, and have their own KV cache.
#[derive(Clone)]
pub struct Reference {
    pub cfg: Config,
    embd: Arc<Vec<f32>>,
    output_norm: Vec<f32>,
    /// `None` when the model ties the output matrix to the embeddings.
    output: Option<Arc<Vec<f32>>>,
    /// With `cfg.drafts`, the drafting layer comes last.
    layers: Arc<Vec<Layer>>,
    draft: Option<Arc<Draft>>,
    /// Per layer, `kv_heads * head_dim` values per past position.
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// Per layer, empty for attention layers.
    delta: Vec<DeltaState>,
    pos: usize,
    /// Round activations to 8 bits and the KV cache to f16, exactly as the GPU engine does.
    pub gpu_rounding: bool,
}

/// Q8 round trip per 32 values: scale = max|x| / 127.
pub fn quant_round_trip(x: &mut [f32]) {
    for g in x.chunks_mut(32) {
        let scale = g.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        g.iter_mut()
            .for_each(|v| *v = (*v * inv).round_ties_even() * scale);
    }
}

fn f16_round_trip(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = f16::from_f32(*v).to_f32());
}

pub fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.par_chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean as f32 + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * inv * w).collect()
}

/// Rotates pairs `(i, i + d/2)`, the layout Qwen uses.
pub fn rope(x: &mut [f32], pos: usize, base: f32) {
    let half = x.len() / 2;
    for i in 0..half {
        let angle = pos as f64 * (base as f64).powf(-(i as f64) / half as f64);
        let (s, c) = (angle.sin() as f32, angle.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Adds up in f64. With f32 sums the reference was less exact than the GPU it is meant to check.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| *a as f64 * *b as f64)
        .sum::<f64>() as f32
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// One token through a Gated DeltaNet layer, up to the output matrix. Each head keeps a matrix S
/// that maps keys to values. A token first weakens S by a learned factor, then corrects it so that
/// its key maps closer to its value, and finally reads S with its query.
fn delta_net(w: &DeltaWeights, st: &mut DeltaState, x: &[f32], eps: f32) -> Vec<f32> {
    const D: usize = DELTA_DIM;
    let key_heads = w.sizes.key_heads;
    let width = w.sizes.qkv();
    let (gate, alpha, beta) = (matvec(&w.gate, x), matvec(&w.alpha, x), matvec(&w.beta, x));
    // A convolution over the last tokens, separately for each channel.
    st.conv.extend(matvec(&w.qkv, x));
    let qkv: Vec<f32> = (0..width)
        .map(|c| {
            silu(
                (0..CONV)
                    .map(|t| st.conv[t * width + c] * w.conv[c * CONV + t])
                    .sum(),
            )
        })
        .collect();
    st.conv.drain(..width);
    let unit = |v: &[f32]| -> Vec<f32> {
        let inv = 1.0 / (dot(v, v) + eps).sqrt();
        v.iter().map(|v| v * inv).collect()
    };
    let mut out = vec![];
    for (i, s) in st.s.as_chunks_mut::<{ D * D }>().0.iter_mut().enumerate() {
        let at = i % key_heads * D;
        let (q, k) = (unit(&qkv[at..][..D]), unit(&qkv[key_heads * D + at..][..D]));
        let v = &qkv[(2 * key_heads + i) * D..][..D];
        let softplus = (alpha[i] + w.alpha_bias[i]).exp().ln_1p();
        let decay = (softplus * w.alpha_scale[i]).exp();
        let strength = 1.0 / (1.0 + (-beta[i]).exp());
        let read: Vec<f32> = (s.as_chunks_mut::<D>().0.iter_mut().zip(v))
            .map(|(row, v)| {
                row.iter_mut().for_each(|s| *s *= decay);
                let change = strength * (v - dot(row, &k));
                row.iter_mut().zip(&k).for_each(|(s, k)| *s += change * k);
                dot(row, &q) / (D as f32).sqrt()
            })
            .collect();
        let gate = &gate[i * D..][..D];
        out.extend((rms_norm(&read, &w.norm, eps).iter().zip(gate)).map(|(y, g)| y * silu(*g)));
    }
    out
}

impl Reference {
    pub fn load(g: &Gguf) -> Result<Self, Error> {
        Self::load_layers(g, usize::MAX)
    }

    /// With fewer than all layers, loads only these and no embedding or output matrix, to check
    /// layers of models that do not fit into memory in F32. `embed` and `finish` do not work then.
    pub fn load_layers(g: &Gguf, limit: usize) -> Result<Self, Error> {
        let mut cfg = Config::read(g)?;
        let all = limit >= cfg.layers;
        cfg.drafts &= all;
        cfg.layers = cfg.layers.min(limit);
        let count = cfg.layers + cfg.drafts as usize;
        let layers = (0..count)
            .into_par_iter()
            .map(|i| {
                let t = |n: &str| g.f32s(&format!("blk.{i}.{n}.weight"));
                let (mixer, o) = match cfg.delta_layer(i) {
                    Some(sizes) => (
                        Mixer::Delta(DeltaWeights {
                            sizes,
                            qkv: t("attn_qkv")?,
                            gate: t("attn_gate")?,
                            alpha: t("ssm_alpha")?,
                            beta: t("ssm_beta")?,
                            alpha_bias: g.f32s(&format!("blk.{i}.ssm_dt.bias"))?,
                            alpha_scale: g.f32s(&format!("blk.{i}.ssm_a"))?,
                            conv: t("ssm_conv1d")?,
                            norm: t("ssm_norm")?,
                        }),
                        t("ssm_out")?,
                    ),
                    None => (
                        Mixer::Attention {
                            q: t("attn_q")?,
                            k: t("attn_k")?,
                            v: t("attn_v")?,
                            q_norm: t("attn_q_norm")?,
                            k_norm: t("attn_k_norm")?,
                        },
                        t("attn_output")?,
                    ),
                };
                Ok(Layer {
                    attn_norm: t("attn_norm")?,
                    mixer,
                    o,
                    ffn_norm: t(cfg.ffn_norm())?,
                    gate: t("ffn_gate")?,
                    up: t("ffn_up")?,
                    down: t("ffn_down")?,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let draft = match cfg.drafts {
            true => {
                let t = |n: &str| g.f32s(&format!("blk.{}.nextn.{n}.weight", cfg.layers));
                Some(Arc::new(Draft {
                    eh: t("eh_proj")?,
                    embd_norm: t("enorm")?,
                    hidden_norm: t("hnorm")?,
                    output_norm: t("shared_head_norm")?,
                }))
            }
            false => None,
        };
        let output = match all && g.tensors.contains_key("output.weight") {
            true => Some(g.f32s("output.weight")?.into()),
            false => None,
        };
        Ok(Self {
            cfg,
            embd: match all {
                true => g.f32s("token_embd.weight")?.into(),
                false => Default::default(),
            },
            output_norm: g.f32s("output_norm.weight")?,
            output,
            layers: Arc::new(layers),
            draft,
            kv: vec![Default::default(); count],
            delta: (0..count)
                .map(|i| match cfg.delta_layer(i) {
                    Some(d) => DeltaState {
                        s: vec![0.0; d.heads * DELTA_DIM * DELTA_DIM],
                        conv: vec![0.0; (CONV - 1) * d.qkv()],
                    },
                    None => Default::default(),
                })
                .collect(),
            pos: 0,
            gpu_rounding: false,
        })
    }

    pub fn embed(&self, token: usize) -> Vec<f32> {
        self.embd[token * self.cfg.embd..][..self.cfg.embd].to_vec()
    }

    /// Applies layer `i`, see [`Self::layer_traced`].
    pub fn layer(&mut self, i: usize, h: &mut [f32]) {
        self.layer_traced(i, h);
    }

    /// Applies layer `i` to the hidden state at the current position, updating its memory.
    pub fn layer_traced(&mut self, i: usize, h: &mut [f32]) -> LayerTrace {
        let c = self.cfg;
        let rounding = self.gpu_rounding;
        let quant = |x: &mut [f32]| {
            if rounding {
                quant_round_trip(x)
            }
        };
        let layers = self.layers.clone();
        let l = &layers[i];
        let mut x = rms_norm(h, &l.attn_norm, c.rms_eps);
        quant(&mut x);
        let mut z = match &l.mixer {
            Mixer::Delta(w) => delta_net(w, &mut self.delta[i], &x, c.rms_eps),
            Mixer::Attention { .. } => self.attention(i, &l.mixer, &x),
        };
        quant(&mut z);
        let mut trace = LayerTrace {
            z: z.clone(),
            ..Default::default()
        };
        h.iter_mut()
            .zip(matvec(&l.o, &z))
            .for_each(|(a, b)| *a += b);

        let mut x = rms_norm(h, &l.ffn_norm, c.rms_eps);
        quant(&mut x);
        let (g, u) = (matvec(&l.gate, &x), matvec(&l.up, &x));
        let mut m: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        quant(&mut m);
        h.iter_mut()
            .zip(matvec(&l.down, &m))
            .for_each(|(a, b)| *a += b);
        trace.m = m;
        trace
    }

    /// Output of all heads of attention layer `i` for input `x`.
    fn attention(&mut self, i: usize, mixer: &Mixer, x: &[f32]) -> Vec<f32> {
        let Mixer::Attention {
            q,
            k,
            v,
            q_norm,
            k_norm,
        } = mixer
        else {
            unreachable!("not an attention layer")
        };
        let c = self.cfg;
        let hd = c.head_dim;
        let heads = |y: &mut [f32], norm: &[f32]| {
            for head in y.chunks_exact_mut(hd) {
                let mut n = rms_norm(head, norm, c.rms_eps);
                rope(&mut n[..c.rope_dims], self.pos, c.rope_base);
                head.copy_from_slice(&n);
            }
        };
        let (mut q, mut k, mut v) = (matvec(q, x), matvec(k, x), matvec(v, x));
        // With an output gate, each query head is followed by its gate.
        let mut gates = vec![];
        if c.delta.is_some() {
            let pairs = q.chunks_exact(2 * hd);
            gates = pairs.clone().flat_map(|p| p[hd..].to_vec()).collect();
            q = pairs.flat_map(|p| p[..hd].to_vec()).collect();
        }
        heads(&mut q, q_norm);
        heads(&mut k, k_norm);
        if self.gpu_rounding {
            f16_round_trip(&mut k);
            f16_round_trip(&mut v);
        }
        let (kc, vc) = &mut self.kv[i];
        kc.extend(k);
        vc.extend(v);

        let stride = c.kv_heads * hd;
        let mut z = vec![0.0f32; c.heads * hd];
        for (i, (qh, out)) in q.chunks_exact(hd).zip(z.chunks_exact_mut(hd)).enumerate() {
            let off = i / (c.heads / c.kv_heads) * hd;
            let mut p: Vec<f32> = (0..=self.pos)
                .map(|t| dot(qh, &kc[t * stride + off..][..hd]) / (hd as f32).sqrt())
                .collect();
            let max = p.iter().copied().fold(f32::MIN, f32::max);
            p.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f32 = p.iter().sum();
            for (t, s) in p.iter().enumerate() {
                let v = &vc[t * stride + off..][..hd];
                out.iter_mut().zip(v).for_each(|(o, v)| *o += s / sum * v);
            }
        }
        (z.iter_mut().zip(&gates)).for_each(|(z, g)| *z /= 1.0 + (-g).exp());
        z
    }

    /// State of DeltaNet layer `i`.
    pub fn delta_state(&self, i: usize) -> &DeltaState {
        &self.delta[i]
    }

    /// KV cache of layer `i`, `[position][kv_head][head_dim]`.
    pub fn cache(&self, i: usize) -> (&[f32], &[f32]) {
        (&self.kv[i].0, &self.kv[i].1)
    }

    /// Moves to the next position, after all layers have seen the current one.
    pub fn advance(&mut self) {
        self.pos += 1;
    }

    /// Output norm and matrix; also moves to the next position.
    pub fn finish(&mut self, h: &[f32]) -> Vec<f32> {
        self.advance();
        self.logits(self.normalized(h))
    }

    /// Output norm, whose result the drafting layer builds on.
    pub fn normalized(&self, h: &[f32]) -> Vec<f32> {
        rms_norm(h, &self.output_norm, self.cfg.rms_eps)
    }

    fn logits(&self, mut x: Vec<f32>) -> Vec<f32> {
        if self.gpu_rounding {
            quant_round_trip(&mut x);
        }
        matvec(self.output.as_ref().unwrap_or(&self.embd), &x)
    }

    /// Guesses the token after `token`, which stands `ahead` places after the next position.
    /// `hidden` is the normalized hidden state of the token before it: from [`Self::normalized`],
    /// all zeros at position 0, or for `ahead > 0` the one returned for the previous guess. Returns
    /// the logits and the hidden state. Needs a call with `ahead` = 0 for every position; what
    /// guesses left in the layer's memory is dropped then.
    pub fn draft(&mut self, hidden: &[f32], token: usize, ahead: usize) -> (Vec<f32>, Vec<f32>) {
        let (c, i) = (self.cfg, self.cfg.layers);
        let d = self.draft.clone().expect("the model has a drafting layer");
        let start = self.pos;
        self.pos += ahead;
        let used = self.pos * c.kv_heads * c.head_dim;
        assert!(self.kv[i].0.len() >= used, "earlier positions are missing");
        self.kv[i].0.truncate(used);
        self.kv[i].1.truncate(used);

        let mut x = rms_norm(&self.embed(token), &d.embd_norm, c.rms_eps);
        x.extend(rms_norm(hidden, &d.hidden_norm, c.rms_eps));
        if self.gpu_rounding {
            quant_round_trip(&mut x);
        }
        let mut h = matvec(&d.eh, &x);
        self.layer(i, &mut h);
        let h = rms_norm(&h, &d.output_norm, c.rms_eps);
        self.pos = start;
        (self.logits(h.clone()), h)
    }

    /// Feeds one token and returns the logits for the next one.
    pub fn step(&mut self, token: usize) -> Vec<f32> {
        let mut h = self.embed(token);
        for i in 0..self.cfg.layers {
            self.layer(i, &mut h);
        }
        self.finish(&h)
    }
}
