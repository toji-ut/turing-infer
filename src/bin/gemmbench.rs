//! Ceiling for prompt processing: runs only the matrix-matrix products of one batch of tokens,
//! for several tile shapes, after checking each one against the f64 CPU reference.
//!
//! Usage: gemmbench [TOKENS=512] [REPS=10] [BITS=8|4]. Prints one JSON line per model and shape.
//! For small token counts it also runs the kernels that read every weight once, in the versions
//! that E11 compares (kernels/several.cuh, held.cuh).
use cudarc::driver::{DevicePtr, result};
use serde_json::json;
use std::ffi::c_void;
use std::time::Instant;
use turing_infer::gemv::{DeviceQ8, HostQ8};
use turing_infer::gpu;

/// (rows per block, tokens per block, name)
const SHAPES: [(u32, u32, &str); 18] = [
    (64, 64, "gemm_4x4_64x64_128"),
    (64, 128, "gemm_4x8_64x128_128"),
    (96, 128, "gemm_6x8_96x128_64"),
    (96, 128, "gemm_6x8_96x128_128"),
    (128, 128, "gemm_8x8_128x128_64"),
    (96, 32, "gemm_6x2_96x32_128"),
    (128, 32, "gemm_8x2_128x32_128"),
    (192, 32, "gemm_12x2_192x32_128"),
    (96, 32, "gemm_12x1_96x32_128"),
    (96, 64, "gemm_6x4_96x64_128"),
    (128, 64, "gemm_8x4_128x64_128"),
    (192, 64, "gemm_12x4_192x64_128"),
    (128, 32, "gemm_4x4_128x32_128"),
    (192, 32, "gemm_6x4_192x32_128"),
    (256, 32, "gemm_8x4_256x32_128"),
    (96, 16, "gemm_6x1_96x16_128"),
    (192, 16, "gemm_12x1_192x16_128"),
    (192, 8, "gemm_6x1_192x8_128"),
];

/// Token counts with a kernel in kernels/gemmbench.cu that takes exactly that many.
const SEVERAL: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];

/// Tokens and rows per warp of the kernels that hold the activations in registers.
const HELD: [(usize, u32); 15] = [
    (1, 8),
    (1, 16),
    (1, 32),
    (2, 4),
    (2, 8),
    (2, 16),
    (3, 5),
    (3, 10),
    (4, 4),
    (4, 8),
    (5, 3),
    (5, 6),
    (6, 5),
    (8, 2),
    (8, 4),
];

/// Warps that share weights, tokens per warp and rows per warp. For exactly as many tokens as the
/// product of the first two.
const GANGS: [(u32, u32, u32); 5] = [(2, 8, 4), (4, 8, 4), (4, 4, 8), (8, 4, 8), (8, 4, 4)];

/// Name, layers, width of the hidden state, stacked input projections, width of the mixer's
/// output, feed-forward width. For Qwen3.5 the numbers of a DeltaNet layer.
const MODELS: [(&str, usize, usize, usize, usize, usize); 5] = [
    ("Qwen3-0.6B", 28, 1024, 4096, 2048, 3072),
    ("Qwen3-1.7B", 28, 2048, 4096, 2048, 6144),
    ("Qwen3.5-2B", 24, 2048, 8224, 2048, 6144),
    ("Qwen3.5-4B", 32, 2560, 12352, 4096, 9216),
    ("Qwen3.5-9B", 32, 4096, 12352, 4096, 12288),
];

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut a = std::env::args().skip(1);
    let tokens: usize = a.next().map_or(Ok(512), |s| s.parse())?;
    let reps: usize = a.next().map_or(Ok(10), |s| s.parse())?;
    let format = a.next().unwrap_or("8".into());
    let four_bits = match format.as_str() {
        "8" => false,
        "4" => true,
        _ => return Err("BITS must be 8 or 4".into()),
    };
    let ctx = gpu::open()?;
    let s = ctx.new_stream()?;
    let shapes = |tokens: usize| {
        let gemm = SHAPES.iter().map(|&(r, t, n)| (r, t, n.to_string()));
        let several = SEVERAL.iter().filter(move |&&n| n == tokens).flat_map(|n| {
            [1, 4].into_iter().flat_map(move |per_warp| {
                ["cached", "staged"]
                    .map(|k| (per_warp * 8, *n as u32, format!("{k}_{n}_{per_warp}")))
            })
        });
        let held = HELD.iter().filter(move |h| h.0 == tokens);
        let held = held.map(|&(n, r)| (r * 8, n as u32, format!("held_{n}_{r}")));
        let gangs = GANGS.iter().filter(move |g| (g.0 * g.1) as usize == tokens);
        let gangs = gangs.map(|&(g, n, r)| (8 / g * r, g * n, format!("gang_{g}_{n}_{r}")));
        gemm.filter(move |s| !four_bits || s.2.ends_with("_128"))
            .chain(several)
            .chain(held)
            .chain(gangs)
            .collect::<Vec<_>>()
    };
    // Random weights; with 4 bits, in -8..=7.
    let random = |rows, cols, seed| {
        let mut m = HostQ8::random(rows, cols, seed);
        if four_bits {
            m.weights.iter_mut().for_each(|w| *w >>= 4);
        }
        m
    };
    let upload = |m: &HostQ8| -> gpu::Result<DeviceQ8> {
        let mut d = m.upload(&s)?;
        if four_bits {
            let pack = |g: &[i8; 32]| -> [i8; 16] {
                std::array::from_fn(|j| (g[j] & 15) | g[j + 16] << 4)
            };
            let packed: Vec<i8> = m.weights.as_chunks().0.iter().flat_map(pack).collect();
            d.weights = s.clone_htod(&packed)?;
        }
        Ok(d)
    };
    let module = gpu::module(&ctx, &format!("gemmbench_{format}"))?;

    let run = |name: &str, br: u32, bt: u32, m: &DeviceQ8, xq: u64, xs: u64, y: u64, n: u32| {
        let f = module.load_function(name)?;
        let (mut w, mut ws) = (m.weights.device_ptr(&s).0, m.scales.device_ptr(&s).0);
        let (mut xq, mut xs, mut y) = (xq, xs, y);
        let (mut rows, mut cols, mut n) = (m.rows as u32, m.cols as u32, n);
        let grid = rows.div_ceil(br) * n.div_ceil(bt);
        let mut args = [
            &mut w as *mut u64 as *mut c_void,
            &mut ws as *mut u64 as *mut c_void,
            &mut xq as *mut u64 as *mut c_void,
            &mut xs as *mut u64 as *mut c_void,
            &mut y as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
        ];
        // SAFETY: arguments match the VARIANT macro in kernels/gemmbench.cu; buffers are sized below.
        unsafe {
            result::launch_kernel(
                f.cu_function(),
                (grid, 1, 1),
                (256, 1, 1),
                0,
                s.cu_stream(),
                &mut args,
            )
        }
    };

    // Correctness first, with a token count that fills no tile exactly.
    for n in [137, 16, 32].into_iter().chain(SEVERAL) {
        let (rows, cols) = (1000, 1024);
        let host = random(rows, cols, 3);
        let x = HostQ8::random(n, cols, 4).weights;
        let xs: Vec<f32> = (0..n * cols / 32)
            .map(|b| 0.01 + (b % 97) as f32 * 1e-4)
            .collect();
        let (dev, dx, dxs) = (upload(&host)?, s.clone_htod(&x)?, s.clone_htod(&xs)?);
        let want: Vec<f64> = (0..n)
            .flat_map(|t| host.multiply(&x[t * cols..][..cols], &xs[t * cols / 32..][..cols / 32]))
            .collect();
        let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
        for (br, bt, name) in shapes(n) {
            let y = s.clone_htod(&vec![f32::NAN; n * rows])?;
            let (x, xs) = (dx.device_ptr(&s).0, dxs.device_ptr(&s).0);
            run(&name, br, bt, &dev, x, xs, y.device_ptr(&s).0, n as u32)?;
            let got = s.clone_dtoh(&y)?;
            let errors = (want.iter().zip(&got)).map(|(a, b)| (a - *b as f64).abs() / rms);
            let worst = errors.fold(0.0, |m: f64, e| match e.is_nan() {
                true => f64::INFINITY,
                false => m.max(e),
            });
            assert!(
                worst < 1e-5,
                "{name}, {n} tokens: max error {worst:e} of rms"
            );
        }
    }

    for (model, count, d, qkv, z, ff) in MODELS {
        // Distinct weights per layer, so caches see the real footprint. Four layers stand for all.
        const DISTINCT: usize = 4;
        let layers: Vec<Vec<DeviceQ8>> = (0..DISTINCT)
            .map(|l| {
                [(qkv, d), (d, z), (2 * ff, d), (d, ff)]
                    .iter()
                    .map(|&(r, c)| upload(&random(r, c, 10 + l as u64)))
                    .collect::<gpu::Result<Vec<_>>>()
            })
            .collect::<gpu::Result<_>>()?;
        let xq = s.clone_htod(&HostQ8::random(tokens, ff, 5).weights)?;
        let xs = s.clone_htod(&vec![0.01f32; tokens * ff / 32])?;
        let y = s.alloc_zeros::<f32>(tokens * 2 * ff)?;
        for (br, bt, name) in shapes(tokens) {
            let mut ms = vec![];
            for rep in 0..=reps {
                s.synchronize()?;
                let t = Instant::now();
                for _ in 0..count / DISTINCT {
                    for m in layers.iter().flatten() {
                        run(
                            &name,
                            br,
                            bt,
                            m,
                            xq.device_ptr(&s).0,
                            xs.device_ptr(&s).0,
                            y.device_ptr(&s).0,
                            tokens as u32,
                        )?;
                    }
                }
                s.synchronize()?;
                if rep > 0 {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            ms.sort_by(f64::total_cmp);
            let med = ms[reps / 2];
            let macs = (count * tokens * d * (qkv + z + 3 * ff)) as f64;
            println!(
                "{}",
                json!({"model": model, "bits": format, "shape": name, "tokens": tokens, "median_ms": med,
                "min_ms": ms[0], "max_ms": ms[reps - 1], "ceiling_tokens_per_s": tokens as f64 / med * 1e3,
                "dp4a_per_s": macs / 4.0 / med * 1e3})
            );
        }
    }
    Ok(())
}
