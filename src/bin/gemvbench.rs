//! Practical decode ceiling: only the Q8 mat-vecs of one Qwen3 decode step, with no norms,
//! attention, activation quantization or sampling. Prints JSON to stdout.
//!
//! Usage: cargo run --release --bin gemvbench > results/raw/gemvbench.json
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, sys};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use turing_infer::{gemv, gpu};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Vecs {
    xq: CudaSlice<i8>,
    xs: CudaSlice<f32>,
    y: CudaSlice<f32>,
}

fn run_graph(s: &Arc<CudaStream>, reps: usize, mut body: impl FnMut() -> Res<()>) -> Res<f64> {
    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
    body()?;
    let g = s
        .end_capture(sys::CUgraphInstantiate_flags(0))?
        .ok_or("empty graph")?;
    g.upload()?;
    for _ in 0..reps / 4 + 1 {
        g.launch()?;
    }
    s.synchronize()?;
    let mut t = vec![];
    for _ in 0..reps {
        let t0 = Instant::now();
        g.launch()?;
        s.synchronize()?;
        t.push(t0.elapsed().as_secs_f64());
    }
    t.sort_by(f64::total_cmp);
    Ok(t[t.len() / 2])
}

fn bytes(rows: usize, cols: usize) -> f64 {
    (rows * cols) as f64 * (1.0 + 2.0 / 32.0)
}

fn skeleton(
    s: &Arc<CudaStream>,
    f: &CudaFunction,
    v: &mut Vecs,
    d: usize,
    ff: usize,
    merged: bool,
) -> Res<Value> {
    // q, k, v, o, gate, up, down for 28 layers (head dim 128, 16 heads, 8 KV heads), then lm_head.
    // Merged: q,k,v share one kernel, and so do gate,up, because each group reads the same input.
    let layer = if merged {
        vec![(4096, d), (d, 2048), (2 * ff, d), (d, ff)]
    } else {
        vec![
            (2048, d),
            (1024, d),
            (1024, d),
            (d, 2048),
            (ff, d),
            (ff, d),
            (d, ff),
        ]
    };

    // Best launch shape per matrix shape, over enough copies to defeat the 1.5 MiB L2 cache.
    let mut best = BTreeMap::new();
    let mut sweep = vec![];
    for &(rows, cols) in &layer {
        if best.contains_key(&(rows, cols)) {
            continue;
        }
        let copies = (0..16)
            .map(|i| Ok(gemv::HostQ8::random(rows, cols, i + 1).upload(s)?))
            .collect::<Res<Vec<_>>>()?;
        let mut top = (0.0, 0);
        for rpw in [1u32, 2, 4, 8, 16] {
            let t = run_graph(s, 200, || {
                for _ in 0..4 {
                    for m in &copies {
                        gemv::launch(s, f, m, &v.xq, &v.xs, &mut v.y, rpw)?;
                    }
                }
                Ok(())
            })?;
            let gbs = bytes(rows, cols) * 64.0 / t / 1e9;
            sweep.push(json!({"rows": rows, "cols": cols, "rows_per_warp": rpw,
                              "us_per_kernel": t * 1e6 / 64.0, "gb_per_s": gbs}));
            if gbs > top.0 {
                top = (gbs, rpw);
            }
        }
        best.insert((rows, cols), top.1);
    }

    let mut mats = vec![];
    for l in 0..28u64 {
        for (i, &(rows, cols)) in layer.iter().enumerate() {
            let m = gemv::HostQ8::random(rows, cols, l * 7 + i as u64 + 1).upload(s)?;
            mats.push((m, best[&(rows, cols)]));
        }
    }
    mats.push((gemv::HostQ8::random(151_936, d, 999).upload(s)?, 16));
    let total: f64 = mats.iter().map(|(m, _)| bytes(m.rows, m.cols)).sum();
    let t = run_graph(s, 300, || {
        for (m, rpw) in &mats {
            gemv::launch(s, f, m, &v.xq, &v.xs, &mut v.y, *rpw)?;
        }
        Ok(())
    })?;
    Ok(
        json!({"embedding": d, "merged": merged, "kernels": mats.len(), "weight_bytes": total,
              "ms_per_step": t * 1e3, "steps_per_s": 1.0 / t,
              "gb_per_s": total / t / 1e9, "sweep": sweep}),
    )
}

fn main() -> Res<()> {
    let ctx = gpu::open()?;
    let s = ctx.new_stream()?;
    let module = gpu::module(&ctx, "gemv")?;
    let f = module.load_function("gemv_q8")?;
    let mut v = Vecs {
        xq: s.clone_htod(&gemv::HostQ8::random(1, 6144, 7).weights)?,
        xs: s.clone_htod(&vec![0.01f32; 192])?,
        y: s.alloc_zeros::<f32>(151_936)?,
    };
    let report = json!({
        "qwen3_0_6b_separate": skeleton(&s, &f, &mut v, 1024, 3072, false)?,
        "qwen3_0_6b_merged": skeleton(&s, &f, &mut v, 1024, 3072, true)?,
        "qwen3_1_7b_separate": skeleton(&s, &f, &mut v, 2048, 6144, false)?,
        "qwen3_1_7b_merged": skeleton(&s, &f, &mut v, 2048, 6144, true)?,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
