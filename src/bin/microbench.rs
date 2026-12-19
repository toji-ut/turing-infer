//! Measures the hardware limits that bound LLM decoding on this GPU. Prints JSON to stdout.
//!
//! Usage: cargo run --release --bin microbench > results/raw/microbench.json
use cudarc::driver::{
    CudaFunction, CudaModule, CudaStream, LaunchConfig, PushKernelArg, result, sys,
};
use serde_json::{Value, json};
use std::ffi::c_void;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;
use turing_infer::gpu;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn cfg(blocks: u32, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

// SAFETY of the launches below: the arguments match the parameters in kernels/microbench.cu, and the
// buffers cover what the grid reads and writes.

/// Launches without cudarc's bookkeeping, so only the driver's own cost is timed.
fn launch_raw(s: &CudaStream, f: &CudaFunction, c: LaunchConfig) -> gpu::Result<()> {
    // SAFETY: only used with kernels that take no arguments.
    unsafe {
        result::launch_kernel(
            f.cu_function(),
            c.grid_dim,
            c.block_dim,
            0,
            s.cu_stream(),
            &mut [] as &mut [*mut c_void],
        )
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        f64::NAN
    } else {
        v[v.len() / 2]
    }
}

/// Samples clocks and power with nvidia-smi while a test runs.
struct Sampler(Child);

impl Sampler {
    fn start() -> Res<Self> {
        let q = "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu";
        let child = Command::new("nvidia-smi")
            .args([q, "--format=csv,noheader,nounits", "-lms", "50"])
            .stdout(Stdio::piped())
            .spawn()?;
        Ok(Self(child))
    }
    fn stop(mut self) -> Res<Value> {
        self.0.kill()?;
        let out = self.0.wait_with_output()?;
        let rows: Vec<Vec<f64>> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.split(',').map(|x| x.trim().parse().ok()).collect())
            .filter(|r: &Vec<f64>| r.len() == 4)
            .collect();
        let col = |i: usize| median(rows.iter().map(|r| r[i]).collect());
        Ok(
            json!({"samples": rows.len(), "sm_mhz": col(0), "mem_mhz": col(1),
                  "power_w": col(2), "temp_c": col(3)}),
        )
    }
}

fn check_axpy(s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Res<Value> {
    let n = 1_000_003usize;
    let x: Vec<f32> = (0..n).map(|i| (i % 977) as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 131) as f32 - 65.0).collect();
    let (dx, dy) = (s.clone_htod(&x)?, s.clone_htod(&y)?);
    let mut out = s.alloc_zeros::<f32>(n)?;
    let f = m.load_function("axpy")?;
    let (a, nn) = (3.0f32, n as u32);
    unsafe {
        s.launch_builder(&f)
            .arg(&a)
            .arg(&dx)
            .arg(&dy)
            .arg(&mut out)
            .arg(&nn)
            .launch(cfg(nn.div_ceil(256), 256))?;
    }
    let got = s.clone_dtoh(&out)?;
    let bad = (0..n).filter(|&i| got[i] != a * x[i] + y[i]).count();
    if bad != 0 {
        return Err(format!("axpy: {bad} wrong results").into());
    }
    Ok(json!({"elements": n, "mismatches": bad}))
}

fn launch_overhead(s: &Arc<CudaStream>, m: &Arc<CudaModule>, blocks: u32) -> Res<Value> {
    let f = m.load_function("null_kernel")?;
    let c = cfg(blocks, 256);
    for _ in 0..20_000 {
        launch_raw(s, &f, c)?;
    }
    s.synchronize()?;

    let mut round_trip = vec![];
    for _ in 0..2000 {
        let t = Instant::now();
        launch_raw(s, &f, c)?;
        s.synchronize()?;
        round_trip.push(t.elapsed().as_secs_f64() * 1e6);
    }

    // 400 is about the number of launches in one decode step and stays below the queue depth.
    let n = 400;
    let (mut submit, mut total) = (vec![], vec![]);
    for _ in 0..200 {
        let t = Instant::now();
        for _ in 0..n {
            launch_raw(s, &f, c)?;
        }
        submit.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
        s.synchronize()?;
        total.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }

    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)?;
    for _ in 0..n {
        launch_raw(s, &f, c)?;
    }
    let g = s
        .end_capture(sys::CUgraphInstantiate_flags(0))?
        .ok_or("empty graph")?;
    g.upload()?;
    for _ in 0..20 {
        g.launch()?;
    }
    s.synchronize()?;
    let (mut gsubmit, mut gtotal) = (vec![], vec![]);
    for _ in 0..200 {
        let t = Instant::now();
        g.launch()?;
        gsubmit.push(t.elapsed().as_secs_f64() * 1e6);
        s.synchronize()?;
        gtotal.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    Ok(json!({"blocks": blocks, "kernels_per_batch": n,
        "round_trip_us": median(round_trip),
        "stream_submit_us_per_kernel": median(submit),
        "stream_total_us_per_kernel": median(total),
        "graph_submit_us_whole_graph": median(gsubmit),
        "graph_total_us_per_kernel": median(gtotal)}))
}

fn read_bandwidth(s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Res<Value> {
    let words = 128usize << 20; // 512 MiB, far beyond the 1.5 MiB L2
    let host: Vec<u32> = (0..words as u32)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .collect();
    let buf = s.clone_htod(&host)?;
    let f = m.load_function("read_bw")?;
    let mut rows = vec![];
    for (blocks, threads) in [(24, 256), (48, 256), (96, 256), (192, 128), (24, 1024)] {
        let t_total = (blocks * threads) as usize;
        let iters = (words / 4 / t_total) as u32;
        let used = iters as usize * t_total * 4;
        let expect = host[..used]
            .as_chunks::<4>()
            .0
            .iter()
            .fold(0u32, |a, c| a.wrapping_add(c[0] ^ c[1] ^ c[2] ^ c[3]));
        let reps = 400u32;
        let mut sink = s.alloc_zeros::<u32>(1)?;
        let mut run = |k: u32| -> Res<f64> {
            let t = Instant::now();
            for _ in 0..k {
                unsafe {
                    s.launch_builder(&f)
                        .arg(&buf)
                        .arg(&iters)
                        .arg(&mut sink)
                        .launch(cfg(blocks, threads))?;
                }
            }
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        };
        run(100)?;
        let smi = Sampler::start()?;
        let secs = run(reps)?;
        let env = smi.stop()?;
        let got = s.clone_dtoh(&sink)?[0];
        if got != expect.wrapping_mul(reps + 100) {
            return Err(format!("read_bw {blocks}x{threads}: checksum mismatch").into());
        }
        rows.push(json!({"blocks": blocks, "threads": threads,
            "gb_per_s": used as f64 * 4.0 * reps as f64 / secs / 1e9, "gpu": env}));
    }
    Ok(json!(rows))
}

fn barrier(s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Res<Value> {
    let f = m.load_function("barrier_loop")?;
    let mut rows = vec![];
    for (blocks, threads) in [(24, 256), (48, 256), (96, 256), (24, 1024)] {
        let run = |iters: u32, check: u32| -> Res<f64> {
            let mut counter = s.alloc_zeros::<u32>(1)?;
            let mut epoch = s.alloc_zeros::<u32>(1)?;
            let mut slots = s.alloc_zeros::<u32>(blocks as usize)?;
            let mut err = s.alloc_zeros::<u32>(1)?;
            let max_cycles = 200_000_000u64; // ~0.1 s
            s.synchronize()?;
            let t = Instant::now();
            unsafe {
                // Cooperative launch fails rather than deadlocks if the grid cannot be co-resident.
                s.launch_builder(&f)
                    .arg(&mut counter)
                    .arg(&mut epoch)
                    .arg(&mut slots)
                    .arg(&mut err)
                    .arg(&iters)
                    .arg(&check)
                    .arg(&max_cycles)
                    .launch_cooperative(cfg(blocks, threads))?;
            }
            s.synchronize()?;
            let secs = t.elapsed().as_secs_f64();
            let (e, last) = (s.clone_dtoh(&err)?[0], s.clone_dtoh(&epoch)?[0]);
            if e != 0 || last != iters {
                return Err(format!("barrier {blocks}x{threads}: err={e} epoch={last}").into());
            }
            Ok(secs)
        };
        run(50_000, 1)?; // correctness
        let iters = 200_000;
        let secs = median((0..5).map(|_| run(iters, 0)).collect::<Res<Vec<_>>>()?);
        rows.push(json!({"blocks": blocks, "threads": threads,
                         "us_per_barrier": secs * 1e6 / iters as f64, "checked_iters": 50_000}));
    }
    Ok(json!(rows))
}

fn arithmetic(s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Res<Value> {
    let (blocks, threads, iters, reps) = (96u32, 256u32, 20_000u32, 30);
    let ops = blocks as f64 * threads as f64 * iters as f64 * 64.0 * reps as f64;
    let mut sink = s.alloc_zeros::<u32>(1)?;
    let mut out = serde_json::Map::new();
    for name in ["fma_tp", "dp4a_tp"] {
        let f = m.load_function(name)?;
        let mut run = |k: i32| -> Res<f64> {
            let t = Instant::now();
            for _ in 0..k {
                let mut b = s.launch_builder(&f);
                b.arg(&mut sink);
                if name == "fma_tp" {
                    b.arg(&0.999f32).arg(&0.001f32);
                } else {
                    b.arg(&0x0102_0304i32).arg(&0x0301_0201i32);
                }
                unsafe { b.arg(&iters).launch(cfg(blocks, threads))? };
            }
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        };
        run(10)?;
        let smi = Sampler::start()?;
        let secs = run(reps)?;
        out.insert(
            name.into(),
            json!({"giga_instr_per_s": ops / secs / 1e9, "gpu": smi.stop()?}),
        );
    }
    Ok(Value::Object(out))
}

/// Time of a fixed amount of `dp4a` with other instructions mixed in, relative to `dp4a` alone.
fn instruction_mix(s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Res<Value> {
    let (blocks, threads, iters, reps) = (96u32, 256u32, 20_000u32, 20);
    let mut sink = s.alloc_zeros::<u32>(1)?;
    let (mut out, mut alone) = (serde_json::Map::new(), 0.0);
    for name in [
        "dp4a",
        "fma2",
        "fma4",
        "fma8",
        "load1",
        "load2",
        "load4",
        "shuffle1",
        "shuffle2",
        "shuffle4",
        "fma4_load2",
    ] {
        let f = m.load_function(&format!("mix_{name}"))?;
        let mut run = |k: i32| -> Res<f64> {
            let t = Instant::now();
            for _ in 0..k {
                let mut b = s.launch_builder(&f);
                b.arg(&mut sink).arg(&iters).arg(&3i32);
                unsafe { b.launch(cfg(blocks, threads))? };
            }
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        };
        run(10)?;
        let secs = run(reps)?;
        if name == "dp4a" {
            alone = secs;
        }
        out.insert(
            name.into(),
            json!({"seconds": secs, "relative_time": secs / alone}),
        );
    }
    Ok(Value::Object(out))
}

fn main() -> Res<()> {
    let ctx = gpu::open()?;
    let s = ctx.new_stream()?; // the default stream cannot be captured into a graph
    let m = gpu::module(&ctx, "microbench")?;
    use sys::CUdevice_attribute::*;
    let report = json!({
        "device": ctx.name()?,
        "compute_capability": ctx.compute_capability()?,
        "sm_count": ctx.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        "kernel_exec_timeout": ctx.attribute(CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT)?,
        "cooperative_launch": ctx.attribute(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)?,
        "interop_axpy": check_axpy(&s, &m)?,
        "launch": [launch_overhead(&s, &m, 1)?, launch_overhead(&s, &m, 96)?],
        "read_bandwidth": read_bandwidth(&s, &m)?,
        "barrier": barrier(&s, &m)?,
        "arithmetic": arithmetic(&s, &m)?,
        "instruction_mix_per_8_dp4a": instruction_mix(&s, &m)?,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
