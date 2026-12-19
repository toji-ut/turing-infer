//! Checks the GPU mat-vec against the f64 CPU reference on every Qwen3 matrix shape.
use turing_infer::{gemv, gpu};

#[test]
fn gemv_q8_matches_reference() {
    let ctx = gpu::open().unwrap();
    let s = ctx.new_stream().unwrap();
    let module = gpu::module(&ctx, "gemv").unwrap();
    let f = module.load_function("gemv_q8").unwrap();
    let shapes = [
        (1024, 1024),
        (2048, 1024),
        (1024, 2048),
        (3072, 1024),
        (1024, 3072),
        (2048, 2048),
        (6144, 2048),
        (2048, 6144),
        (1003, 512),
    ];
    for (i, (rows, cols)) in shapes.into_iter().enumerate() {
        let host = gemv::HostQ8::random(rows, cols, 1000 + i as u64);
        let xq: Vec<i8> = gemv::HostQ8::random(1, cols, 7).weights;
        let xs: Vec<f32> = (0..cols / 32).map(|b| 0.01 + b as f32 * 1e-4).collect();
        let want = host.multiply(&xq, &xs);
        let dev = host.upload(&s).unwrap();
        let (dxq, dxs) = (s.clone_htod(&xq).unwrap(), s.clone_htod(&xs).unwrap());
        for rpw in [1, 2, 4, 8] {
            let mut y = s.clone_htod(&vec![f32::NAN; rows]).unwrap();
            gemv::launch(&s, &f, &dev, &dxq, &dxs, &mut y, rpw).unwrap();
            let got = s.clone_dtoh(&y).unwrap();
            let scale = (want.iter().map(|v| v * v).sum::<f64>() / rows as f64).sqrt();
            let err = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - *b as f64).abs())
                .fold(0.0, f64::max);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{rows}x{cols}: unwritten rows"
            );
            assert!(
                err / scale < 1e-5,
                "{rows}x{cols} rpw={rpw}: max err {err:e}, rms {scale:e}"
            );
        }
    }
}
