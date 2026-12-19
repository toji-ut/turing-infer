//! Q8 matrix-vector product: device kernel wrapper and the CPU reference it is checked against.
use crate::gpu::{Result, THREADS};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, result,
};
use half::f16;
use std::ffi::c_void;
use std::sync::Arc;

pub const BLOCK: usize = 32;

/// Row-major int8 weights with one f16 scale (stored as bits) per 32 values.
pub struct HostQ8 {
    pub rows: usize,
    pub cols: usize,
    pub weights: Vec<i8>,
    pub scales: Vec<u16>,
}

pub struct DeviceQ8 {
    pub rows: usize,
    pub cols: usize,
    pub weights: CudaSlice<i8>,
    pub scales: CudaSlice<u16>,
}

impl HostQ8 {
    /// Deterministic pseudo-random matrix. Scales are normal f16 values between 2^-8 and 2^-6.
    pub fn random(rows: usize, cols: usize, seed: u64) -> Self {
        assert_eq!(cols % 512, 0);
        let mut s = seed | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let weights = (0..rows * cols)
            .map(|_| ((next() >> 32) % 255) as i8)
            .collect();
        let scales = (0..rows * cols / BLOCK)
            .map(|_| {
                let bits = next() >> 32;
                (((7 + (bits & 1)) << 10) | ((bits >> 1) & 0x3ff)) as u16
            })
            .collect();
        Self {
            rows,
            cols,
            weights,
            scales,
        }
    }

    pub fn upload(&self, s: &Arc<CudaStream>) -> Result<DeviceQ8> {
        Ok(DeviceQ8 {
            rows: self.rows,
            cols: self.cols,
            weights: s.clone_htod(&self.weights)?,
            scales: s.clone_htod(&self.scales)?,
        })
    }

    /// Reference product, accumulated in f64.
    pub fn multiply(&self, xq: &[i8], xs: &[f32]) -> Vec<f64> {
        (0..self.rows)
            .map(|r| {
                (0..self.cols / BLOCK)
                    .map(|b| {
                        let w = &self.weights[r * self.cols + b * BLOCK..][..BLOCK];
                        let x = &xq[b * BLOCK..][..BLOCK];
                        let dot: i32 = w.iter().zip(x).map(|(&a, &b)| a as i32 * b as i32).sum();
                        let scale =
                            f16::from_bits(self.scales[r * (self.cols / BLOCK) + b]).to_f64();
                        dot as f64 * scale * xs[b] as f64
                    })
                    .sum()
            })
            .collect()
    }
}

fn arg<T: DeviceRepr>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// Launches `y = m * x` with 8 warps per block. It uses the raw driver call, so it can be
/// captured into a graph without cudarc's event bookkeeping.
pub fn launch(
    s: &CudaStream,
    f: &CudaFunction,
    m: &DeviceQ8,
    xq: &CudaSlice<i8>,
    xs: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    rows_per_warp: u32,
) -> Result<()> {
    assert!(xq.len() >= m.cols && xs.len() >= m.cols / BLOCK && y.len() >= m.rows);
    let (mut w, _g0) = m.weights.device_ptr(s);
    let (mut ws, _g1) = m.scales.device_ptr(s);
    let (mut xq, _g2) = xq.device_ptr(s);
    let (mut xs, _g3) = xs.device_ptr(s);
    let (mut y, _g4) = y.device_ptr_mut(s);
    let (mut rows, mut cols, mut rpw) = (m.rows as u32, m.cols as u32, rows_per_warp);
    let blocks = rows.div_ceil(8 * rpw);
    let mut args = [
        arg(&mut w),
        arg(&mut ws),
        arg(&mut xq),
        arg(&mut xs),
        arg(&mut y),
        arg(&mut rows),
        arg(&mut cols),
        arg(&mut rpw),
    ];
    // SAFETY: argument order and types match `gemv_q8`; buffer sizes are checked above.
    unsafe {
        result::launch_kernel(
            f.cu_function(),
            (blocks, 1, 1),
            (THREADS, 1, 1),
            0,
            s.cu_stream(),
            &mut args,
        )
    }
}
