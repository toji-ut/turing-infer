//! Thin layer over cudarc: context creation, the cubins built by `build.rs`, and checked launches.
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DriverError, result,
    sys,
};
use cudarc::nvrtc::Ptx;
use std::any::TypeId;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub type Result<T> = std::result::Result<T, DriverError>;

// IMAGES: (name, cubin). SIGNATURES: (kernel, parameter types), see build.rs.
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// Threads per block of every engine kernel.
pub const THREADS: u32 = 256;

/// Opens device 0. cudarc's per-buffer event tracking is disabled: everything here runs on one
/// stream, and the extra events would distort launch-overhead measurements.
pub fn open() -> Result<Arc<CudaContext>> {
    let ctx = CudaContext::new(0)?;
    // SAFETY: callers use a single stream, so no cross-stream synchronization is required.
    unsafe { ctx.disable_event_tracking() };
    Ok(ctx)
}

/// Loads `kernels/NAME.cu`, or one of its variants as `NAME_VALUE`.
pub fn module(ctx: &Arc<CudaContext>, name: &str) -> Result<Arc<CudaModule>> {
    let image = IMAGES.iter().find(|(n, _)| *n == name);
    let (_, image) = image.unwrap_or_else(|| panic!("no kernel file {name}"));
    ctx.load_module(Ptx::from_binary(image.to_vec()))
}

/// A kernel together with the parameter types from its source.
pub struct Kernel {
    f: CudaFunction,
    name: &'static str,
    signature: &'static str,
}

pub fn kernel(module: &Arc<CudaModule>, name: &str) -> Result<Kernel> {
    let known = SIGNATURES.iter().find(|(n, _)| *n == name);
    let &(name, signature) = known.unwrap_or_else(|| panic!("no kernel {name}"));
    Ok(Kernel {
        f: module.load_function(name)?,
        name,
        signature,
    })
}

/// A kernel argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    /// Address and element type, as in build.rs.
    P(sys::CUdeviceptr, char),
    U(u32),
    F(f32),
}

impl Arg {
    /// Moves a pointer forward.
    pub fn offset(self, bytes: usize) -> Self {
        match self {
            Arg::P(p, t) => Arg::P(p + bytes as u64, t),
            _ => panic!("offset of a scalar argument"),
        }
    }

    fn fits(self, parameter: char) -> bool {
        match (parameter, self) {
            ('U', Arg::U(_)) | ('F', Arg::F(_)) | ('?', Arg::P(..)) => true,
            // Integer vectors and words also view packed bytes and fp16 values.
            ('x', Arg::P(_, t)) => t != 'f',
            (want, Arg::P(_, t)) => want == t,
            _ => false,
        }
    }
}

pub fn p<T: 'static>(b: &CudaSlice<T>, s: &CudaStream) -> Arg {
    let types = [
        (TypeId::of::<f32>(), 'f'),
        (TypeId::of::<u16>(), 'h'),
        (TypeId::of::<i8>(), 'b'),
        (TypeId::of::<u32>(), 'x'),
        (TypeId::of::<u64>(), 'l'),
    ];
    let known = types.iter().find(|t| t.0 == TypeId::of::<T>());
    Arg::P(
        b.device_ptr(s).0,
        known.expect("element type without a kernel equivalent").1,
    )
}

/// Kernels launched so far, to count the launches of a step.
pub static LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// Launches `blocks` blocks of 256 threads. Panics if the arguments do not fit the kernel's
/// parameters in number or type; swapping two of the same type goes unnoticed.
pub fn launch(s: &CudaStream, k: &Kernel, blocks: u32, args: &[Arg]) -> Result<()> {
    let fits = args.len() == k.signature.len()
        && args.iter().zip(k.signature.chars()).all(|(a, c)| a.fits(c));
    assert!(fits, "{} takes {}, got {args:?}", k.name, k.signature);
    LAUNCHES.fetch_add(1, Relaxed);
    let mut store: Vec<u64> = (args.iter())
        .map(|a| match *a {
            Arg::P(p, _) => p,
            Arg::U(u) => u as u64,
            Arg::F(f) => f.to_bits() as u64,
        })
        .collect();
    let mut ptrs: Vec<*mut c_void> = (store.iter_mut())
        .map(|v| v as *mut u64 as *mut c_void)
        .collect();
    // SAFETY: number and types of the arguments were checked above; 4-byte values sit in the low
    // bytes of their little-endian slot. Buffer sizes are the caller's responsibility.
    unsafe {
        result::launch_kernel(
            k.f.cu_function(),
            (blocks, 1, 1),
            (THREADS, 1, 1),
            0,
            s.cu_stream(),
            &mut ptrs,
        )
    }
}
