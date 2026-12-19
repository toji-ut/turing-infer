//! Memory-mapped GGUF v3 reader: metadata and tensor locations.
use half::f16;
use memmap2::Mmap;
use std::{collections::HashMap, fs::File, path::Path};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
type Res<T> = Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    /// Blocks of 34 bytes: an f16 scale, then 32 int8 values.
    Q8_0,
    /// Blocks of 18 bytes: an f16 scale, then 32 4-bit values.
    Q4_0,
    /// Blocks of 210 bytes for 256 6-bit values; see [`q6_k_block`].
    Q6_K,
    /// A type this engine does not read, by GGUF number.
    Other(u32),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// GGUF order: the first dimension is contiguous, so a matrix is `[cols, rows]`.
    pub dims: Vec<usize>,
    pub dtype: Dtype,
    offset: usize,
}

pub struct Gguf {
    map: Mmap,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take<const N: usize>(&mut self) -> Res<[u8; N]> {
        let s = self
            .b
            .get(self.pos..self.pos + N)
            .ok_or("truncated GGUF header")?;
        self.pos += N;
        Ok(s.try_into()?)
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn string(&mut self) -> Res<String> {
        let n = self.u64()? as usize;
        let end = self.pos.checked_add(n).ok_or("bad string length")?;
        let s = self.b.get(self.pos..end).ok_or("truncated GGUF string")?;
        self.pos = end;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    fn value(&mut self, ty: u32) -> Res<Value> {
        Ok(match ty {
            0 => Value::Int(self.take::<1>()?[0] as i64),
            1 => Value::Int(self.take::<1>()?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.take()?) as i64),
            3 => Value::Int(i16::from_le_bytes(self.take()?) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(self.take()?) as f64),
            7 => Value::Bool(self.take::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (ty, n) = (self.u32()?, self.u64()?);
                Value::Array((0..n).map(|_| self.value(ty)).collect::<Res<_>>()?)
            }
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.take()?)),
            t => return Err(format!("unknown GGUF value type {t}").into()),
        })
    }
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn bytes(&self) -> Res<usize> {
        let n = self.elements();
        Ok(match self.dtype {
            Dtype::F32 => n * 4,
            Dtype::F16 => n * 2,
            Dtype::Q8_0 => n / 32 * 34,
            Dtype::Q4_0 => n / 32 * 18,
            Dtype::Q6_K => n / 256 * 210,
            Dtype::Other(t) => return Err(format!("unsupported GGUF tensor type {t}").into()),
        })
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Res<Self> {
        // SAFETY: model files are treated as immutable while the engine runs.
        let map = unsafe { Mmap::map(&File::open(path)?)? };
        let mut c = Cursor { b: &map, pos: 0 };
        if c.take::<4>()? != *b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = c.u32()?;
        if version != 3 {
            return Err(format!("unsupported GGUF version {version}").into());
        }
        let (n_tensors, n_kv) = (c.u64()?, c.u64()?);
        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            meta.insert(key, c.value(ty)?);
        }
        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            let mut dims = (0..n_dims)
                .map(|_| Ok(c.u64()? as usize))
                .collect::<Res<Vec<_>>>()?;
            // Some writers pad shapes to four dimensions.
            while dims.len() > 1 && dims.last() == Some(&1) {
                dims.pop();
            }
            let dtype = match c.u32()? {
                0 => Dtype::F32,
                1 => Dtype::F16,
                2 => Dtype::Q4_0,
                8 => Dtype::Q8_0,
                14 => Dtype::Q6_K,
                t => Dtype::Other(t),
            };
            let offset = c.u64()? as usize;
            tensors.insert(
                name,
                TensorInfo {
                    dims,
                    dtype,
                    offset,
                },
            );
        }
        let align = match meta.get("general.alignment") {
            Some(Value::Int(a)) if *a > 0 => *a as usize,
            _ => 32,
        };
        let base = c.pos.next_multiple_of(align);
        for t in tensors.values_mut() {
            t.offset += base;
        }
        Ok(Self { map, meta, tensors })
    }

    pub fn int(&self, key: &str) -> Res<usize> {
        match self.meta.get(key) {
            Some(Value::Int(v)) => Ok(*v as usize),
            _ => Err(format!("missing integer metadata {key}").into()),
        }
    }

    pub fn float(&self, key: &str) -> Res<f32> {
        match self.meta.get(key) {
            Some(Value::Float(v)) => Ok(*v as f32),
            _ => Err(format!("missing float metadata {key}").into()),
        }
    }

    pub fn tensor(&self, name: &str) -> Res<(&TensorInfo, &[u8])> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let end = t.offset + t.bytes()?;
        let data = self
            .map
            .get(t.offset..end)
            .ok_or_else(|| format!("{name} is truncated"))?;
        Ok((t, data))
    }

    /// The tensor's values as f32, dequantized if necessary.
    pub fn f32s(&self, name: &str) -> Res<Vec<f32>> {
        let (t, b) = self.tensor(name)?;
        Ok(dequantize(t.dtype, b))
    }

    /// Row `i` of a matrix as f32.
    pub fn f32_row(&self, name: &str, i: usize) -> Res<Vec<f32>> {
        let (t, b) = self.tensor(name)?;
        let row = b.len() / t.dims.get(1).ok_or("not a matrix")?;
        let b = b.chunks_exact(row).nth(i).ok_or("row out of range")?;
        Ok(dequantize(t.dtype, b))
    }
}

fn dequantize(dtype: Dtype, b: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F32 => b
            .as_chunks()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect(),
        Dtype::F16 => b
            .as_chunks()
            .0
            .iter()
            .map(|&x| f16::from_le_bytes(x).to_f32())
            .collect(),
        Dtype::Q8_0 => b
            .as_chunks::<34>()
            .0
            .iter()
            .flat_map(|blk| {
                let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                blk[2..].iter().map(move |&q| q as i8 as f32 * scale)
            })
            .collect(),
        Dtype::Q4_0 => (b.as_chunks::<18>().0.iter())
            .flat_map(|blk| {
                let scale = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let value = move |v: u8| (v as f32 - 8.0) * scale;
                let low = blk[2..].iter().map(move |&q| value(q & 15));
                low.chain(blk[2..].iter().map(move |&q| value(q >> 4)))
            })
            .collect(),
        Dtype::Q6_K => (b.as_chunks::<210>().0.iter())
            .flat_map(|blk| {
                let (q, scales, d) = q6_k_block(blk);
                let d = f16::from_bits(d).to_f32();
                (0..256).map(move |i| d * scales[i / 16] as f32 * q[i] as f32)
            })
            .collect(),
        Dtype::Other(_) => unreachable!("rejected by tensor()"),
    }
}

/// Splits a Q6_K block into its 256 values (-32..=31), 16 scales and the f16 scale of the block.
pub fn q6_k_block(b: &[u8; 210]) -> ([i8; 256], [i8; 16], u16) {
    let mut q = [0i8; 256];
    for (i, v) in q.iter_mut().enumerate() {
        // Each half holds four runs of 32 values that share bytes.
        let (half, run, j) = (i / 128, i % 128 / 32, i % 32);
        let low = b[half * 64 + run % 2 * 32 + j] >> (run / 2 * 4) & 15;
        let high = b[128 + half * 32 + j] >> (run * 2) & 3;
        *v = (low | high << 4) as i8 - 32;
    }
    let scales = std::array::from_fn(|i| b[192 + i] as i8);
    (q, scales, u16::from_le_bytes([b[208], b[209]]))
}
