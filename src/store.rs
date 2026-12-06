//! Weight files. `.tte` is our own container: "TTE1", u64 header length, a JSON header naming each
//! tensor (dtype, shape, offset), then 64-byte aligned data, memory-mapped at run time so only the
//! pages a run touches are ever read. `convert` builds it from the release's model.safetensors
//! (bf16, kept exactly) and codec.pth (f32, weight norm folded).

use memmap2::Mmap;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub type Res<T> = Result<T, String>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F32,
    BF16,
    I8,
}
impl DType {
    fn size(self) -> usize {
        match self { DType::F32 => 4, DType::BF16 => 2, DType::I8 => 1 }
    }
    fn name(self) -> &'static str {
        match self { DType::F32 => "F32", DType::BF16 => "BF16", DType::I8 => "I8" }
    }
    fn parse(s: &str) -> Res<DType> {
        Ok(match s { "F32" => DType::F32, "BF16" => DType::BF16, "I8" => DType::I8, _ => return Err(format!("unsupported dtype {s}")) })
    }
}

#[derive(Clone, Debug)]
pub struct Meta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

pub struct Store {
    map: Mmap,
    data: usize,
    pub tensors: BTreeMap<String, Meta>,
    #[allow(dead_code)]
    pub meta: Value,
    file: File,
    /// Tensors copied into anonymous (huge-page) memory by `make_resident`: memory, base, offsets.
    resident: Option<(memmap2::MmapMut, usize, BTreeMap<String, usize>)>,
}

const MAGIC: &[u8; 4] = b"TTE1";

impl Store {
    pub fn open(path: &Path) -> Res<Store> {
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())?;
        if map.len() < 12 || &map[..4] != MAGIC {
            return Err(format!("{} is not a tts-engine model file", path.display()));
        }
        let hlen = u64::from_le_bytes(map[4..12].try_into().unwrap()) as usize;
        let hend = 12usize.checked_add(hlen).filter(|&e| e <= map.len()).ok_or("truncated model header")?;
        let header: Value = serde_json::from_slice(&map[12..hend]).map_err(|e| e.to_string())?;
        let data = hend.div_ceil(64) * 64;
        let avail = map.len().saturating_sub(data);
        // every tensor must lie inside the file, 64-byte aligned, with nbytes == shape x dtype size,
        // so the typed slices handed to the kernels are always in bounds and aligned
        let bad = |k: &str| format!("{}: bad entry for tensor {k}", path.display());
        let mut tensors = BTreeMap::new();
        for (k, v) in header["tensors"].as_object().ok_or("bad header")? {
            let dtype = DType::parse(v["dtype"].as_str().unwrap_or(""))?;
            let shape: Vec<usize> = v["shape"].as_array().ok_or_else(|| bad(k))?.iter()
                .map(|d| d.as_u64().map(|x| x as usize)).collect::<Option<_>>().ok_or_else(|| bad(k))?;
            let offset = v["offset"].as_u64().ok_or_else(|| bad(k))? as usize;
            let nbytes = v["nbytes"].as_u64().ok_or_else(|| bad(k))? as usize;
            let want = shape.iter().try_fold(dtype.size(), |a, &d| a.checked_mul(d));
            if want != Some(nbytes) || offset % 64 != 0 || offset.checked_add(nbytes).is_none_or(|e| e > avail) {
                return Err(bad(k));
            }
            tensors.insert(k.clone(), Meta { dtype, shape, offset, nbytes });
        }
        Ok(Store { map, data, tensors, meta: header["meta"].clone(), file: f, resident: None })
    }

    /// Faults in (and starts readahead for) the pages of every tensor `want` selects, in parallel,
    /// so the first generated frames run at full speed. Unselected tensors (the 155k-row text
    /// embedding, the encoder, the other precision) are never read.
    pub fn prefault(&self, pool: &crate::pool::Pool, want: impl Fn(&str) -> bool) {
        let mut ranges: Vec<(usize, usize)> = self.tensors.iter()
            .filter(|(n, _)| want(n) && !self.resident.as_ref().is_some_and(|r| r.2.contains_key(*n)))
            .map(|(_, m)| (self.data + m.offset, m.nbytes))
            .collect();
        ranges.sort();
        #[cfg(unix)]
        for &(a, n) in &ranges {
            let _ = self.map.advise_range(memmap2::Advice::WillNeed, a, n);
        }
        let total: usize = ranges.iter().map(|r| r.1).sum();
        let base = self.map.as_ptr() as usize;
        const PAGE: usize = 4096;
        pool.run(|t, n| {
            // each thread takes an equal byte share of the concatenated ranges
            let (lo, hi) = (total * t / n, total * (t + 1) / n);
            let mut pos = 0usize;
            let mut acc = 0u8;
            for &(a, len) in &ranges {
                let (s, e) = (pos.max(lo), (pos + len).min(hi));
                if s < e {
                    let mut off = s - pos;
                    while off < e - pos {
                        acc ^= unsafe { std::ptr::read_volatile((base + a + off) as *const u8) };
                        off += PAGE;
                    }
                }
                pos += len;
            }
            std::hint::black_box(acc);
        });
    }

    /// Copies the tensors `want` selects into 2 MiB-aligned anonymous memory advised for
    /// transparent huge pages (Linux), so streaming them per frame needs ~500x fewer TLB entries
    /// and the hardware prefetcher is not stopped at every 4 KiB page. Returns the bytes copied.
    pub fn make_resident(&mut self, pool: &crate::pool::Pool, want: impl Fn(&str) -> bool) -> Res<usize> {
        const HUGE: usize = 2 << 20;
        let mut idx = BTreeMap::new();
        let mut jobs = Vec::new(); // (file offset, resident offset, len)
        let mut total = 0usize;
        for (n, m) in self.tensors.iter().filter(|(n, _)| want(n)) {
            idx.insert(n.clone(), total);
            jobs.push((self.data + m.offset, total, m.nbytes));
            total = (total + m.nbytes).div_ceil(64) * 64;
        }
        let mut mem = memmap2::MmapMut::map_anon(total + HUGE).map_err(|e| e.to_string())?;
        let base = (HUGE - mem.as_ptr() as usize % HUGE) % HUGE;
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(mem.as_mut_ptr().add(base) as *mut libc::c_void, total, libc::MADV_HUGEPAGE);
        }
        // read with pread (not through the mapping) so the file pages never count in our RSS
        let dst = crate::pool::SyncPtr(unsafe { mem.as_mut_ptr().add(base) });
        let (jobs_ref, file) = (&jobs, &self.file);
        let err = std::sync::Mutex::new(None);
        pool.run(|t, n| {
            use std::os::unix::fs::FileExt;
            // each thread reads an equal byte share of the concatenated tensors
            let (lo, hi) = (total * t / n, total * (t + 1) / n);
            for &(s, d, len) in jobs_ref {
                let (a, b) = (d.max(lo), (d + len).min(hi));
                if a < b {
                    let buf = unsafe { dst.slice(a..b) };
                    if let Err(e) = file.read_exact_at(buf, (s + a - d) as u64) {
                        *err.lock().unwrap() = Some(e.to_string());
                    }
                }
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
        self.resident = Some((mem, base, idx));
        Ok(total)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta_of(&self, name: &str) -> Res<&Meta> {
        self.tensors.get(name).ok_or_else(|| format!("model file lacks tensor {name}"))
    }

    fn bytes(&self, name: &str, dt: DType) -> Res<&[u8]> {
        let m = self.meta_of(name)?;
        if m.dtype != dt {
            return Err(format!("{name}: expected {:?}, file has {:?}", dt, m.dtype));
        }
        if let Some((mem, base, idx)) = &self.resident {
            if let Some(&o) = idx.get(name) {
                return Ok(&mem[base + o..base + o + m.nbytes]);
            }
        }
        let s = self.data + m.offset;
        Ok(&self.map[s..s + m.nbytes])
    }

    pub fn bf16(&self, name: &str) -> Res<&[u16]> {
        let b = self.bytes(name, DType::BF16)?;
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) })
    }
    pub fn f32(&self, name: &str) -> Res<&[f32]> {
        let b = self.bytes(name, DType::F32)?;
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) })
    }
    pub fn i8(&self, name: &str) -> Res<&[i8]> {
        let b = self.bytes(name, DType::I8)?;
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) })
    }
    /// Any float tensor as an owned f32 vector (small tensors: norms, biases).
    pub fn vec_f32(&self, name: &str) -> Res<Vec<f32>> {
        let m = self.meta_of(name)?;
        Ok(match m.dtype {
            DType::F32 => self.f32(name)?.to_vec(),
            DType::BF16 => self.bf16(name)?.iter().map(|&v| crate::kernels::bf16_to_f32(v)).collect(),
            DType::I8 => return Err(format!("{name} is int8")),
        })
    }
    pub fn shape(&self, name: &str) -> Res<Vec<usize>> {
        Ok(self.meta_of(name)?.shape.clone())
    }
}

// ------------------------------------------------------------------ writer

pub struct Writer<'a> {
    entries: Vec<(String, DType, Vec<usize>, std::borrow::Cow<'a, [u8]>)>,
}

impl<'a> Writer<'a> {
    pub fn new() -> Writer<'a> {
        Writer { entries: Vec::new() }
    }
    pub fn add(&mut self, name: &str, dtype: DType, shape: Vec<usize>, bytes: impl Into<std::borrow::Cow<'a, [u8]>>) {
        let bytes = bytes.into();
        assert_eq!(shape.iter().product::<usize>() * dtype.size(), bytes.len(), "{name}");
        self.entries.push((name.to_string(), dtype, shape, bytes));
    }
    pub fn add_f32(&mut self, name: &str, shape: Vec<usize>, v: &[f32]) {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.add(name, DType::F32, shape, b);
    }
    pub fn write(self, path: &Path, meta: Value) -> Res<u64> {
        let mut tensors = Map::new();
        let mut off = 0usize;
        for (n, dt, sh, b) in &self.entries {
            tensors.insert(n.clone(), json!({"dtype": dt.name(), "shape": sh, "offset": off, "nbytes": b.len()}));
            off = (off + b.len()).div_ceil(64) * 64;
        }
        let header = serde_json::to_vec(&json!({"tensors": tensors, "meta": meta})).unwrap();
        let tmp = path.with_extension("tmp");
        let mut f = std::io::BufWriter::new(File::create(&tmp).map_err(|e| e.to_string())?);
        let mut pos = 0usize;
        let put = |f: &mut std::io::BufWriter<File>, b: &[u8], pos: &mut usize| -> Res<()> {
            f.write_all(b).map_err(|e| e.to_string())?;
            *pos += b.len();
            Ok(())
        };
        put(&mut f, MAGIC, &mut pos)?;
        put(&mut f, &(header.len() as u64).to_le_bytes(), &mut pos)?;
        put(&mut f, &header, &mut pos)?;
        let pad = |pos: usize| vec![0u8; pos.div_ceil(64) * 64 - pos];
        let p = pad(pos);
        put(&mut f, &p, &mut pos)?;
        for (_, _, _, b) in &self.entries {
            put(&mut f, b, &mut pos)?;
            let p = pad(pos);
            put(&mut f, &p, &mut pos)?;
        }
        f.flush().map_err(|e| e.to_string())?;
        drop(f);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(pos as u64)
    }
}

// ------------------------------------------------------------------ safetensors

pub struct SafeTensors {
    map: Mmap,
    data: usize,
    pub tensors: BTreeMap<String, (String, Vec<usize>, usize, usize)>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Res<SafeTensors> {
        let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&f) }.map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
        let h: Value = serde_json::from_slice(&map[8..8 + n]).map_err(|e| e.to_string())?;
        let mut tensors = BTreeMap::new();
        for (k, v) in h.as_object().unwrap() {
            if k == "__metadata__" {
                continue;
            }
            let o = v["data_offsets"].as_array().unwrap();
            tensors.insert(k.clone(), (
                v["dtype"].as_str().unwrap().to_string(),
                v["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect(),
                o[0].as_u64().unwrap() as usize,
                o[1].as_u64().unwrap() as usize,
            ));
        }
        Ok(SafeTensors { map, data: 8 + n, tensors })
    }
    pub fn raw(&self, name: &str) -> &[u8] {
        let (_, _, a, b) = &self.tensors[name];
        &self.map[self.data + a..self.data + b]
    }
}

// ------------------------------------------------------------------ torch .pth (zip + pickle)

#[derive(Clone, Debug)]
#[allow(dead_code)]
enum Py {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<Py>),
    List(Vec<Py>),
    Dict(Vec<(Py, Py)>),
    Global(String, String),
    Call(Box<Py>, Box<Py>),
    Storage(String, String),
    Mark,
}

fn unpickle(b: &[u8]) -> Res<Py> {
    let mut st: Vec<Py> = Vec::new();
    let mut memo: BTreeMap<u32, Py> = BTreeMap::new();
    let mut i = 0usize;
    let rd = |i: &mut usize, n: usize| -> Res<&[u8]> {
        let s = b.get(*i..*i + n).ok_or("pickle truncated")?;
        *i += n;
        Ok(s)
    };
    fn pop_mark(st: &mut Vec<Py>) -> Res<Vec<Py>> {
        let pos = st.iter().rposition(|v| matches!(v, Py::Mark)).ok_or("no mark")?;
        let items = st.split_off(pos + 1);
        st.pop();
        Ok(items)
    }
    loop {
        let op = rd(&mut i, 1)?[0];
        match op {
            0x80 => { rd(&mut i, 1)?; }                                   // PROTO
            0x95 => { rd(&mut i, 8)?; }                                   // FRAME
            b'}' => st.push(Py::Dict(vec![])),
            b']' => st.push(Py::List(vec![])),
            b')' => st.push(Py::Tuple(vec![])),
            b'(' => st.push(Py::Mark),
            b'N' => st.push(Py::None),
            0x88 => st.push(Py::Bool(true)),
            0x89 => st.push(Py::Bool(false)),
            b'J' => { let v = i32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()); st.push(Py::Int(v as i64)); }
            b'K' => { let v = rd(&mut i, 1)?[0]; st.push(Py::Int(v as i64)); }
            b'M' => { let v = u16::from_le_bytes(rd(&mut i, 2)?.try_into().unwrap()); st.push(Py::Int(v as i64)); }
            0x8a => {                                                     // LONG1
                let n = rd(&mut i, 1)?[0] as usize;
                let bytes = rd(&mut i, n)?;
                let mut v: i64 = 0;
                for (k, &x) in bytes.iter().enumerate() { v |= (x as i64) << (8 * k); }
                if n > 0 && n < 8 && bytes[n - 1] & 0x80 != 0 { v -= 1i64 << (8 * n); }
                st.push(Py::Int(v));
            }
            b'G' => { let v = f64::from_be_bytes(rd(&mut i, 8)?.try_into().unwrap()); st.push(Py::Float(v)); }
            b'X' => { let n = u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()) as usize; st.push(Py::Str(String::from_utf8_lossy(rd(&mut i, n)?).into())); }
            0x8c => { let n = rd(&mut i, 1)?[0] as usize; st.push(Py::Str(String::from_utf8_lossy(rd(&mut i, n)?).into())); }
            b'c' => {                                                     // GLOBAL
                let line = |i: &mut usize| -> Res<String> {
                    let s = *i;
                    while b.get(*i).ok_or("eof")? != &b'\n' { *i += 1; }
                    let r = String::from_utf8_lossy(&b[s..*i]).into();
                    *i += 1;
                    Ok(r)
                };
                let m = line(&mut i)?;
                let n = line(&mut i)?;
                st.push(Py::Global(m, n));
            }
            0x93 => {                                                     // STACK_GLOBAL
                let n = st.pop().ok_or("stack")?;
                let m = st.pop().ok_or("stack")?;
                if let (Py::Str(m), Py::Str(n)) = (m, n) { st.push(Py::Global(m, n)) } else { return Err("bad STACK_GLOBAL".into()) }
            }
            b'q' => { let k = rd(&mut i, 1)?[0] as u32; memo.insert(k, st.last().cloned().ok_or("stack")?); }
            b'r' => { let k = u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()); memo.insert(k, st.last().cloned().ok_or("stack")?); }
            0x94 => { let k = memo.len() as u32; memo.insert(k, st.last().cloned().ok_or("stack")?); }
            b'h' => { let k = rd(&mut i, 1)?[0] as u32; st.push(memo.get(&k).cloned().ok_or("memo")?); }
            b'j' => { let k = u32::from_le_bytes(rd(&mut i, 4)?.try_into().unwrap()); st.push(memo.get(&k).cloned().ok_or("memo")?); }
            b't' => { let items = pop_mark(&mut st)?; st.push(Py::Tuple(items)); }
            0x85 => { let a = st.pop().ok_or("stack")?; st.push(Py::Tuple(vec![a])); }
            0x86 => { let b2 = st.pop().ok_or("stack")?; let a = st.pop().ok_or("stack")?; st.push(Py::Tuple(vec![a, b2])); }
            0x87 => { let c = st.pop().ok_or("stack")?; let b2 = st.pop().ok_or("stack")?; let a = st.pop().ok_or("stack")?; st.push(Py::Tuple(vec![a, b2, c])); }
            b'Q' => {                                                     // BINPERSID
                let pid = st.pop().ok_or("stack")?;
                if let Py::Tuple(t) = pid {
                    let dtype = match &t[1] { Py::Global(_, n) => n.clone(), _ => String::new() };
                    let key = match &t[2] { Py::Str(s) => s.clone(), _ => return Err("bad storage key".into()) };
                    st.push(Py::Storage(key, dtype));
                } else {
                    return Err("bad persistent id".into());
                }
            }
            b'R' => {
                let args = st.pop().ok_or("stack")?;
                let f = st.pop().ok_or("stack")?;
                if matches!(&f, Py::Global(m, n) if m == "collections" && n == "OrderedDict") {
                    st.push(Py::Dict(vec![]));
                } else if let (Py::Global(_, n), Py::Tuple(a)) = (&f, &args) {
                    if n == "_rebuild_parameter" && !a.is_empty() { st.push(a[0].clone()); } else { st.push(Py::Call(Box::new(f), Box::new(args))); }
                } else {
                    st.push(Py::Call(Box::new(f), Box::new(args)));
                }
            }
            b'b' => { st.pop(); }                                         // BUILD: state ignored
            b's' => {
                let v = st.pop().ok_or("stack")?; let k = st.pop().ok_or("stack")?;
                match st.last_mut() { Some(Py::Dict(d)) => d.push((k, v)), Some(Py::Call(..)) => {}, _ => return Err("SETITEM on non-dict".into()) }
            }
            b'u' => {
                let items = pop_mark(&mut st)?;
                let target = st.last_mut().ok_or("stack")?;
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    match target { Py::Dict(d) => d.push((k, v)), Py::Call(..) => {}, _ => return Err("SETITEMS on non-dict".into()) }
                }
            }
            b'a' => { let v = st.pop().ok_or("stack")?; if let Some(Py::List(l)) = st.last_mut() { l.push(v) } }
            b'e' => { let items = pop_mark(&mut st)?; if let Some(Py::List(l)) = st.last_mut() { l.extend(items) } }
            b'.' => return st.pop().ok_or_else(|| "empty pickle".to_string()),
            _ => return Err(format!("unsupported pickle opcode 0x{op:02x} at {}", i - 1)),
        }
    }
}

pub struct PthTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Reads every float32 tensor of a torch.save()d state dict.
pub fn read_pth(path: &Path) -> Res<BTreeMap<String, PthTensor>> {
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
    let pkl_name = (0..z.len())
        .map(|k| z.by_index(k).unwrap().name().to_string())
        .find(|n| n.ends_with("/data.pkl") || n == "data.pkl")
        .ok_or("no data.pkl in checkpoint")?;
    let prefix = pkl_name.trim_end_matches("data.pkl").to_string();
    let mut pkl = Vec::new();
    z.by_name(&pkl_name).map_err(|e| e.to_string())?.read_to_end(&mut pkl).map_err(|e| e.to_string())?;
    let mut root = unpickle(&pkl)?;
    // unwrap {"state_dict": ...} and OrderedDict() calls
    loop {
        root = match root {
            Py::Call(_, _) => return Err("unexpected top-level object".into()),
            Py::Dict(ref d) => {
                if let Some((_, v)) = d.iter().find(|(k, _)| matches!(k, Py::Str(s) if s == "state_dict")) { v.clone() } else { break }
            }
            _ => return Err("checkpoint is not a dict".into()),
        };
    }
    let Py::Dict(items) = root else { unreachable!() };
    let mut out = BTreeMap::new();
    for (k, v) in items {
        let Py::Str(name) = k else { continue };
        let Py::Call(f, args) = v else { continue };
        if !matches!(&*f, Py::Global(_, n) if n == "_rebuild_tensor_v2") { continue }
        let Py::Tuple(a) = *args else { continue };
        let (Py::Storage(key, dtype), Py::Int(off), Py::Tuple(size), Py::Tuple(stride)) = (&a[0], &a[1], &a[2], &a[3]) else { continue };
        if dtype != "FloatStorage" {
            return Err(format!("{name}: unsupported storage {dtype}"));
        }
        let shape: Vec<usize> = size.iter().map(|v| if let Py::Int(x) = v { *x as usize } else { 0 }).collect();
        let strides: Vec<usize> = stride.iter().map(|v| if let Py::Int(x) = v { *x as usize } else { 0 }).collect();
        let mut raw = Vec::new();
        z.by_name(&format!("{prefix}data/{key}")).map_err(|e| e.to_string())?.read_to_end(&mut raw).map_err(|e| e.to_string())?;
        let all: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let n: usize = shape.iter().product();
        // materialise in row-major order
        let mut data = Vec::with_capacity(n);
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..n {
            let p = *off as usize + idx.iter().zip(&strides).map(|(i, s)| i * s).sum::<usize>();
            data.push(all[p]);
            for d in (0..shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] { break; }
                idx[d] = 0;
            }
        }
        out.insert(name, PthTensor { shape, data });
    }
    Ok(out)
}

// ------------------------------------------------------------------ convert

pub const SEM_BEGIN: usize = 151678;
pub const SEM_END: usize = 155773;
pub const EOS: usize = 151645;

/// Builds model.tte from a Hugging Face snapshot directory of Edge0/Audio8-TTS-Realistic-Air.
pub fn convert(src: &Path, out: &Path, q8: bool, with_encoder: bool) -> Res<u64> {
    let st = SafeTensors::open(&src.join("model.safetensors"))?;
    let mut w = Writer::new();
    let dim = 896;
    for (name, (dt, shape, _, _)) in &st.tensors {
        if dt != "BF16" {
            return Err(format!("{name}: expected BF16, got {dt}"));
        }
        w.add(name, DType::BF16, shape.clone(), st.raw(name));
        let big = name.ends_with("wqkv.weight") || name.ends_with("wo.weight") || name.contains("feed_forward.w") || name == "fast_output.weight";
        if q8 && big {
            let v: Vec<f32> = st.raw(name).chunks_exact(2).map(|c| crate::kernels::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let cols = shape[1];
            let (q, s) = crate::kernels::quantize_q8(&v, cols);
            w.add(&format!("{name}.q8"), DType::I8, shape.clone(), q.into_iter().map(|x| x as u8).collect::<Vec<u8>>());
            w.add_f32(&format!("{name}.q8s"), vec![shape[0], cols / crate::kernels::Q8_GROUP], &s);
        }
    }
    // semantic head: the 4096 semantic rows of the tied embedding, then the EOS row
    let emb = st.raw("embeddings.weight");
    let mut head = Vec::with_capacity((SEM_END - SEM_BEGIN + 2) * dim * 2);
    head.extend_from_slice(&emb[SEM_BEGIN * dim * 2..(SEM_END + 1) * dim * 2]);
    head.extend_from_slice(&emb[EOS * dim * 2..(EOS + 1) * dim * 2]);
    w.add("semantic_head", DType::BF16, vec![SEM_END - SEM_BEGIN + 2, dim], head);
    let codec = read_pth(&src.join("codec.pth"))?;
    let mut done = std::collections::BTreeSet::new();
    for (name, t) in &codec {
        if name.ends_with("freqs_cis") || name.ends_with("causal_mask") || done.contains(name) {
            continue;
        }
        if !with_encoder && (name.starts_with("encoder.") || name.starts_with("quantizer.downsample") || name.starts_with("quantizer.pre_module") || name.contains("in_proj")) {
            continue;
        }
        let (base, g, v) = if let Some(b) = name.strip_suffix(".parametrizations.weight.original0") {
            (b.to_string(), name.clone(), format!("{b}.parametrizations.weight.original1"))
        } else if let Some(b) = name.strip_suffix(".weight_g") {
            (b.to_string(), name.clone(), format!("{b}.weight_v"))
        } else if name.ends_with(".parametrizations.weight.original1") || name.ends_with(".weight_v") {
            continue;
        } else {
            w.add_f32(&format!("codec.{name}"), t.shape.clone(), &t.data);
            continue;
        };
        if !with_encoder && base.starts_with("quantizer.") && (base.contains("in_proj")) {
            continue;
        }
        let gt = &codec[&g];
        let vt = codec.get(&v).ok_or(format!("missing {v}"))?;
        let d0 = vt.shape[0];
        let per = vt.data.len() / d0;
        let mut folded = vec![0f32; vt.data.len()];
        for i in 0..d0 {
            let row = &vt.data[i * per..(i + 1) * per];
            let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
            let s = gt.data[i] / norm;
            for j in 0..per {
                folded[i * per + j] = row[j] * s;
            }
        }
        done.insert(v.clone());
        w.add_f32(&format!("codec.{base}.weight"), vt.shape.clone(), &folded);
    }
    let cfg: Value = serde_json::from_slice(&std::fs::read(src.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let meta = json!({
        "model": "Edge0/Audio8-TTS-Realistic-Air",
        "format": 1,
        "q8": q8,
        "encoder": with_encoder,
        "config": cfg,
    });
    w.write(out, meta)
}
