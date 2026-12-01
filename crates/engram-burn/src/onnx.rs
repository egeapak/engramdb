//! A minimal reader for the parts of an ONNX file this crate needs: the
//! weights (`initializer`) and the operator list (`node`).
//!
//! ONNX files are Protocol Buffers. Only five message types are read here
//! (`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto` and the wire format
//! itself), so a small hand-written decoder is enough and no protobuf compiler
//! or generated code is needed. Unknown fields are skipped, as the protobuf
//! format allows.
//!
//! Field numbers are from `onnx/onnx.proto3` (ONNX IR version 3 and later):
//!
//! | message | field | number |
//! |---|---|---|
//! | `ModelProto` | `graph` | 7 |
//! | `GraphProto` | `node` | 1 |
//! | `GraphProto` | `initializer` | 5 |
//! | `NodeProto` | `input`, `output`, `name`, `op_type` | 1, 2, 3, 4 |
//! | `TensorProto` | `dims`, `data_type`, `float_data`, `int32_data`, `int64_data`, `name`, `raw_data`, `data_location` | 1, 2, 4, 5, 7, 8, 9, 14 |

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context, Result};

/// The ONNX element types this crate reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    F32,
    U8,
    I8,
    I32,
    I64,
}

impl DataType {
    fn from_onnx(code: u64) -> Option<Self> {
        Some(match code {
            1 => Self::F32,
            2 => Self::U8,
            3 => Self::I8,
            6 => Self::I32,
            7 => Self::I64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }
}

/// One weight tensor, decoded to little-endian bytes.
#[derive(Debug, Clone)]
pub struct Initializer {
    pub dims: Vec<usize>,
    pub dtype: DataType,
    data: Data,
}

/// Where a tensor's element bytes (row-major, little-endian) are.
#[derive(Debug, Clone)]
enum Data {
    /// Decoded while parsing: small tensors and the typed (non-raw) fields.
    Inline(Vec<u8>),
    /// A large `raw_data` field, left in the file and read when asked for,
    /// so loading never holds the whole file and its decoded copy at once.
    File {
        file: Arc<Mutex<File>>,
        offset: u64,
        len: usize,
    },
}

impl Initializer {
    /// The element count (checked not to overflow when the file was read).
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The element bytes, read from the file if they were left there.
    pub fn bytes(&self) -> Result<Cow<'_, [u8]>> {
        match &self.data {
            Data::Inline(b) => Ok(Cow::Borrowed(b)),
            Data::File { file, offset, len } => {
                let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
                f.seek(SeekFrom::Start(*offset))?;
                let mut out = vec![0u8; *len];
                f.read_exact(&mut out).context("read tensor data")?;
                Ok(Cow::Owned(out))
            }
        }
    }

    /// The tensor as `f32` values. Fails for any other element type.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::F32 {
            bail!("expected f32, got {:?}", self.dtype);
        }
        Ok(self
            .bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// The tensor as `u8` values. Fails for any other element type.
    pub fn to_u8(&self) -> Result<Vec<u8>> {
        if self.dtype != DataType::U8 {
            bail!("expected u8, got {:?}", self.dtype);
        }
        Ok(self.bytes()?.into_owned())
    }

    /// An int8 or uint8 tensor as `u8` values shifted to the unsigned
    /// range: int8 `v` becomes `v + 128`. A matrix multiply with integer
    /// zero points only uses differences `w − zw`, which the shift keeps,
    /// so int8 weights and their zero points run on the uint8 kernels.
    pub fn to_u8_shifted(&self) -> Result<Vec<u8>> {
        match self.dtype {
            DataType::U8 => self.to_u8(),
            DataType::I8 => Ok(self.bytes()?.iter().map(|&b| b ^ 0x80).collect()),
            other => bail!("expected u8 or i8, got {other:?}"),
        }
    }

    /// A one-element tensor as `f32`.
    pub fn scalar_f32(&self) -> Result<f32> {
        let v = self.to_f32()?;
        match v.as_slice() {
            [x] => Ok(*x),
            _ => bail!("expected one f32 value, got {}", v.len()),
        }
    }

    /// A one-element tensor as `u8`.
    pub fn scalar_u8(&self) -> Result<u8> {
        match self.to_u8()?.as_slice() {
            [x] => Ok(*x),
            v => bail!("expected one u8 value, got {}", v.len()),
        }
    }
}

/// One operator of the graph.
#[derive(Debug, Clone)]
pub struct Node {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// The `value` tensor of a `Constant` node.
    pub constant: Option<Initializer>,
}

/// The weights and the operator list of one ONNX file.
#[derive(Debug, Default)]
pub struct OnnxGraph {
    pub initializers: HashMap<String, Initializer>,
    pub nodes: Vec<Node>,
}

/// A `raw_data` field longer than this stays in the file until a loader
/// asks for it (the weights of every linear layer and embedding table).
const LAZY_RAW_BYTES: usize = 64 * 1024;

impl OnnxGraph {
    /// Reads the operator list and the small tensors of an ONNX file. Large
    /// tensors are read from the file when a loader asks for them, so a load
    /// holds one tensor at a time, not the whole file.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let open = || File::open(path).with_context(|| format!("open {}", path.display()));
        let lazy = Arc::new(Mutex::new(open()?));
        let file = open()?;
        let len = file.metadata()?.len();
        let mut s = Stream {
            r: BufReader::with_capacity(64 * 1024, file),
            pos: 0,
            len,
            lazy: Some(lazy),
        };
        Self::read(&mut s).with_context(|| format!("parse ONNX file {}", path.display()))
    }

    /// Parses an ONNX model held in memory.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut s = Stream {
            r: std::io::Cursor::new(bytes),
            pos: 0,
            len: bytes.len() as u64,
            lazy: None,
        };
        Self::read(&mut s)
    }

    fn read<R: Read + Seek>(s: &mut Stream<R>) -> Result<Self> {
        let mut out = None;
        while s.pos < s.len {
            match s.key()? {
                (7, 2) => {
                    let end = s.end_of_field()?;
                    out = Some(Self::read_graph(s, end)?);
                }
                (_, wire) => s.skip(wire)?,
            }
        }
        out.context("no graph in model")
    }

    fn read_graph<R: Read + Seek>(s: &mut Stream<R>, end: u64) -> Result<Self> {
        let mut out = OnnxGraph::default();
        while s.pos < end {
            match s.key()? {
                (1, 2) => {
                    let n = s.field_len(end)?;
                    out.nodes.push(parse_node(&s.bytes(n)?)?);
                }
                (5, 2) => {
                    let n = s.field_len(end)?;
                    let (name, init) = if n <= LAZY_RAW_BYTES || s.lazy.is_none() {
                        parse_tensor(&s.bytes(n)?)?
                    } else {
                        read_large_tensor(s, s.pos + n as u64)?
                    };
                    out.initializers.insert(name, init);
                }
                (_, wire) => s.skip(wire)?,
            }
        }
        if s.pos != end {
            bail!("graph field overruns its length");
        }
        Ok(out)
    }

    pub fn get(&self, name: &str) -> Result<&Initializer> {
        self.initializers
            .get(name)
            .with_context(|| format!("weight '{name}' not in the model"))
    }

    /// The value of the `Constant` node whose output is `name`.
    pub fn constant(&self, name: &str) -> Result<&Initializer> {
        self.nodes
            .iter()
            .find(|n| n.outputs.first().map(String::as_str) == Some(name))
            .and_then(|n| n.constant.as_ref())
            .with_context(|| format!("constant '{name}' not in the model"))
    }
}

fn parse_node(bytes: &[u8]) -> Result<Node> {
    let mut node = Node {
        name: String::new(),
        op_type: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
        constant: None,
    };
    let mut attributes = Vec::new();
    let mut r = Reader::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        let Value::Bytes(b) = value else { continue };
        let s = || String::from_utf8(b.to_vec()).context("node string is not UTF-8");
        match field {
            1 => node.inputs.push(s()?),
            2 => node.outputs.push(s()?),
            3 => node.name = s()?,
            4 => node.op_type = s()?,
            5 => attributes.push(b),
            _ => {}
        }
    }
    if node.op_type == "Constant" {
        // AttributeProto: name = 1, t (TensorProto) = 5.
        for a in attributes {
            let (mut name, mut tensor) = (None, None);
            let mut r = Reader::new(a);
            while let Some((field, value)) = r.next_field()? {
                match (field, value) {
                    (1, Value::Bytes(b)) => name = Some(b),
                    (5, Value::Bytes(b)) => tensor = Some(b),
                    _ => {}
                }
            }
            if let (Some(b"value"), Some(t)) = (name, tensor) {
                node.constant = Some(parse_tensor(t)?.1);
            }
        }
    }
    Ok(node)
}

/// The fields of one `TensorProto`, gathered before the element bytes are
/// decoded.
#[derive(Default)]
struct TensorFields {
    dims: Vec<usize>,
    dtype_code: u64,
    name: String,
    floats: Vec<f32>,
    int32s: Vec<i64>,
    int64s: Vec<i64>,
    external: bool,
}

impl TensorFields {
    /// Takes one field other than `raw_data`.
    fn field(&mut self, field: u64, value: Value<'_>) -> Result<()> {
        match (field, value) {
            (1, Value::Varint(v)) => self.dims.push(v as usize),
            (1, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    self.dims.push(p.varint()? as usize);
                }
            }
            (2, Value::Varint(v)) => self.dtype_code = v,
            (4, Value::Fixed32(v)) => self.floats.push(f32::from_bits(v)),
            (4, Value::Bytes(b)) => self
                .floats
                .extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
            (5, Value::Varint(v)) => self.int32s.push(v as i64),
            (5, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    self.int32s.push(p.varint()? as i64);
                }
            }
            (7, Value::Varint(v)) => self.int64s.push(v as i64),
            (7, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    self.int64s.push(p.varint()? as i64);
                }
            }
            (8, Value::Bytes(b)) => {
                self.name = String::from_utf8(b.to_vec()).context("tensor name is not UTF-8")?
            }
            (14, Value::Varint(1)) => self.external = true,
            _ => {}
        }
        Ok(())
    }

    /// The initializer, with `raw` as its `raw_data` field if it had one:
    /// the bytes, or where they are in the file.
    fn finish(self, raw: Option<Data>) -> Result<(String, Initializer)> {
        let Self {
            dims,
            dtype_code,
            name,
            floats,
            int32s,
            int64s,
            external,
        } = self;
        if external {
            bail!("tensor '{name}' keeps its data in an external file, which is not supported");
        }
        let dtype = DataType::from_onnx(dtype_code).with_context(|| {
            format!("tensor '{name}' has unsupported ONNX data type {dtype_code}")
        })?;
        let count = dims
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .with_context(|| format!("tensor '{name}': shape {dims:?} overflows"))?;
        let data = raw.unwrap_or_else(|| {
            Data::Inline(match dtype {
                DataType::F32 => floats.iter().flat_map(|f| f.to_le_bytes()).collect(),
                // ONNX stores every type narrower than 32 bits in `int32_data`.
                DataType::U8 | DataType::I8 => int32s.iter().map(|&v| v as u8).collect(),
                DataType::I32 => int32s
                    .iter()
                    .flat_map(|&v| (v as i32).to_le_bytes())
                    .collect(),
                DataType::I64 => int64s.iter().flat_map(|v| v.to_le_bytes()).collect(),
            })
        });
        let len = match &data {
            Data::Inline(b) => b.len(),
            Data::File { len, .. } => *len,
        };
        if Some(len) != count.checked_mul(dtype.size()) {
            bail!("tensor '{name}': {len} bytes for shape {dims:?} of {dtype:?}");
        }
        Ok((name, Initializer { dims, dtype, data }))
    }
}

fn parse_tensor(bytes: &[u8]) -> Result<(String, Initializer)> {
    let mut t = TensorFields::default();
    let mut raw = None;
    let mut r = Reader::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        match (field, value) {
            (9, Value::Bytes(b)) => raw = Some(Data::Inline(b.to_vec())),
            (field, value) => t.field(field, value)?,
        }
    }
    t.finish(raw)
}

/// A `TensorProto` too large to read whole: every field but `raw_data` is
/// read; `raw_data` is skipped and remembered by its place in the file.
fn read_large_tensor<R: Read + Seek>(s: &mut Stream<R>, end: u64) -> Result<(String, Initializer)> {
    let mut t = TensorFields::default();
    let mut raw = None;
    while s.pos < end {
        let (field, wire) = s.key()?;
        if wire == 2 {
            let n = s.field_len(end)?;
            if field == 9 {
                let file = s.lazy.clone().context("no file to read tensor data from")?;
                raw = Some(Data::File {
                    file,
                    offset: s.pos,
                    len: n,
                });
                s.seek_by(n as u64)?;
            } else {
                let b = s.bytes(n)?;
                t.field(field, Value::Bytes(&b))?;
            }
        } else {
            match wire {
                0 => {
                    let v = s.varint()?;
                    t.field(field, Value::Varint(v))?;
                }
                5 => {
                    let b = s.bytes(4)?;
                    t.field(
                        field,
                        Value::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    )?;
                }
                w => s.skip(w)?,
            }
        }
    }
    if s.pos != end {
        bail!("tensor field overruns its length");
    }
    t.finish(raw)
}

/// A protobuf reader over a file (or a buffer), for the outer messages,
/// which are too large to hold whole.
struct Stream<R> {
    r: R,
    pos: u64,
    len: u64,
    /// The file that large tensors are read from later (`None`: read
    /// everything now).
    lazy: Option<Arc<Mutex<File>>>,
}

impl<R: Read + Seek> Stream<R> {
    fn byte(&mut self) -> Result<u8> {
        let mut b = [0u8];
        self.r.read_exact(&mut b).context("truncated model")?;
        self.pos += 1;
        Ok(b[0])
    }

    fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
        }
        bail!("varint longer than 10 bytes")
    }

    /// The next field's `(number, wire type)`.
    fn key(&mut self) -> Result<(u64, u64)> {
        let key = self.varint()?;
        Ok((key >> 3, key & 7))
    }

    /// A length-delimited field's length, checked against the end of the
    /// message it is in.
    fn field_len(&mut self, end: u64) -> Result<usize> {
        let n = self.varint()?;
        match self.pos.checked_add(n) {
            Some(e) if e <= end && e <= self.len => Ok(n as usize),
            _ => bail!("truncated field: {n} bytes at offset {}", self.pos),
        }
    }

    /// Where the length-delimited field that starts here ends.
    fn end_of_field(&mut self) -> Result<u64> {
        let n = self.field_len(self.len)?;
        Ok(self.pos + n as u64)
    }

    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        if self.pos + n as u64 > self.len {
            bail!("truncated field: {n} bytes at offset {}", self.pos);
        }
        let mut out = vec![0u8; n];
        self.r.read_exact(&mut out).context("truncated model")?;
        self.pos += n as u64;
        Ok(out)
    }

    fn seek_by(&mut self, n: u64) -> Result<()> {
        let to = self.pos.checked_add(n).context("length overflow")?;
        if to > self.len {
            bail!("truncated field: {n} bytes at offset {}", self.pos);
        }
        self.r.seek_relative(n as i64)?;
        self.pos = to;
        Ok(())
    }

    /// Skips a field's value of wire type `wire`.
    fn skip(&mut self, wire: u64) -> Result<()> {
        match wire {
            0 => self.varint().map(drop),
            1 => self.seek_by(8),
            2 => {
                let n = self.field_len(self.len)?;
                self.seek_by(n as u64)
            }
            5 => self.seek_by(4),
            w => bail!("unsupported protobuf wire type {w}"),
        }
    }
}

enum Value<'a> {
    Varint(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
}

/// Protobuf wire-format reader over one message's bytes.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let Some(&b) = self.buf.get(self.pos) else {
                bail!("truncated varint");
            };
            self.pos += 1;
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
        }
        bail!("varint longer than 10 bytes")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("length overflow")?;
        let Some(s) = self.buf.get(self.pos..end) else {
            bail!("truncated field: {n} bytes at offset {}", self.pos);
        };
        self.pos = end;
        Ok(s)
    }

    /// The next `(field number, value)`, or `None` at the end of the message.
    fn next_field(&mut self) -> Result<Option<(u64, Value<'a>)>> {
        // A loop, not recursion: a message of many 64-bit fields must not
        // grow the stack.
        loop {
            if self.at_end() {
                return Ok(None);
            }
            let key = self.varint()?;
            if key & 7 == 1 {
                // 64-bit fixed values (doubles, `uint64_data`) are not read.
                self.take(8)?;
                continue;
            }
            return self.field_value(key);
        }
    }

    fn field_value(&mut self, key: u64) -> Result<Option<(u64, Value<'a>)>> {
        let field = key >> 3;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Value::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            w => bail!("unsupported protobuf wire type {w}"),
        };
        Ok(Some((field, value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    fn field_bytes(field: u64, bytes: &[u8], out: &mut Vec<u8>) {
        varint(field << 3 | 2, out);
        varint(bytes.len() as u64, out);
        out.extend_from_slice(bytes);
    }

    fn field_varint(field: u64, v: u64, out: &mut Vec<u8>) {
        varint(field << 3, out);
        varint(v, out);
    }

    #[test]
    fn reads_raw_and_typed_tensors_and_nodes() {
        // raw_data f32 tensor [2]
        let mut t1 = Vec::new();
        field_varint(1, 2, &mut t1);
        field_varint(2, 1, &mut t1);
        field_bytes(8, b"w", &mut t1);
        let raw: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        field_bytes(9, &raw, &mut t1);
        // int32_data u8 tensor [3], packed
        let mut t2 = Vec::new();
        let mut dims = Vec::new();
        varint(3, &mut dims);
        field_bytes(1, &dims, &mut t2);
        field_varint(2, 2, &mut t2);
        field_bytes(8, b"q", &mut t2);
        let mut packed = Vec::new();
        for v in [0u64, 128, 255] {
            varint(v, &mut packed);
        }
        field_bytes(5, &packed, &mut t2);
        // node
        let mut n = Vec::new();
        field_bytes(1, b"x", &mut n);
        field_bytes(1, b"w", &mut n);
        field_bytes(2, b"y", &mut n);
        field_bytes(3, b"/layer/MatMul", &mut n);
        field_bytes(4, b"MatMul", &mut n);

        let mut graph = Vec::new();
        field_bytes(1, &n, &mut graph);
        field_bytes(5, &t1, &mut graph);
        field_bytes(5, &t2, &mut graph);
        let mut model = Vec::new();
        field_varint(1, 8, &mut model); // ir_version, skipped
        field_bytes(7, &graph, &mut model);

        let g = OnnxGraph::parse(&model).unwrap();
        assert_eq!(g.get("w").unwrap().to_f32().unwrap(), vec![1.5, -2.0]);
        assert_eq!(g.get("q").unwrap().to_u8().unwrap(), vec![0, 128, 255]);
        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].op_type, "MatMul");
        assert_eq!(g.nodes[0].inputs, vec!["x", "w"]);
        assert_eq!(g.nodes[0].outputs, vec!["y"]);
        assert_eq!(g.nodes[0].name, "/layer/MatMul");
    }

    #[test]
    fn many_fixed64_fields_do_not_grow_the_stack() {
        let mut model = Vec::new();
        for _ in 0..1_000_000 {
            varint(1 << 3 | 1, &mut model);
            model.extend_from_slice(&[0; 8]);
        }
        let err = OnnxGraph::parse(&model).unwrap_err();
        assert!(err.to_string().contains("no graph"), "{err:#}");
        let mut r = Reader::new(&model);
        assert!(r.next_field().unwrap().is_none());
    }

    #[test]
    fn reads_a_large_tensor_from_the_file() {
        // A tensor over LAZY_RAW_BYTES is left in the file and read on
        // request; the result equals the in-memory parse.
        let n = LAZY_RAW_BYTES + 7;
        let raw: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
        let mut t = Vec::new();
        field_varint(1, n as u64, &mut t);
        field_varint(2, 2, &mut t);
        field_bytes(8, b"big", &mut t);
        field_bytes(9, &raw, &mut t);
        field_varint(14, 0, &mut t);
        let mut graph = Vec::new();
        field_bytes(5, &t, &mut graph);
        let mut model = Vec::new();
        field_bytes(7, &graph, &mut model);
        let dir = std::env::temp_dir().join(format!("engram-burn-onnx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big.onnx");
        std::fs::write(&path, &model).unwrap();
        let g = OnnxGraph::from_file(&path).unwrap();
        let init = g.get("big").unwrap();
        assert!(matches!(init.data, Data::File { .. }));
        assert_eq!(init.to_u8().unwrap(), raw);
        assert_eq!(
            OnnxGraph::parse(&model)
                .unwrap()
                .get("big")
                .unwrap()
                .to_u8()
                .unwrap(),
            raw
        );
        // Truncated by one byte: refused at open, not at the later read.
        std::fs::write(&path, &model[..model.len() - 1]).unwrap();
        assert!(OnnxGraph::from_file(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_truncated_input() {
        let mut model = Vec::new();
        varint(7 << 3 | 2, &mut model);
        varint(100, &mut model);
        model.extend_from_slice(&[0; 10]);
        assert!(OnnxGraph::parse(&model).is_err());
    }
}
