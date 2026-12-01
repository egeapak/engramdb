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

use std::collections::HashMap;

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
    /// Element bytes in row-major order, little-endian.
    pub bytes: Vec<u8>,
}

impl Initializer {
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tensor as `f32` values. Fails for any other element type.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DataType::F32 {
            bail!("expected f32, got {:?}", self.dtype);
        }
        Ok(self
            .bytes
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
        Ok(self.bytes.clone())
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
}

/// The weights and the operator list of one ONNX file.
#[derive(Debug, Default)]
pub struct OnnxGraph {
    pub initializers: HashMap<String, Initializer>,
    pub nodes: Vec<Node>,
}

impl OnnxGraph {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&bytes).with_context(|| format!("parse ONNX file {}", path.display()))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut graph = None;
        let mut r = Reader::new(bytes);
        while let Some((field, value)) = r.next_field()? {
            if let (7, Value::Bytes(b)) = (field, value) {
                graph = Some(b);
            }
        }
        let Some(graph) = graph else {
            bail!("no graph in model");
        };
        let mut out = OnnxGraph::default();
        let mut r = Reader::new(graph);
        while let Some((field, value)) = r.next_field()? {
            match (field, value) {
                (1, Value::Bytes(b)) => out.nodes.push(parse_node(b)?),
                (5, Value::Bytes(b)) => {
                    let (name, init) = parse_tensor(b)?;
                    out.initializers.insert(name, init);
                }
                _ => {}
            }
        }
        Ok(out)
    }

    pub fn get(&self, name: &str) -> Result<&Initializer> {
        self.initializers
            .get(name)
            .with_context(|| format!("weight '{name}' not in the model"))
    }
}

fn parse_node(bytes: &[u8]) -> Result<Node> {
    let mut node = Node {
        name: String::new(),
        op_type: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    let mut r = Reader::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        let Value::Bytes(b) = value else { continue };
        let s = || String::from_utf8(b.to_vec()).context("node string is not UTF-8");
        match field {
            1 => node.inputs.push(s()?),
            2 => node.outputs.push(s()?),
            3 => node.name = s()?,
            4 => node.op_type = s()?,
            _ => {}
        }
    }
    Ok(node)
}

fn parse_tensor(bytes: &[u8]) -> Result<(String, Initializer)> {
    let mut dims = Vec::new();
    let mut dtype_code = 0u64;
    let mut name = String::new();
    let mut raw: Option<&[u8]> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut int32s: Vec<i64> = Vec::new();
    let mut int64s: Vec<i64> = Vec::new();
    let mut external = false;

    let mut r = Reader::new(bytes);
    while let Some((field, value)) = r.next_field()? {
        match (field, value) {
            (1, Value::Varint(v)) => dims.push(v as usize),
            (1, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    dims.push(p.varint()? as usize);
                }
            }
            (2, Value::Varint(v)) => dtype_code = v,
            (4, Value::Fixed32(v)) => floats.push(f32::from_bits(v)),
            (4, Value::Bytes(b)) => {
                floats.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
            }
            (5, Value::Varint(v)) => int32s.push(v as i64),
            (5, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    int32s.push(p.varint()? as i64);
                }
            }
            (7, Value::Varint(v)) => int64s.push(v as i64),
            (7, Value::Bytes(b)) => {
                let mut p = Reader::new(b);
                while !p.at_end() {
                    int64s.push(p.varint()? as i64);
                }
            }
            (8, Value::Bytes(b)) => {
                name = String::from_utf8(b.to_vec()).context("tensor name is not UTF-8")?
            }
            (9, Value::Bytes(b)) => raw = Some(b),
            (14, Value::Varint(1)) => external = true,
            _ => {}
        }
    }
    if external {
        bail!("tensor '{name}' keeps its data in an external file, which is not supported");
    }
    let dtype = DataType::from_onnx(dtype_code)
        .with_context(|| format!("tensor '{name}' has unsupported ONNX data type {dtype_code}"))?;
    let count: usize = dims.iter().product();
    let bytes = if let Some(raw) = raw {
        raw.to_vec()
    } else {
        match dtype {
            DataType::F32 => floats.iter().flat_map(|f| f.to_le_bytes()).collect(),
            // ONNX stores every type narrower than 32 bits in `int32_data`.
            DataType::U8 | DataType::I8 => int32s.iter().map(|&v| v as u8).collect(),
            DataType::I32 => int32s
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect(),
            DataType::I64 => int64s.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    };
    if bytes.len() != count * dtype.size() {
        bail!(
            "tensor '{name}': {} bytes for shape {dims:?} of {dtype:?}",
            bytes.len()
        );
    }
    Ok((name, Initializer { dims, dtype, bytes }))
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
        if self.at_end() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = key >> 3;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                // 64-bit fixed values (doubles, `uint64_data`) are not read.
                return self.next_field();
            }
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
    fn rejects_truncated_input() {
        let mut model = Vec::new();
        varint(7 << 3 | 2, &mut model);
        varint(100, &mut model);
        model.extend_from_slice(&[0; 10]);
        assert!(OnnxGraph::parse(&model).is_err());
    }
}
