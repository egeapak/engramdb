//! Minimal `#![forbid(unsafe_code)]` ONNX protobuf reader for offline
//! conversion to `.engw`.
//!
//! Decodes only the five ONNX protobuf message fields needed to extract model
//! weights and operator wiring (`ModelProto.graph`, `GraphProto.node`,
//! `GraphProto.initializer`, `NodeProto`, `TensorProto`) with zero protobuf
//! codegen or external dependencies.

use std::collections::HashMap;

use thiserror::Error;

/// ONNX `TensorProto.DataType` values supported by the converter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxDType {
    F32,
    U8,
    I8,
    I32,
    I64,
}

impl OnnxDType {
    fn from_code(code: u64) -> Option<Self> {
        match code {
            1 => Some(Self::F32),
            2 => Some(Self::U8),
            3 => Some(Self::I8),
            6 => Some(Self::I32),
            7 => Some(Self::I64),
            _ => None,
        }
    }

    fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }
}

/// Errors returned while decoding an ONNX protobuf model.
#[derive(Debug, Error)]
pub enum OnnxError {
    #[error("truncated protobuf stream")]
    Truncated,
    #[error("malformed protobuf: {0}")]
    Malformed(String),
    #[error("missing graph in ModelProto")]
    MissingGraph,
    #[error("missing initializer '{0}'")]
    MissingInitializer(String),
    #[error("duplicate initializer '{0}'")]
    DuplicateInitializer(String),
    #[error("initializer '{name}': {reason}")]
    InvalidTensor { name: String, reason: String },
}

/// One decoded ONNX `TensorProto` initializer.
#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: OnnxDType,
    pub bytes: Vec<u8>,
}

impl OnnxTensor {
    pub fn elem_count(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>, OnnxError> {
        if self.dtype != OnnxDType::F32 {
            return Err(OnnxError::InvalidTensor {
                name: self.name.clone(),
                reason: format!("expected F32, got {:?}", self.dtype),
            });
        }
        Ok(self
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn to_u8(&self) -> Result<Vec<u8>, OnnxError> {
        if self.dtype != OnnxDType::U8 {
            return Err(OnnxError::InvalidTensor {
                name: self.name.clone(),
                reason: format!("expected U8, got {:?}", self.dtype),
            });
        }
        Ok(self.bytes.clone())
    }

    pub fn to_i8(&self) -> Result<Vec<i8>, OnnxError> {
        if self.dtype != OnnxDType::I8 {
            return Err(OnnxError::InvalidTensor {
                name: self.name.clone(),
                reason: format!("expected I8, got {:?}", self.dtype),
            });
        }
        Ok(self.bytes.iter().map(|&b| b as i8).collect())
    }

    pub fn scalar_f32(&self) -> Result<f32, OnnxError> {
        let v = self.to_f32()?;
        match v.as_slice() {
            [x] => Ok(*x),
            _ => Err(OnnxError::InvalidTensor {
                name: self.name.clone(),
                reason: format!("expected 1 f32 scalar, got {}", v.len()),
            }),
        }
    }

    pub fn scalar_u8(&self) -> Result<u8, OnnxError> {
        let v = self.to_u8()?;
        match v.as_slice() {
            [x] => Ok(*x),
            _ => Err(OnnxError::InvalidTensor {
                name: self.name.clone(),
                reason: format!("expected 1 u8 scalar, got {}", v.len()),
            }),
        }
    }
}

/// One decoded ONNX `NodeProto`.
#[derive(Debug, Clone, Default)]
pub struct OnnxNode {
    pub name: String,
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs_i: HashMap<String, i64>,
    pub attrs_f: HashMap<String, f32>,
    /// The `value` tensor of a `Constant` node.
    pub constant: Option<OnnxTensor>,
}

/// Decoded ONNX graph initializers and nodes.
#[derive(Debug, Default)]
pub struct OnnxGraph {
    pub nodes: Vec<OnnxNode>,
    pub initializers: HashMap<String, OnnxTensor>,
}

impl OnnxGraph {
    /// Parses an ONNX `ModelProto` from `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, OnnxError> {
        let mut r = PbReader::new(bytes);
        let mut graph = None;
        while let Some((field, wire)) = r.next_key()? {
            if field == 7 && wire == 2 {
                let sub = r.read_len_delimited()?;
                graph = Some(parse_graph(sub)?);
            } else {
                r.skip(wire)?;
            }
        }
        graph.ok_or(OnnxError::MissingGraph)
    }

    pub fn get(&self, name: &str) -> Result<&OnnxTensor, OnnxError> {
        self.initializers
            .get(name)
            .ok_or_else(|| OnnxError::MissingInitializer(name.to_string()))
    }

    /// The tensor of the `Constant` node whose output is `name`.
    pub fn constant(&self, name: &str) -> Result<&OnnxTensor, OnnxError> {
        self.nodes
            .iter()
            .find(|n| n.outputs.first().is_some_and(|o| o == name))
            .and_then(|n| n.constant.as_ref())
            .ok_or_else(|| OnnxError::MissingInitializer(name.to_string()))
    }
}

fn parse_graph(bytes: &[u8]) -> Result<OnnxGraph, OnnxError> {
    let mut g = OnnxGraph::default();
    let mut r = PbReader::new(bytes);
    while let Some((field, wire)) = r.next_key()? {
        match (field, wire) {
            (1, 2) => {
                let sub = r.read_len_delimited()?;
                g.nodes.push(parse_node(sub)?);
            }
            (5, 2) => {
                let sub = r.read_len_delimited()?;
                if let Some(tensor) = parse_tensor(sub)? {
                    let name = tensor.name.clone();
                    if g.initializers.insert(name.clone(), tensor).is_some() {
                        return Err(OnnxError::DuplicateInitializer(name));
                    }
                }
            }
            (_, w) => r.skip(w)?,
        }
    }
    Ok(g)
}

fn parse_node(bytes: &[u8]) -> Result<OnnxNode, OnnxError> {
    let mut node = OnnxNode::default();
    let mut r = PbReader::new(bytes);
    while let Some((field, wire)) = r.next_key()? {
        if wire != 2 {
            r.skip(wire)?;
            continue;
        }
        let b = r.read_len_delimited()?;
        let s = || {
            std::str::from_utf8(b)
                .map(str::to_string)
                .map_err(|e| OnnxError::Malformed(format!("node utf-8: {e}")))
        };
        match field {
            1 => node.inputs.push(s()?),
            2 => node.outputs.push(s()?),
            3 => node.name = s()?,
            4 => node.op_type = s()?,
            5 => parse_attr(b, &mut node)?,
            _ => {}
        }
    }
    Ok(node)
}

fn parse_attr(bytes: &[u8], node: &mut OnnxNode) -> Result<(), OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut name = String::new();
    let mut f_val: Option<f32> = None;
    let mut i_val: Option<i64> = None;
    let mut tensor: Option<&[u8]> = None;
    while let Some((field, wire)) = r.next_key()? {
        match (field, wire) {
            (1, 2) => {
                name = std::str::from_utf8(r.read_len_delimited()?)
                    .map_err(|e| OnnxError::Malformed(format!("attr utf-8: {e}")))?
                    .to_string();
            }
            (2, 5) => {
                let b = r.read_fixed(4)?;
                f_val = Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            (3, 0) => i_val = Some(r.read_varint()? as i64),
            (5, 2) => tensor = Some(r.read_len_delimited()?),
            (_, w) => r.skip(w)?,
        }
    }
    if let (Some(t), "value") = (tensor, name.as_str()) {
        node.constant = parse_tensor(t)?;
    }
    if !name.is_empty() {
        if let Some(iv) = i_val {
            node.attrs_i.insert(name.clone(), iv);
        }
        if let Some(fv) = f_val {
            node.attrs_f.insert(name, fv);
        }
    }
    Ok(())
}

fn parse_dim(raw_varint: u64) -> Result<usize, OnnxError> {
    let signed = raw_varint as i64;
    usize::try_from(signed)
        .map_err(|_| OnnxError::Malformed(format!("negative or out-of-range dim {signed}")))
}

fn parse_i32_varint(raw_varint: u64) -> Result<i32, OnnxError> {
    let signed = raw_varint as i64;
    i32::try_from(signed)
        .map_err(|_| OnnxError::Malformed(format!("int32_data value {signed} out of range")))
}

fn parse_tensor(bytes: &[u8]) -> Result<Option<OnnxTensor>, OnnxError> {
    let mut r = PbReader::new(bytes);
    let mut dims: Vec<usize> = Vec::new();
    let mut dtype_code: u64 = 0;
    let mut name = String::new();
    let mut data_location: u64 = 0;
    let mut raw_data: Option<Vec<u8>> = None;
    let mut float_data: Vec<u8> = Vec::new();
    let mut int32_data: Vec<i32> = Vec::new();
    let mut int64_data: Vec<u8> = Vec::new();

    while let Some((field, wire)) = r.next_key()? {
        match (field, wire) {
            (1, 0) => dims.push(parse_dim(r.read_varint()?)?),
            (1, 2) => {
                let mut pr = PbReader::new(r.read_len_delimited()?);
                while pr.pos < pr.data.len() {
                    dims.push(parse_dim(pr.read_varint()?)?);
                }
            }
            (2, 0) => dtype_code = r.read_varint()?,
            (4, 5) => float_data.extend_from_slice(r.read_fixed(4)?),
            (4, 2) => {
                let chunk = r.read_len_delimited()?;
                if !chunk.len().is_multiple_of(4) {
                    return Err(OnnxError::Malformed(format!(
                        "packed float_data byte len {} is not a multiple of 4",
                        chunk.len()
                    )));
                }
                float_data.extend_from_slice(chunk);
            }
            (5, 0) => int32_data.push(parse_i32_varint(r.read_varint()?)?),
            (5, 2) => {
                let mut pr = PbReader::new(r.read_len_delimited()?);
                while pr.pos < pr.data.len() {
                    int32_data.push(parse_i32_varint(pr.read_varint()?)?);
                }
            }
            (7, 0) => {
                let v = r.read_varint()? as i64;
                int64_data.extend_from_slice(&v.to_le_bytes());
            }
            (7, 2) => {
                let mut pr = PbReader::new(r.read_len_delimited()?);
                while pr.pos < pr.data.len() {
                    let v = pr.read_varint()? as i64;
                    int64_data.extend_from_slice(&v.to_le_bytes());
                }
            }
            (8, 2) => {
                name = std::str::from_utf8(r.read_len_delimited()?)
                    .map_err(|e| OnnxError::Malformed(format!("tensor name utf-8: {e}")))?
                    .to_string();
            }
            (9, 2) => raw_data = Some(r.read_len_delimited()?.to_vec()),
            (14, 0) => data_location = r.read_varint()?,
            (1 | 2 | 4 | 5 | 7 | 8 | 9 | 14, w) => {
                return Err(OnnxError::Malformed(format!(
                    "unexpected wire type {w} for TensorProto field {field}"
                )));
            }
            (_, w) => r.skip(w)?,
        }
        if dims.len() > u8::MAX as usize {
            return Err(OnnxError::Malformed(format!(
                "tensor rank {} exceeds maximum {}",
                dims.len(),
                u8::MAX
            )));
        }
    }

    if data_location != 0 {
        return Err(OnnxError::InvalidTensor {
            name,
            reason: format!("external tensor data_location={data_location} is not supported"),
        });
    }

    let Some(dtype) = OnnxDType::from_code(dtype_code) else {
        return Ok(None);
    };

    let elems = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OnnxError::InvalidTensor {
            name: name.clone(),
            reason: "shape overflow".into(),
        })?;
    let expected_bytes =
        elems
            .checked_mul(dtype.elem_size())
            .ok_or_else(|| OnnxError::InvalidTensor {
                name: name.clone(),
                reason: "byte size overflow".into(),
            })?;

    let payload = if let Some(raw) = raw_data {
        raw
    } else {
        match dtype {
            OnnxDType::F32 => float_data,
            OnnxDType::U8 => {
                let mut out = Vec::with_capacity(int32_data.len());
                for v in int32_data {
                    let b = u8::try_from(v).map_err(|_| OnnxError::InvalidTensor {
                        name: name.clone(),
                        reason: format!("u8 value {v} out of range 0..=255"),
                    })?;
                    out.push(b);
                }
                out
            }
            OnnxDType::I8 => {
                let mut out = Vec::with_capacity(int32_data.len());
                for v in int32_data {
                    let b = i8::try_from(v).map_err(|_| OnnxError::InvalidTensor {
                        name: name.clone(),
                        reason: format!("i8 value {v} out of range -128..=127"),
                    })?;
                    out.push(b as u8);
                }
                out
            }
            OnnxDType::I32 => {
                let mut out = Vec::with_capacity(int32_data.len() * 4);
                for v in int32_data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            OnnxDType::I64 => int64_data,
        }
    };

    if payload.len() != expected_bytes {
        return Err(OnnxError::InvalidTensor {
            name,
            reason: format!(
                "payload {} bytes != expected {} bytes for {:?} {:?}",
                payload.len(),
                expected_bytes,
                dtype,
                dims
            ),
        });
    }

    Ok(Some(OnnxTensor {
        name,
        dims,
        dtype,
        bytes: payload,
    }))
}

struct PbReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn next_key(&mut self) -> Result<Option<(u32, u8)>, OnnxError> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let key = self.read_varint()?;
        let wire = (key & 0x07) as u8;
        let field = u32::try_from(key >> 3)
            .map_err(|_| OnnxError::Malformed("field number overflow".into()))?;
        if field == 0 {
            return Err(OnnxError::Malformed("field number 0".into()));
        }
        Ok(Some((field, wire)))
    }

    fn read_varint(&mut self) -> Result<u64, OnnxError> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            if self.pos >= self.data.len() {
                return Err(OnnxError::Truncated);
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if shift >= 64 || (shift == 63 && (b & 0x7f) > 1) {
                return Err(OnnxError::Malformed("varint overflow".into()));
            }
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    fn read_fixed(&mut self, n: usize) -> Result<&'a [u8], OnnxError> {
        let end = self.pos.checked_add(n).ok_or(OnnxError::Truncated)?;
        if end > self.data.len() {
            return Err(OnnxError::Truncated);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_len_delimited(&mut self) -> Result<&'a [u8], OnnxError> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| OnnxError::Malformed("length out of range".into()))?;
        self.read_fixed(len)
    }

    fn skip(&mut self, wire: u8) -> Result<(), OnnxError> {
        match wire {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => {
                self.read_fixed(8)?;
                Ok(())
            }
            2 => {
                self.read_len_delimited()?;
                Ok(())
            }
            5 => {
                self.read_fixed(4)?;
                Ok(())
            }
            _ => Err(OnnxError::Malformed(format!(
                "unsupported wire type {wire}"
            ))),
        }
    }
}
