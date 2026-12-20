//! The `vectors` database: every chunk vector of one memory in one value,
//! stored as int8 (plan D12), and the exact search over them.
//!
//! A value is [`codec::VALUE_FORMAT`], a postcard [`Header`], then one block
//! per chunk in chunk order:
//!
//! ```text
//! scale (f32, little-endian) ‖ norm² (f32, little-endian) ‖ dims × i8
//! ```
//!
//! `scale` turns the int8 values back into the vector
//! (`engram_kernels::kernels::dot_i8::quantize`); `norm²` is the squared length
//! of the vector as it was embedded, in `f32`.
//!
//! **Distance.** The search keeps LanceDB's meaning: the squared L2 distance,
//! `|q|² + |v|² − 2 q·v`, with `q·v` the exact int8 dot product times both
//! scales and the two norms taken from the `f32` vectors. For the unit vectors
//! the local models write this is `2 − 2 cos`, as the plan states; the norms
//! keep it right for a provider whose vectors are not unit length (Ollama).
//! A result is clamped at `0.0` (quantization can take a distance a little
//! below it). Each value costs 8 bytes more than the scale alone (392 bytes
//! per 384-dimension chunk).
//!
//! **Order.** The `k` nearest chunks by (distance, memory id, chunk index),
//! the fixed order that replaces LanceDB's (`_distance`, `_rowid`). Each
//! memory then scores `1 / (1 + distance)` of its nearest chunk, as before.

use std::cmp::Ordering;

use anyhow::{bail, Context, Result};
use engram_kernels::kernels::dot_i8;
use serde::{Deserialize, Serialize};

use super::codec;

/// The header of a `vectors` value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Header {
    /// What the vectors were embedded from (`None`: unknown).
    pub embed_sha256: Option<String>,
    pub dims: u32,
    pub count: u32,
}

const BLOCK_HEAD: usize = 8;

/// Encodes the chunks of one memory.
pub(crate) fn encode(
    chunks: &[Vec<f32>],
    dims: usize,
    embed_sha256: Option<&str>,
) -> Result<Vec<u8>> {
    let header = Header {
        embed_sha256: embed_sha256.map(str::to_owned),
        dims: u32::try_from(dims).context("vector width too large")?,
        count: u32::try_from(chunks.len()).context("too many chunks")?,
    };
    let mut out = codec::encode(&header).context("Failed to encode a vectors header")?;
    out.reserve(chunks.len() * (BLOCK_HEAD + dims));
    let mut q = Vec::with_capacity(dims);
    for chunk in chunks {
        if chunk.len() != dims {
            bail!("chunk of {} values in a {dims}-value index", chunk.len());
        }
        let scale = dot_i8::quantize(chunk, &mut q);
        // Saturated, never +inf: a vector of huge values (an Ollama model's
        // unnormalized output) must still be written to a backup, and JSON
        // has no infinity.
        let norm2 = chunk
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v * v)
            .sum::<f32>()
            .min(f32::MAX);
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(&norm2.to_le_bytes());
        out.extend(q.iter().map(|&v| v as u8));
    }
    Ok(out)
}

/// Encodes a value from its parts as [`View`] gives them back: per chunk
/// the scale, the norm² and the int8 values (as bytes). What a restore of
/// the logical export writes.
pub(crate) fn encode_parts(
    embed_sha256: Option<&str>,
    dims: u32,
    blocks: &[(f32, f32, Vec<u8>)],
) -> Result<Vec<u8>> {
    let header = Header {
        embed_sha256: embed_sha256.map(str::to_owned),
        dims,
        count: u32::try_from(blocks.len()).context("too many chunks")?,
    };
    let mut out = codec::encode(&header).context("Failed to encode a vectors header")?;
    for (scale, norm2, values) in blocks {
        if values.len() != dims as usize {
            bail!("chunk of {} values in a {dims}-value index", values.len());
        }
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend_from_slice(&norm2.to_le_bytes());
        out.extend_from_slice(values);
    }
    Ok(out)
}

/// A decoded view of one value: its header and its chunk blocks.
pub(crate) struct View<'a> {
    pub header: Header,
    blocks: &'a [u8],
}

/// One chunk of a [`View`].
pub(crate) struct Chunk<'a> {
    pub scale: f32,
    pub norm2: f32,
    pub values: &'a [u8],
}

impl Chunk<'_> {
    /// The int8 values, copied into `out`.
    pub(crate) fn int8_into(&self, out: &mut Vec<i8>) {
        out.clear();
        out.extend(self.values.iter().map(|&b| b as i8));
    }

    /// The vector these values stand for.
    pub(crate) fn dequantize(&self) -> Vec<f32> {
        self.values
            .iter()
            .map(|&b| f32::from(b as i8) * self.scale)
            .collect()
    }
}

/// Splits a stored value into its header and blocks.
pub(crate) fn view(bytes: &[u8]) -> Result<View<'_>> {
    let (header, blocks) =
        codec::decode_prefix::<Header>(bytes).context("Failed to decode a vectors header")?;
    let expected = (header.dims as usize)
        .checked_add(BLOCK_HEAD)
        .and_then(|block| block.checked_mul(header.count as usize));
    if expected != Some(blocks.len()) {
        bail!(
            "vectors value holds {} bytes for {} chunks of {} values",
            blocks.len(),
            header.count,
            header.dims
        );
    }
    Ok(View { header, blocks })
}

impl<'a> View<'a> {
    /// The chunks, in chunk order.
    pub(crate) fn chunks(&self) -> impl Iterator<Item = Chunk<'a>> + 'a {
        let dims = self.header.dims as usize;
        let blocks = self.blocks;
        blocks.chunks_exact(BLOCK_HEAD + dims).map(|b| Chunk {
            scale: f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            norm2: f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            values: &b[BLOCK_HEAD..],
        })
    }
}

/// A quantized query.
pub(crate) struct Query {
    pub values: Vec<i8>,
    pub scale: f32,
    pub norm2: f32,
}

impl Query {
    pub(crate) fn new(query: &[f32]) -> Self {
        let mut values = Vec::with_capacity(query.len());
        let scale = dot_i8::quantize(query, &mut values);
        let norm2 = query.iter().filter(|v| v.is_finite()).map(|v| v * v).sum();
        Query {
            values,
            scale,
            norm2,
        }
    }

    /// The squared L2 distance to a stored chunk whose int8 values are `v`.
    pub(crate) fn distance(&self, v: &[i8], scale: f32, norm2: f32) -> f32 {
        let dot = dot_i8::dot(&self.values, v) as f32 * self.scale * scale;
        let distance = self.norm2 + norm2 - 2.0 * dot;
        // `inf − inf` (components near f32's limit) is NaN, which `max`
        // would turn into a perfect match.
        if distance.is_nan() {
            f32::INFINITY
        } else {
            distance.max(0.0)
        }
    }
}

/// One candidate chunk: its distance, its memory (an index into the caller's
/// id list) and its chunk index.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Candidate {
    pub distance: f32,
    pub memory: u32,
    pub chunk: u32,
}

/// Keeps the `k` nearest candidates seen.
pub(crate) struct TopK {
    k: usize,
    items: Vec<Candidate>,
}

impl TopK {
    pub(crate) fn new(k: usize) -> Self {
        TopK {
            k,
            items: Vec::with_capacity(k.min(4096).saturating_mul(2)),
        }
    }

    pub(crate) fn push(&mut self, c: Candidate, ids: &[String]) {
        if self.k == 0 {
            return;
        }
        self.items.push(c);
        // Trim in batches: an O(n) select every `k` pushes.
        if self.items.len() >= self.k.saturating_mul(2).max(64) {
            self.trim(ids);
        }
    }

    fn trim(&mut self, ids: &[String]) {
        if self.items.len() > self.k {
            let order = |a: &Candidate, b: &Candidate| cmp(a, b, ids);
            self.items.select_nth_unstable_by(self.k, order);
            self.items.truncate(self.k);
        }
    }

    /// The `k` nearest, nearest first.
    pub(crate) fn finish(mut self, ids: &[String]) -> Vec<Candidate> {
        self.trim(ids);
        self.items.sort_by(|a, b| cmp(a, b, ids));
        self.items
    }
}

/// (distance, memory id, chunk index), the search's fixed order.
fn cmp(a: &Candidate, b: &Candidate, ids: &[String]) -> Ordering {
    a.distance
        .total_cmp(&b.distance)
        .then_with(|| ids[a.memory as usize].cmp(&ids[b.memory as usize]))
        .then(a.chunk.cmp(&b.chunk))
}

/// Every chunk of an index, copied out of the map for
/// [`crate::vector_cache`]: the same search, with no page faults or value
/// decoding per query.
pub(crate) struct Resident {
    dims: usize,
    ids: Vec<String>,
    memory: Vec<u32>,
    chunk: Vec<u32>,
    scales: Vec<f32>,
    norms: Vec<f32>,
    values: Vec<i8>,
}

impl Resident {
    pub(crate) fn new(dims: usize) -> Self {
        Resident {
            dims,
            ids: Vec::new(),
            memory: Vec::new(),
            chunk: Vec::new(),
            scales: Vec::new(),
            norms: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Adds one memory's chunks.
    pub(crate) fn push(&mut self, id: &str, view: &View<'_>) -> Result<()> {
        if view.header.dims as usize != self.dims {
            bail!(
                "memory {id} has {}-dimension vectors in a {}-dimension index",
                view.header.dims,
                self.dims
            );
        }
        let memory = u32::try_from(self.ids.len()).context("too many memories")?;
        self.ids.push(id.to_owned());
        for (chunk, c) in (0u32..).zip(view.chunks()) {
            self.memory.push(memory);
            self.chunk.push(chunk);
            self.scales.push(c.scale);
            self.norms.push(c.norm2);
            self.values.extend(c.values.iter().map(|&b| b as i8));
        }
        Ok(())
    }

    /// The `k` nearest chunks as (memory id, distance), nearest first, over
    /// `restrict` when given.
    /// The width of the vectors held.
    pub(crate) fn dims(&self) -> usize {
        self.dims
    }

    pub(crate) fn nearest(
        &self,
        query: &Query,
        k: usize,
        restrict: Option<&std::collections::BTreeSet<String>>,
    ) -> Vec<(String, f32)> {
        let allowed: Option<Vec<bool>> =
            restrict.map(|set| self.ids.iter().map(|id| set.contains(id)).collect());
        let mut top = TopK::new(k);
        for i in 0..self.memory.len() {
            let memory = self.memory[i];
            if allowed.as_ref().is_some_and(|a| !a[memory as usize]) {
                continue;
            }
            let v = &self.values[i * self.dims..(i + 1) * self.dims];
            top.push(
                Candidate {
                    distance: query.distance(v, self.scales[i], self.norms[i]),
                    memory,
                    chunk: self.chunk[i],
                },
                &self.ids,
            );
        }
        top.finish(&self.ids)
            .into_iter()
            .map(|c| (self.ids[c.memory as usize].clone(), c.distance))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_round_trips_its_header_and_chunks() {
        let chunks = vec![vec![0.5f32, -1.0, 0.25], vec![0.0, 0.0, 0.0]];
        let bytes = encode(&chunks, 3, Some("abc")).unwrap();
        let v = view(&bytes).unwrap();
        assert_eq!(v.header.embed_sha256.as_deref(), Some("abc"));
        assert_eq!((v.header.dims, v.header.count), (3, 2));
        let got: Vec<Vec<f32>> = v.chunks().map(|c| c.dequantize()).collect();
        assert_eq!(got[1], vec![0.0, 0.0, 0.0]);
        for (a, b) in got[0].iter().zip(&chunks[0]) {
            assert!((a - b).abs() < 0.01, "{a} {b}");
        }
        let norms: Vec<f32> = v.chunks().map(|c| c.norm2).collect();
        assert_eq!(norms, vec![1.3125, 0.0]);
        // A width that does not match, and a cut value, are refused.
        assert!(encode(&chunks, 4, None).is_err());
        assert!(view(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn a_nan_distance_is_no_match() {
        let huge = vec![3.0e38f32; 4];
        let q = Query::new(&huge);
        // Both norms and the scaled dot overflow: inf + inf − inf.
        let stored = encode(std::slice::from_ref(&huge), 4, None).unwrap();
        let v = view(&stored).unwrap();
        let c = v.chunks().next().unwrap();
        let mut values = Vec::new();
        c.int8_into(&mut values);
        let d = q.distance(&values, c.scale, c.norm2);
        assert!(!d.is_nan());
        assert_eq!(d, f32::INFINITY);
    }

    #[test]
    fn the_distance_follows_the_f32_one() {
        let a: Vec<f32> = (0..384).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
        let b: Vec<f32> = (0..384).map(|i| ((i * 5) % 11) as f32 - 5.0).collect();
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let stored = encode(std::slice::from_ref(&b), 384, None).unwrap();
        let v = view(&stored).unwrap();
        let c = v.chunks().next().unwrap();
        let mut q = Vec::new();
        c.int8_into(&mut q);
        let d = Query::new(&a).distance(&q, c.scale, c.norm2);
        assert!((d - exact).abs() / exact < 0.01, "{d} vs {exact}");
        // The same vector is at distance 0 (never below).
        let d0 = Query::new(&b).distance(&q, c.scale, c.norm2);
        assert!((0.0..0.5).contains(&d0), "{d0}");
    }

    #[test]
    fn top_k_keeps_the_nearest_in_the_fixed_order() {
        let ids: Vec<String> = ["b", "a", "c"].iter().map(|s| s.to_string()).collect();
        let mut top = TopK::new(3);
        for (i, d) in [5.0f32, 1.0, 1.0, 3.0, 0.5, 1.0].iter().enumerate() {
            top.push(
                Candidate {
                    distance: *d,
                    memory: (i % 3) as u32,
                    chunk: (i / 3) as u32,
                },
                &ids,
            );
        }
        let got: Vec<(f32, &str, u32)> = top
            .finish(&ids)
            .iter()
            .map(|c| (c.distance, ids[c.memory as usize].as_str(), c.chunk))
            .collect();
        // Ties at 1.0 order by id ("a" before "b"), then chunk.
        assert_eq!(got, vec![(0.5, "a", 1), (1.0, "a", 0), (1.0, "c", 0)]);
        assert!(TopK::new(0).finish(&ids).is_empty());
    }
}
