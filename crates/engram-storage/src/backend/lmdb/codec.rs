//! The value encoding and the key helpers of the LMDB backend.
//!
//! **Values** are one version byte, then the value in postcard
//! (<https://postcard.jamesmunns.com/wire-format>): a compact, documented
//! wire format with a 1.0 stability promise, through serde, so a row type is an
//! ordinary `#[derive(Serialize, Deserialize)]` struct. Postcard is not
//! self-describing, so a value type must not use `#[serde(flatten)]`,
//! `#[serde(untagged)]`, `skip_serializing_if` or anything else that makes the
//! field list depend on the value; fields are written in declaration order and
//! a new field is a layout bump of its environment (with a migration for a
//! kept one). Alternatives weighed in PR 2.1: JSON (self-describing, but about
//! 2 to 3 times larger and slower to decode on the scan paths), bincode (its
//! 1.x and 2.x formats differ and the project stopped development in 2025), a
//! hand-written format (more code to get right for no measured gain).
//!
//! **Keys** are raw bytes chosen so that LMDB's byte order is the order a range
//! scan needs: a memory id as its UTF-8 bytes, a time as [`time_key`].

use serde::{de::DeserializeOwned, Deserialize, Serialize};

/// The version byte every value starts with. A value with another byte is
/// refused, never guessed at: the layout version of its environment says how
/// to read it, and a migration rewrites every value when it changes.
pub(crate) const VALUE_FORMAT: u8 = 1;

/// Encodes `value` as [`VALUE_FORMAT`] followed by its postcard bytes.
pub(crate) fn encode<T: Serialize + ?Sized>(value: &T) -> heed::Result<Vec<u8>> {
    postcard::to_extend(value, vec![VALUE_FORMAT]).map_err(|e| heed::Error::Encoding(Box::new(e)))
}

/// Decodes a value [`encode`] wrote.
pub(crate) fn decode<T: DeserializeOwned>(bytes: &[u8]) -> heed::Result<T> {
    decode_borrowed(bytes)
}

/// [`decode`] for a value that borrows from the stored bytes (a `&str` or
/// `&[u8]` field reads straight from the memory map, with no copy).
pub(crate) fn decode_borrowed<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> heed::Result<T> {
    match bytes.split_first() {
        Some((&VALUE_FORMAT, body)) => {
            let (value, rest) = postcard::take_from_bytes::<T>(body)
                .map_err(|e| heed::Error::Decoding(Box::new(e)))?;
            if rest.is_empty() {
                Ok(value)
            } else {
                Err(heed::Error::Decoding(
                    format!("{} bytes after the value", rest.len()).into(),
                ))
            }
        }
        Some((other, _)) => Err(heed::Error::Decoding(
            format!("value format {other} (this binary reads {VALUE_FORMAT})").into(),
        )),
        None => Err(heed::Error::Decoding("empty value".into())),
    }
}

/// Decodes a value [`encode`] wrote at the start of `bytes`, and returns it
/// with the bytes after it (a value with a raw tail, like `vectors`).
pub(crate) fn decode_prefix<T: DeserializeOwned>(bytes: &[u8]) -> heed::Result<(T, &[u8])> {
    match bytes.split_first() {
        Some((&VALUE_FORMAT, body)) => {
            postcard::take_from_bytes::<T>(body).map_err(|e| heed::Error::Decoding(Box::new(e)))
        }
        Some((other, _)) => Err(heed::Error::Decoding(
            format!("value format {other} (this binary reads {VALUE_FORMAT})").into(),
        )),
        None => Err(heed::Error::Decoding("empty value".into())),
    }
}

/// Eight bytes whose byte order is the numeric order of `micros`, negative
/// times included (the sign bit flipped, big-endian), so a time window is one
/// key range. Telemetry keys are this followed by the event id.
pub(crate) fn time_key(micros: i64) -> [u8; 8] {
    ((micros as u64) ^ (1 << 63)).to_be_bytes()
}

/// The inverse of [`time_key`] on the first eight bytes of `key`; `None` for a
/// shorter key.
pub(crate) fn time_of_key(key: &[u8]) -> Option<i64> {
    let head: [u8; 8] = key.get(..8)?.try_into().ok()?;
    Some((u64::from_be_bytes(head) ^ (1 << 63)) as i64)
}

/// A telemetry key: [`time_key`] then `id`.
pub(crate) fn event_key(micros: i64, id: &[u8]) -> Vec<u8> {
    let mut key = Vec::with_capacity(8 + id.len());
    key.extend_from_slice(&time_key(micros));
    key.extend_from_slice(id);
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum Kind {
        A,
        B(u32),
        Other(String),
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Row {
        id: String,
        score: f64,
        scale: f32,
        tags: Vec<String>,
        expires: Option<String>,
        kind: Kind,
        vector: Vec<i8>,
        count: u64,
    }

    fn row() -> Row {
        Row {
            id: "0193a7c2-memory".into(),
            score: f64::NAN,
            scale: 0.25,
            tags: vec!["a".into(), "b c".into()],
            expires: None,
            kind: Kind::Other("newer".into()),
            vector: vec![-127, 0, 127],
            count: u64::MAX,
        }
    }

    #[test]
    fn a_value_round_trips_with_its_version_byte() {
        let bytes = encode(&row()).unwrap();
        assert_eq!(bytes[0], VALUE_FORMAT);
        let back: Row = decode(&bytes).unwrap();
        // NaN != NaN: compare the bits of the float and the rest as is.
        assert!(back.score.is_nan());
        assert_eq!(
            Row { score: 0.0, ..back },
            Row {
                score: 0.0,
                ..row()
            }
        );
        for kind in [Kind::A, Kind::B(7)] {
            let back: Kind = decode(&encode(&kind).unwrap()).unwrap();
            assert_eq!(back, kind);
        }
    }

    #[test]
    fn another_version_trailing_bytes_and_empty_values_are_refused() {
        let mut bytes = encode(&row()).unwrap();
        let mut other = bytes.clone();
        other[0] = VALUE_FORMAT + 1;
        let err = decode::<Row>(&other).unwrap_err().to_string();
        assert!(err.contains("value format 2"), "{err}");
        bytes.push(0);
        let err = decode::<Row>(&bytes).unwrap_err().to_string();
        assert!(err.contains("1 bytes after the value"), "{err}");
        assert!(decode::<Row>(&[]).is_err());
        assert!(decode::<Row>(&[VALUE_FORMAT]).is_err());
    }

    #[test]
    fn time_keys_sort_like_the_times() {
        let times = [
            i64::MIN,
            -1_000_000,
            -1,
            0,
            1,
            1_766_000_000_000_000,
            i64::MAX,
        ];
        for pair in times.windows(2) {
            assert!(time_key(pair[0]) < time_key(pair[1]), "{pair:?}");
        }
        for t in times {
            assert_eq!(time_of_key(&event_key(t, b"id")), Some(t));
        }
        assert_eq!(time_of_key(b"short"), None);
        let a = event_key(5, b"b");
        let b = event_key(6, b"a");
        assert!(a < b, "the time decides before the id");
    }
}
