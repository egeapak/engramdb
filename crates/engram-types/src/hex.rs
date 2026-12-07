//! Lowercase hex encoding of digests and ids.

/// `bytes` as lowercase hex, two digits per byte.
///
/// The one encoder for the codebase's digests (content and embed digests,
/// project and group ids, layout keys): `sha2` 0.11's `finalize` returns a
/// `hybrid_array::Array` with no `LowerHex`, and the `format!("{b:02x}")`
/// per byte that replaced `{:x}` allocated a `String` per byte.
pub fn lower_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = vec![0u8; bytes.len() * 2];
    let (chunks, _) = out.as_chunks_mut::<2>();
    for (dst, &b) in chunks.iter_mut().zip(bytes) {
        dst[0] = DIGITS[usize::from(b >> 4)];
        dst[1] = DIGITS[usize::from(b & 0x0f)];
    }
    String::from_utf8(out).expect("hex digits are ASCII")
}

#[cfg(test)]
mod tests {
    use super::lower_hex;

    #[test]
    fn matches_the_two_digit_format() {
        let bytes: Vec<u8> = (0..=255).collect();
        let expected: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(lower_hex(&bytes), expected);
        assert_eq!(lower_hex(&[]), "");
    }
}
