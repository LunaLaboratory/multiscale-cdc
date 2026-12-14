//! Small shared helpers used by the hash implementations.

use core::fmt;

/// Compares two byte slices without an early exit on the first difference.
///
/// The length check is not constant time. Callers that compare secrets should
/// ensure both slices have a fixed expected length (hash outputs normally do).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Lower-case hexadecimal rendering of a byte slice.
///
/// ```ignore
/// assert_eq!(format!("{}", hashpotato::Hex(&[0xab, 0x01])), "ab01");
/// ```
#[derive(Clone, Copy)]
pub struct Hex<'a>(pub &'a [u8]);

impl fmt::Display for Hex<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        for byte in self.0 {
            f.write_str(core::str::from_utf8(&[DIGITS[(byte >> 4) as usize]]).unwrap())?;
            f.write_str(core::str::from_utf8(&[DIGITS[(byte & 0x0f) as usize]]).unwrap())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_eq_behaviour() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"ab"));
        assert!(ct_eq(b"", b""));
    }
}
