//! # hashpotato
//!
//! Dependency-free cryptographic hash functions written in Rust:
//!
//! | Family | Types |
//! |---|---|
//! | SHA-2 (FIPS 180-4) | [`sha2::Sha224`], [`sha2::Sha256`], [`sha2::Sha384`], [`sha2::Sha512`], [`sha2::Sha512_224`], [`sha2::Sha512_256`] |
//! | SHA-3 (FIPS 202) | [`sha3::Sha3_224`], [`sha3::Sha3_256`], [`sha3::Sha3_384`], [`sha3::Sha3_512`] |
//! | SHAKE (FIPS 202) | [`sha3::Shake128`], [`sha3::Shake256`] |
//! | BLAKE3 | [`blake3::Blake3`] |
//!
//! The crate has no dependencies outside of `core`, uses no `unsafe`, and is
//! `#![no_std]`.
//!
//! ## Streaming API
//!
//! Every fixed-output algorithm implements [`Hasher`]:
//!
//! ```
//! use hashpotato::{Hasher, Hex, sha2::Sha256};
//!
//! let mut hasher = Sha256::new();
//! hasher.update(b"hello ");
//! hasher.update(b"world");
//! let digest = hasher.finalize();
//! assert_eq!(
//!     format!("{}", Hex(&digest)).as_str(),
//!     "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9",
//! );
//! ```
//!
//! Convenience one-shot functions are provided in each module:
//!
//! ```
//! let digest = hashpotato::sha2::sha256(b"abc");
//! assert_eq!(
//!     format!("{}", hashpotato::Hex(&digest)).as_str(),
//!     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
//! );
//! ```
//!
//! ## Security notes
//!
//! These are straight implementations of the published algorithms. They are
//! not hardened against side channels beyond what the algorithms themselves
//! provide, and they have not been independently audited. Use [`ct_eq`] when
//! comparing digests.
//!
//! BLAKE3 signing, SHA-2 HMAC construction, and password hashing (Argon2,
//! scrypt, PBKDF2) are deliberately out of scope for this crate.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

mod util;

pub mod blake3;
pub mod sha2;
pub mod sha3;

pub use util::{ct_eq, Hex};

/// A streaming cryptographic hash function with a fixed-size output.
///
/// This trait is intentionally distinct from [`core::hash::Hasher`], which is
/// for hash tables and is not cryptography.
pub trait Hasher: Sized {
    /// Digest length in bytes.
    const OUTPUT_LEN: usize;
    /// Internal block size in bytes.
    const BLOCK_LEN: usize;

    /// Creates a fresh hasher with the algorithm's initial state.
    fn new() -> Self;

    /// Absorbs more input.
    fn update(&mut self, input: &[u8]) -> &mut Self;

    /// Writes the digest into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `out.len() != Self::OUTPUT_LEN`.
    fn finalize_into(self, out: &mut [u8]);
}

/// One-shot helper for any [`Hasher`].
///
/// ```ignore
/// let mut out = [0u8; 32];
/// hashpotato::digest_into::<hashpotato::sha2::Sha256>(b"abc", &mut out);
/// ```
pub fn digest_into<H: Hasher>(input: &[u8], out: &mut [u8]) {
    let mut hasher = H::new();
    hasher.update(input);
    hasher.finalize_into(out);
}
