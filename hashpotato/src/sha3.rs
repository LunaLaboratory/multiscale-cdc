//! SHA-3 and SHAKE (FIPS 202), built on Keccak-f[1600].
//!
//! ```
//! let digest = hashpotato::sha3::sha3_256(b"abc");
//! assert_eq!(digest[0], 0x3a);
//!
//! let mut xof = hashpotato::sha3::shake128(b"abc");
//! let mut out = [0u8; 16];
//! xof.squeeze(&mut out);
//! ```

use crate::Hasher;

const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

/// Rotation offsets indexed by `x + 5 * y`.
const RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

fn keccak_f(state: &mut [u64; 25]) {
    for &round_constant in RC.iter() {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }

        // Rho and pi: B[y, 2x + 3y] = rot(A[x, y], r[x, y])
        let mut b = [0u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                let src = x + 5 * y;
                let dst = y + 5 * ((2 * x + 3 * y) % 5);
                b[dst] = state[src].rotate_left(RHO[src]);
            }
        }

        // Chi
        for y in 0..5 {
            for x in 0..5 {
                state[x + 5 * y] =
                    b[x + 5 * y] ^ ((!b[(x + 1) % 5 + 5 * y]) & b[(x + 2) % 5 + 5 * y]);
            }
        }

        // Iota
        state[0] ^= round_constant;
    }
}

#[derive(Clone)]
struct Sponge {
    state: [u64; 25],
    buf: [u8; 168],
    rate: usize,
    pos: usize,
}

impl Sponge {
    fn new(rate: usize) -> Self {
        debug_assert!(rate <= 168 && rate % 8 == 0);
        Self {
            state: [0u64; 25],
            buf: [0u8; 168],
            rate,
            pos: 0,
        }
    }

    fn absorb(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            let take = core::cmp::min(self.rate - self.pos, input.len());
            self.buf[self.pos..self.pos + take].copy_from_slice(&input[..take]);
            self.pos += take;
            input = &input[take..];
            if self.pos == self.rate {
                self.permute_buffer();
            }
        }
    }

    fn permute_buffer(&mut self) {
        for (i, &byte) in self.buf[..self.rate].iter().enumerate() {
            self.state[i / 8] ^= (byte as u64) << (8 * (i % 8));
        }
        keccak_f(&mut self.state);
        self.pos = 0;
    }

    /// Applies the padding rule and permutes the final block.
    fn finish(&mut self, domain: u8) {
        let mut block = [0u8; 168];
        block[..self.pos].copy_from_slice(&self.buf[..self.pos]);
        block[self.pos] ^= domain;
        block[self.rate - 1] ^= 0x80;
        for (i, &byte) in block[..self.rate].iter().enumerate() {
            self.state[i / 8] ^= (byte as u64) << (8 * (i % 8));
        }
        keccak_f(&mut self.state);
        self.pos = 0;
    }

    fn squeeze(&mut self, out: &mut [u8]) {
        for byte in out {
            if self.pos == self.rate {
                keccak_f(&mut self.state);
                self.pos = 0;
            }
            *byte = ((self.state[self.pos / 8] >> (8 * (self.pos % 8))) & 0xff) as u8;
            self.pos += 1;
        }
    }
}

macro_rules! sha3_variant {
    ($name:ident, $rate:expr, $out_len:expr, $one_shot:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone)]
        pub struct $name {
            sponge: Sponge,
        }

        impl $name {
            /// Creates a new hasher.
            pub fn new() -> Self {
                Self {
                    sponge: Sponge::new($rate),
                }
            }

            /// Absorbs more input.
            pub fn update(&mut self, input: &[u8]) -> &mut Self {
                self.sponge.absorb(input);
                self
            }

            /// Returns the digest as a fixed-size array.
            pub fn finalize(mut self) -> [u8; $out_len] {
                self.sponge.finish(0x06);
                let mut out = [0u8; $out_len];
                self.sponge.squeeze(&mut out);
                out
            }

            /// Writes the digest into `out`.
            ///
            /// # Panics
            ///
            /// Panics if `out.len() != $out_len`.
            pub fn finalize_into(mut self, out: &mut [u8]) {
                assert_eq!(out.len(), $out_len, "output buffer has the wrong length");
                self.sponge.finish(0x06);
                self.sponge.squeeze(out);
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Hasher for $name {
            const OUTPUT_LEN: usize = $out_len;
            const BLOCK_LEN: usize = $rate;

            fn new() -> Self {
                Self {
                    sponge: Sponge::new($rate),
                }
            }

            fn update(&mut self, input: &[u8]) -> &mut Self {
                self.sponge.absorb(input);
                self
            }

            fn finalize_into(mut self, out: &mut [u8]) {
                assert_eq!(out.len(), $out_len, "output buffer has the wrong length");
                self.sponge.finish(0x06);
                self.sponge.squeeze(out);
            }
        }

        #[doc = concat!("One-shot ", stringify!($name), " helper.")]
        pub fn $one_shot(input: &[u8]) -> [u8; $out_len] {
            let mut hasher = $name::new();
            hasher.update(input);
            hasher.finalize()
        }
    };
}

sha3_variant!(Sha3_224, 144, 28, sha3_224, "SHA3-224 (224-bit output).");
sha3_variant!(Sha3_256, 136, 32, sha3_256, "SHA3-256 (256-bit output).");
sha3_variant!(Sha3_384, 104, 48, sha3_384, "SHA3-384 (384-bit output).");
sha3_variant!(Sha3_512, 72, 64, sha3_512, "SHA3-512 (512-bit output).");

/// Reader for an extendable-output function (XOF).
///
/// Successive calls to [`squeeze`](Self::squeeze) continue the stream.
#[derive(Clone)]
pub struct ShakeReader {
    sponge: Sponge,
}

impl ShakeReader {
    /// Fills `out` with the next bytes of the output stream.
    pub fn squeeze(&mut self, out: &mut [u8]) {
        self.sponge.squeeze(out);
    }
}

macro_rules! shake_variant {
    ($name:ident, $rate:expr, $one_shot:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone)]
        pub struct $name {
            sponge: Sponge,
        }

        impl $name {
            /// Creates a new XOF state.
            pub fn new() -> Self {
                Self {
                    sponge: Sponge::new($rate),
                }
            }

            /// Absorbs more input.
            pub fn update(&mut self, input: &[u8]) -> &mut Self {
                self.sponge.absorb(input);
                self
            }

            /// Finishes absorption and returns a reader over the output stream.
            pub fn finalize_xof(mut self) -> ShakeReader {
                self.sponge.finish(0x1f);
                ShakeReader {
                    sponge: self.sponge,
                }
            }

            /// Fills `out` with the first bytes of the output stream.
            pub fn finalize(mut self, out: &mut [u8]) {
                self.sponge.finish(0x1f);
                self.sponge.squeeze(out);
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        #[doc = concat!("One-shot ", stringify!($name), " helper returning an output reader.")]
        pub fn $one_shot(input: &[u8]) -> ShakeReader {
            let mut hasher = $name::new();
            hasher.update(input);
            hasher.finalize_xof()
        }
    };
}

shake_variant!(
    Shake128,
    168,
    shake128,
    "SHAKE128 extendable-output function."
);
shake_variant!(
    Shake256,
    136,
    shake256,
    "SHAKE256 extendable-output function."
);
