//! BLAKE3 (single-threaded, incremental).
//!
//! Implements the unkeyed hash, the keyed hash, the derive-key mode, and the
//! extendable output function. Tree hashing uses the same 1024-byte chunk and
//! binary-merkle structure as the BLAKE3 specification.
//!
//! ```
//! let digest = hashpotato::blake3::hash(b"abc");
//! assert_eq!(digest[0], 0x64);
//!
//! let mut xof = hashpotato::blake3::hash_xof(b"abc");
//! let mut out = [0u8; 64];
//! xof.fill(&mut out);
//! ```

use crate::Hasher;

/// Default (and maximum for the fixed-output API) digest length in bytes.
pub const OUT_LEN: usize = 32;
const BLOCK_BYTES: usize = 64;
const CHUNK_LEN: usize = 1024;
const MAX_DEPTH: usize = 54;

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const KEYED_HASH: u32 = 1 << 4;
const DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const DERIVE_KEY_MATERIAL: u32 = 1 << 6;

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn compress(
    cv: &[u32; 8],
    block: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [0u32; 16];
    state[..8].copy_from_slice(cv);
    state[8..12].copy_from_slice(&IV[..4]);
    state[12] = counter as u32;
    state[13] = (counter >> 32) as u32;
    state[14] = block_len;
    state[15] = flags;

    let mut m = *block;
    for round in 0..7 {
        g(&mut state, 0, 4, 8, 12, m[0], m[1]);
        g(&mut state, 1, 5, 9, 13, m[2], m[3]);
        g(&mut state, 2, 6, 10, 14, m[4], m[5]);
        g(&mut state, 3, 7, 11, 15, m[6], m[7]);
        g(&mut state, 0, 5, 10, 15, m[8], m[9]);
        g(&mut state, 1, 6, 11, 12, m[10], m[11]);
        g(&mut state, 2, 7, 8, 13, m[12], m[13]);
        g(&mut state, 3, 4, 9, 14, m[14], m[15]);

        if round != 6 {
            let mut permuted = [0u32; 16];
            for (i, &p) in MSG_PERMUTATION.iter().enumerate() {
                permuted[i] = m[p];
            }
            m = permuted;
        }
    }

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[derive(Clone, Copy)]
struct Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        let words = compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        );
        let mut cv = [0u32; 8];
        cv.copy_from_slice(&words[..8]);
        cv
    }

    fn root_block(&self, output_block_counter: u64) -> [u8; 64] {
        let words = compress(
            &self.input_cv,
            &self.block_words,
            output_block_counter,
            self.block_len,
            self.flags | ROOT,
        );
        let mut bytes = [0u8; 64];
        for (i, word) in words.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8], key: [u32; 8], flags: u32) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Output {
        input_cv: key,
        block_words,
        counter: 0,
        block_len: BLOCK_BYTES as u32,
        flags: flags | PARENT,
    }
}

fn parent_cv(left: [u32; 8], right: [u32; 8], key: [u32; 8], flags: u32) -> [u32; 8] {
    parent_output(left, right, key, flags).chaining_value()
}

/// Incremental BLAKE3 hasher.
#[derive(Clone)]
pub struct Blake3 {
    key: [u32; 8],
    base_flags: u32,
    buf: [u8; CHUNK_LEN],
    buf_len: usize,
    chunk_counter: u64,
    cv_stack: [[u32; 8]; MAX_DEPTH],
    stack_len: usize,
}

impl Blake3 {
    /// Creates an unkeyed hasher.
    pub fn new() -> Self {
        Self::with_key(IV, 0)
    }

    /// Creates a keyed hasher (`keyed_hash` mode).
    pub fn new_keyed(key: &[u8; OUT_LEN]) -> Self {
        let mut words = [0u32; 8];
        for (i, word) in words.iter_mut().enumerate() {
            let j = i * 4;
            *word = u32::from_le_bytes([key[j], key[j + 1], key[j + 2], key[j + 3]]);
        }
        Self::with_key(words, KEYED_HASH)
    }

    /// Creates a hasher for the `derive_key` mode with the given context string.
    pub fn new_derive_key(context: &str) -> Self {
        let mut context_hasher = Self::with_key(IV, DERIVE_KEY_CONTEXT);
        context_hasher.update(context.as_bytes());
        let mut context_key = [0u8; OUT_LEN];
        context_hasher.finalize_xof().fill(&mut context_key);

        let mut words = [0u32; 8];
        for (i, word) in words.iter_mut().enumerate() {
            let j = i * 4;
            *word = u32::from_le_bytes([
                context_key[j],
                context_key[j + 1],
                context_key[j + 2],
                context_key[j + 3],
            ]);
        }
        Self::with_key(words, DERIVE_KEY_MATERIAL)
    }

    fn with_key(key: [u32; 8], base_flags: u32) -> Self {
        Self {
            key,
            base_flags,
            buf: [0u8; CHUNK_LEN],
            buf_len: 0,
            chunk_counter: 0,
            cv_stack: [[0u32; 8]; MAX_DEPTH],
            stack_len: 0,
        }
    }

    /// Absorbs more input.
    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        while !input.is_empty() {
            if self.buf_len == CHUNK_LEN {
                let cv = self.chunk_output().chaining_value();
                self.add_chunk_cv(cv, self.chunk_counter.wrapping_add(1));
                self.chunk_counter = self.chunk_counter.wrapping_add(1);
                self.buf_len = 0;
            }
            let take = core::cmp::min(CHUNK_LEN - self.buf_len, input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
        }
        self
    }

    fn chunk_output(&self) -> Output {
        let mut input_cv = self.key;
        let mut block_flags = self.base_flags | CHUNK_START;
        let mut offset = 0;

        while offset < self.buf_len {
            let take = core::cmp::min(BLOCK_BYTES, self.buf_len - offset);
            let mut block_words = [0u32; 16];
            for i in 0..take {
                block_words[i / 4] |= (self.buf[offset + i] as u32) << (8 * (i % 4));
            }
            let is_last = offset + take == self.buf_len;
            if is_last {
                // The final block is left uncompressed: the root/parent step
                // compresses it exactly once with CHUNK_END (and possibly ROOT).
                return Output {
                    input_cv,
                    block_words,
                    counter: self.chunk_counter,
                    block_len: take as u32,
                    flags: block_flags | CHUNK_END,
                };
            }
            let words = compress(
                &input_cv,
                &block_words,
                self.chunk_counter,
                take as u32,
                block_flags,
            );
            input_cv.copy_from_slice(&words[..8]);
            block_flags = self.base_flags;
            offset += take;
        }

        // Empty chunk: one zero-length block carrying both start and end flags.
        Output {
            input_cv: self.key,
            block_words: [0u32; 16],
            counter: self.chunk_counter,
            block_len: 0,
            flags: self.base_flags | CHUNK_START | CHUNK_END,
        }
    }

    fn add_chunk_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            debug_assert!(self.stack_len > 0);
            self.stack_len -= 1;
            let left = self.cv_stack[self.stack_len];
            new_cv = parent_cv(left, new_cv, self.key, self.base_flags);
            total_chunks >>= 1;
        }
        debug_assert!(self.stack_len < MAX_DEPTH);
        self.cv_stack[self.stack_len] = new_cv;
        self.stack_len += 1;
    }

    /// Returns the 32-byte digest.
    pub fn finalize(&self) -> [u8; OUT_LEN] {
        let mut out = [0u8; OUT_LEN];
        self.finalize_xof().fill(&mut out);
        out
    }

    /// Returns a reader over the extendable output stream.
    pub fn finalize_xof(&self) -> OutputReader {
        let mut output = self.chunk_output();
        for i in (0..self.stack_len).rev() {
            output = parent_output(
                self.cv_stack[i],
                output.chaining_value(),
                self.key,
                self.base_flags,
            );
        }
        OutputReader::new(output)
    }
}

impl Default for Blake3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher for Blake3 {
    const OUTPUT_LEN: usize = OUT_LEN;
    const BLOCK_LEN: usize = BLOCK_BYTES;

    fn new() -> Self {
        Self::with_key(IV, 0)
    }

    fn update(&mut self, input: &[u8]) -> &mut Self {
        Blake3::update(self, input)
    }

    fn finalize_into(self, out: &mut [u8]) {
        assert_eq!(out.len(), OUT_LEN, "output buffer has the wrong length");
        let digest = self.finalize();
        out.copy_from_slice(&digest);
    }
}

/// Reader over a BLAKE3 extendable output stream.
#[derive(Clone)]
pub struct OutputReader {
    output: Output,
    output_block_counter: u64,
    buf: [u8; 64],
    pos: usize,
}

impl OutputReader {
    fn new(output: Output) -> Self {
        Self {
            output,
            output_block_counter: 0,
            buf: [0u8; 64],
            pos: 64,
        }
    }

    /// Fills `out` with the next bytes of the output stream.
    pub fn fill(&mut self, out: &mut [u8]) {
        for byte in out {
            if self.pos == 64 {
                self.buf = self.output.root_block(self.output_block_counter);
                self.output_block_counter = self.output_block_counter.wrapping_add(1);
                self.pos = 0;
            }
            *byte = self.buf[self.pos];
            self.pos += 1;
        }
    }
}

/// One-shot unkeyed BLAKE3 hash.
pub fn hash(input: &[u8]) -> [u8; OUT_LEN] {
    let mut hasher = Blake3::new();
    hasher.update(input);
    hasher.finalize()
}

/// One-shot unkeyed BLAKE3 XOF reader.
pub fn hash_xof(input: &[u8]) -> OutputReader {
    let mut hasher = Blake3::new();
    hasher.update(input);
    hasher.finalize_xof()
}

/// One-shot keyed BLAKE3 hash.
pub fn keyed_hash(key: &[u8; OUT_LEN], input: &[u8]) -> [u8; OUT_LEN] {
    let mut hasher = Blake3::new_keyed(key);
    hasher.update(input);
    hasher.finalize()
}

/// One-shot `derive_key` mode.
pub fn derive_key(context: &str, input: &[u8]) -> [u8; OUT_LEN] {
    let mut hasher = Blake3::new_derive_key(context);
    hasher.update(input);
    hasher.finalize()
}
