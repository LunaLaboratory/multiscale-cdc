#[path = "data/vectors_generated.rs"]
mod vectors_generated;

use hashpotato::{blake3, sha2, sha3, Hasher, Hex};
use vectors_generated::*;

fn hex(bytes: &[u8]) -> String {
    format!("{}", Hex(bytes))
}

fn check(algorithm: &str, len: usize, got: &[u8], expected: &str) {
    assert_eq!(
        hex(got),
        expected,
        "{algorithm} mismatch for input length {len}"
    );
}

fn streaming_matches<H: Hasher>() {
    for &len in &[
        0usize, 1, 7, 55, 56, 57, 63, 64, 65, 111, 112, 113, 127, 128, 129, 1000, 4096,
    ] {
        let input = pattern(len);
        let mut one_shot = vec![0u8; H::OUTPUT_LEN];
        let mut hasher = H::new();
        hasher.update(&input);
        hasher.finalize_into(&mut one_shot);

        for step in [1usize, 7, 64, 1000] {
            let mut chunked = vec![0u8; H::OUTPUT_LEN];
            let mut hasher = H::new();
            for chunk in input.chunks(step) {
                hasher.update(chunk);
            }
            hasher.finalize_into(&mut chunked);
            assert_eq!(
                chunked, one_shot,
                "chunked hashing differs at len={len}, step={step}"
            );
        }
    }
}

#[test]
fn sha2_vectors() {
    for &(len, expected) in SHA224_VECTORS {
        check("SHA-224", len, &sha2::sha224(&pattern(len)), expected);
    }
    for &(len, expected) in SHA256_VECTORS {
        check("SHA-256", len, &sha2::sha256(&pattern(len)), expected);
    }
    for &(len, expected) in SHA384_VECTORS {
        check("SHA-384", len, &sha2::sha384(&pattern(len)), expected);
    }
    for &(len, expected) in SHA512_VECTORS {
        check("SHA-512", len, &sha2::sha512(&pattern(len)), expected);
    }
    for &(len, expected) in SHA512_224_VECTORS {
        check(
            "SHA-512/224",
            len,
            &sha2::sha512_224(&pattern(len)),
            expected,
        );
    }
    for &(len, expected) in SHA512_256_VECTORS {
        check(
            "SHA-512/256",
            len,
            &sha2::sha512_256(&pattern(len)),
            expected,
        );
    }
}

#[test]
fn sha2_known_answers() {
    check(
        "SHA-224",
        3,
        &sha2::sha224(b"abc"),
        "23097d223405d8228642a477bda255b32aadbce4bda0b3f7e36c9da7",
    );
    check(
        "SHA-256",
        3,
        &sha2::sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
    check(
        "SHA-256",
        56,
        &sha2::sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    );
    check(
        "SHA-384",
        3,
        &sha2::sha384(b"abc"),
        "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7",
    );
    check(
        "SHA-512",
        3,
        &sha2::sha512(b"abc"),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
    );
    check(
        "SHA-512/224",
        3,
        &sha2::sha512_224(b"abc"),
        "4634270f707b6a54daae7530460842e20e37ed265ceee9a43e8924aa",
    );
    check(
        "SHA-512/256",
        3,
        &sha2::sha512_256(b"abc"),
        "53048e2681941ef99b2e29b76b4c7dabe4c2d0c634fc6d46e0e2f13107e7af23",
    );
}

#[test]
fn sha3_vectors() {
    for &(len, expected) in SHA3_224_VECTORS {
        check("SHA3-224", len, &sha3::sha3_224(&pattern(len)), expected);
    }
    for &(len, expected) in SHA3_256_VECTORS {
        check("SHA3-256", len, &sha3::sha3_256(&pattern(len)), expected);
    }
    for &(len, expected) in SHA3_384_VECTORS {
        check("SHA3-384", len, &sha3::sha3_384(&pattern(len)), expected);
    }
    for &(len, expected) in SHA3_512_VECTORS {
        check("SHA3-512", len, &sha3::sha3_512(&pattern(len)), expected);
    }
}

#[test]
fn sha3_known_answers() {
    check(
        "SHA3-256",
        3,
        &sha3::sha3_256(b"abc"),
        "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532",
    );
    check(
        "SHA3-512",
        3,
        &sha3::sha3_512(b"abc"),
        "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0",
    );
}

#[test]
fn shake_vectors_and_streaming_squeeze() {
    for &(len, expected) in SHAKE128_VECTORS {
        let input = pattern(len);
        let mut one_shot = [0u8; 200];
        sha3::shake128(&input).squeeze(&mut one_shot);
        check("SHAKE128", len, &one_shot, expected);

        let mut reader = sha3::shake128(&input);
        let mut chunked = [0u8; 200];
        let mut offset = 0;
        for step in [1usize, 3, 31, 64, 101] {
            reader.squeeze(&mut chunked[offset..offset + step]);
            offset += step;
        }
        assert_eq!(chunked, one_shot, "SHAKE128 fractional squeeze, len={len}");
    }

    for &(len, expected) in SHAKE256_VECTORS {
        let input = pattern(len);
        let mut one_shot = [0u8; 200];
        sha3::shake256(&input).squeeze(&mut one_shot);
        check("SHAKE256", len, &one_shot, expected);

        let mut reader = sha3::shake256(&input);
        let mut chunked = [0u8; 200];
        let mut offset = 0;
        for step in [1usize, 3, 31, 64, 101] {
            reader.squeeze(&mut chunked[offset..offset + step]);
            offset += step;
        }
        assert_eq!(chunked, one_shot, "SHAKE256 fractional squeeze, len={len}");
    }

    let mut out = [0u8; 32];
    sha3::shake128(b"").squeeze(&mut out);
    check(
        "SHAKE128",
        0,
        &out,
        "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26",
    );
}

#[test]
fn blake3_official_vectors() {
    for &(len, expected_hash, expected_keyed, expected_derive) in BLAKE3_VECTORS {
        let input = pattern(len);

        let mut got = [0u8; 131];
        blake3::hash_xof(&input).fill(&mut got);
        check("BLAKE3", len, &got, expected_hash);

        let mut hasher = blake3::Blake3::new_keyed(BLAKE3_KEY);
        hasher.update(&input);
        let mut got = [0u8; 131];
        hasher.finalize_xof().fill(&mut got);
        check("BLAKE3 keyed", len, &got, expected_keyed);

        let mut hasher = blake3::Blake3::new_derive_key(BLAKE3_CONTEXT);
        hasher.update(&input);
        let mut got = [0u8; 131];
        hasher.finalize_xof().fill(&mut got);
        check("BLAKE3 derive_key", len, &got, expected_derive);
    }

    check(
        "BLAKE3",
        3,
        &blake3::hash(b"abc"),
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
    );
}

#[test]
fn fixed_output_matches_xof_prefix() {
    for &len in &[0usize, 1, 63, 64, 65, 1000, 1024, 1025] {
        let input = pattern(len);
        let fixed = blake3::hash(&input);
        let mut xof = [0u8; 32];
        blake3::hash_xof(&input).fill(&mut xof);
        assert_eq!(fixed, xof);
    }
}

#[test]
fn streaming_is_chunk_boundary_safe() {
    streaming_matches::<sha2::Sha224>();
    streaming_matches::<sha2::Sha256>();
    streaming_matches::<sha2::Sha384>();
    streaming_matches::<sha2::Sha512>();
    streaming_matches::<sha2::Sha512_224>();
    streaming_matches::<sha2::Sha512_256>();
    streaming_matches::<sha3::Sha3_224>();
    streaming_matches::<sha3::Sha3_256>();
    streaming_matches::<sha3::Sha3_384>();
    streaming_matches::<sha3::Sha3_512>();
    streaming_matches::<blake3::Blake3>();
}

#[test]
fn digest_into_helper_works() {
    let mut out = [0u8; 32];
    hashpotato::digest_into::<sha2::Sha256>(b"abc", &mut out);
    check(
        "SHA-256",
        3,
        &out,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );
}

#[test]
#[should_panic(expected = "wrong length")]
fn wrong_output_buffer_panics() {
    let mut out = [0u8; 31];
    let hasher = sha2::Sha256::new();
    hasher.finalize_into(&mut out);
}
