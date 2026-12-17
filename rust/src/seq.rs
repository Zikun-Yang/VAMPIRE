//! Sequence encoding, homopolymer compression, Booth canonicalization,
//! reverse complement, and KMP periodicity primitives.

const ENCODE_LUT: [i8; 256] = {
    let mut table = [-1i8; 256];
    table[b'A' as usize] = 0;
    table[b'a' as usize] = 0;
    table[b'C' as usize] = 1;
    table[b'c' as usize] = 1;
    table[b'G' as usize] = 2;
    table[b'g' as usize] = 2;
    table[b'T' as usize] = 3;
    table[b't' as usize] = 3;
    table
};

const RC_LUT: [u8; 256] = {
    let mut table = [b'N'; 256];
    table[b'A' as usize] = b'T';
    table[b'a' as usize] = b't';
    table[b'C' as usize] = b'G';
    table[b'c' as usize] = b'g';
    table[b'G' as usize] = b'C';
    table[b'g' as usize] = b'c';
    table[b'T' as usize] = b'A';
    table[b't' as usize] = b'a';
    table[b'N' as usize] = b'N';
    table[b'n' as usize] = b'n';
    table
};

/// Encode ASCII DNA bytes into 5-state integers: A=0, C=1, G=2, T=3, N/other=-1.
pub fn encode_seq_bytes(seq: &[u8]) -> Vec<i8> {
    seq.iter().map(|&b| ENCODE_LUT[b as usize]).collect()
}

/// Decode 5-state integer array back to DNA string, preserving -1 (or invalid) as 'N'.
pub fn decode_seq_bytes(encoded: &[i8]) -> String {
    let mut out = Vec::with_capacity(encoded.len());
    for &code in encoded {
        let ch = match code {
            0 => b'A',
            1 => b'C',
            2 => b'G',
            3 => b'T',
            _ => b'N',
        };
        out.push(ch);
    }
    // Safety: all pushed bytes are valid ASCII ('A', 'C', 'G', 'T', 'N').
    unsafe { String::from_utf8_unchecked(out) }
}

/// Compress consecutive identical encoded bases into (values, run_lengths).
pub fn compress_homopolymers(encoded: &[i8]) -> (Vec<i8>, Vec<i32>) {
    if encoded.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut values = Vec::with_capacity(encoded.len());
    let mut counts = Vec::with_capacity(encoded.len());
    let mut cur = encoded[0];
    let mut run: i32 = 1;
    for &b in &encoded[1..] {
        if b == cur {
            run += 1;
        } else {
            values.push(cur);
            counts.push(run);
            cur = b;
            run = 1;
        }
    }
    values.push(cur);
    counts.push(run);
    (values, counts)
}

/// Compute reverse complement of a DNA string, preserving 'N' and mapping unknown bytes to 'N'.
pub fn reverse_complement(seq: &str) -> String {
    let bytes = seq.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    for &b in bytes.iter().rev() {
        out.push(RC_LUT[b as usize]);
    }
    // Safety: all bytes come from RC_LUT which contains only ASCII letters.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Compute lexicographically smallest cyclic rotation in O(n) using Booth's algorithm.
pub fn booth_canonicalize(seq: &str) -> String {
    let bytes = seq.as_bytes();
    let n = bytes.len();
    if n <= 1 {
        return seq.to_string();
    }
    let mut i: usize = 0;
    let mut j: usize = 1;
    let mut k: usize = 0;
    while i < n && j < n && k < n {
        let a = bytes[(i + k) % n];
        let b = bytes[(j + k) % n];
        if a == b {
            k += 1;
        } else if a > b {
            i = i + k + 1;
            if i <= j {
                i = j + 1;
            }
            k = 0;
        } else {
            j = j + k + 1;
            if j <= i {
                j = i + 1;
            }
            k = 0;
        }
    }
    let start = i.min(j);
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&bytes[start..]);
    out.extend_from_slice(&bytes[..start]);
    // Safety: rotation of valid UTF-8 ASCII bytes (or byte slice); fall back if non-ASCII.
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// Check if an encoded sequence is an exact repetition of a shorter period using KMP.
/// Returns (is_periodic, minimal_period).
pub fn is_periodic_seq(encoded: &[i8]) -> (bool, usize) {
    let n = encoded.len();
    if n <= 1 {
        return (false, n);
    }
    let mut pi = vec![0usize; n];
    let mut j = 0usize;
    for i in 1..n {
        while j > 0 && encoded[i] != encoded[j] {
            j = pi[j - 1];
        }
        if encoded[i] == encoded[j] {
            j += 1;
        }
        pi[i] = j;
    }
    let period = n - pi[n - 1];
    let periodic = period < n && n % period == 0;
    (periodic, period)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_decode_preserves_n() {
        let seq = "ACGTNacgtnX";
        let enc = encode_seq_bytes(seq.as_bytes());
        assert_eq!(enc, vec![0, 1, 2, 3, -1, 0, 1, 2, 3, -1, -1]);
        let dec = decode_seq_bytes(&enc);
        assert_eq!(dec, "ACGTNACGTNN");
        assert_eq!(decode_seq_bytes(&[]), "");
    }

    #[test]
    fn test_compress_homopolymers() {
        let enc = encode_seq_bytes(b"ATAAACGGNN");
        let (vals, cnts) = compress_homopolymers(&enc);
        assert_eq!(vals, vec![0, 3, 0, 1, 2, -1]);
        assert_eq!(cnts, vec![1, 1, 3, 1, 2, 2]);
        assert_eq!(compress_homopolymers(&[]), (vec![], vec![]));
    }

    #[test]
    fn test_reverse_complement() {
        assert_eq!(reverse_complement("ACGTN"), "NACGT");
        assert_eq!(reverse_complement("AATTCCgg"), "ccGGAATT");
        assert_eq!(reverse_complement(""), "");
    }

    #[test]
    fn test_booth_canonicalize() {
        assert_eq!(booth_canonicalize("GATTACA"), "ACAGATT");
        assert_eq!(booth_canonicalize("TTGG"), "GGTT");
        assert_eq!(booth_canonicalize("AAAA"), "AAAA");
        assert_eq!(booth_canonicalize(""), "");
        assert_eq!(booth_canonicalize("A"), "A");
    }

    #[test]
    fn test_is_periodic_seq() {
        let p = encode_seq_bytes(b"ACGTACGTACGT");
        assert_eq!(is_periodic_seq(&p), (true, 4));
        let np = encode_seq_bytes(b"ACGTACGTA");
        assert_eq!(is_periodic_seq(&np), (false, 4));
        let np2 = encode_seq_bytes(b"ACGTACGG");
        assert_eq!(is_periodic_seq(&np2), (false, 8));
        assert_eq!(is_periodic_seq(&[]), (false, 0));
    }
}
