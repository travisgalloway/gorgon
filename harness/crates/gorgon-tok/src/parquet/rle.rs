//! Parquet RLE / bit-packed hybrid decoder.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RleError {
    #[error("truncated RLE/bit-packed data: {0}")]
    Truncated(String),
    #[error("malformed RLE/bit-packed data: {0}")]
    Malformed(String),
}

/// Maximum values allowed in a single RLE/bit-packed decode call (prevents OOM on forged headers).
pub const MAX_RLE_VALUES: usize = 16 * 1024 * 1024;

/// Decode exactly `count` unsigned values of `bit_width` bits from `bytes`.
pub fn decode_rle_hybrid(
    bytes: &[u8],
    count: usize,
    bit_width: usize,
) -> Result<Vec<usize>, RleError> {
    if count > MAX_RLE_VALUES {
        return Err(RleError::Malformed(format!(
            "RLE value count {count} exceeds limit {MAX_RLE_VALUES}"
        )));
    }
    if bit_width == 0 {
        return Ok(vec![0; count]);
    }
    if bit_width > 32 {
        return Err(RleError::Malformed(format!(
            "bit width {bit_width} out of range [1, 32]"
        )));
    }

    let mut out = Vec::with_capacity(count.min(65536));
    let mut pos = 0usize;
    let byte_width = bit_width.div_ceil(8);

    let read_byte = |pos: &mut usize| -> Result<u8, RleError> {
        if *pos >= bytes.len() {
            return Err(RleError::Truncated(format!("byte at offset {}", *pos)));
        }
        let b = bytes[*pos];
        *pos += 1;
        Ok(b)
    };

    let read_varint = |pos: &mut usize| -> Result<u64, RleError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let b = read_byte(pos)?;
            if shift == 63 && b > 1 {
                return Err(RleError::Malformed("varint exceeds 64 bits".to_string()));
            }
            result |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(RleError::Malformed("varint exceeds 10 bytes".to_string()))
    };

    while out.len() < count {
        let header = read_varint(&mut pos)?;
        if header & 1 == 1 {
            let groups = (header >> 1) as usize;
            let values = groups
                .checked_mul(8)
                .ok_or_else(|| RleError::Malformed("bit-packed group overflow".to_string()))?;
            let n_bytes = groups
                .checked_mul(bit_width)
                .ok_or_else(|| RleError::Malformed("bit-packed byte count overflow".to_string()))?;
            let end = pos
                .checked_add(n_bytes)
                .ok_or_else(|| RleError::Malformed("bit-packed offset overflow".to_string()))?;
            if end > bytes.len() {
                return Err(RleError::Truncated(format!(
                    "{n_bytes} bit-packed bytes at offset {pos}"
                )));
            }
            let base = pos;
            let to_decode = values.min(count.saturating_sub(out.len()));
            let mut bit_pos = 0usize;
            for _ in 0..to_decode {
                let mut v = 0usize;
                for b in 0..bit_width {
                    let abs_bit = bit_pos + b;
                    let byte_idx = base + abs_bit / 8;
                    let bit = (bytes[byte_idx] >> (abs_bit % 8)) & 1;
                    v |= usize::from(bit) << b;
                }
                out.push(v);
                bit_pos += bit_width;
            }
            pos = end;
        } else {
            let run_len = (header >> 1) as usize;
            let end = pos
                .checked_add(byte_width)
                .ok_or_else(|| RleError::Malformed("RLE offset overflow".to_string()))?;
            if end > bytes.len() {
                return Err(RleError::Truncated(format!(
                    "{byte_width}-byte RLE value at offset {pos}"
                )));
            }
            let mut value = 0usize;
            for i in 0..byte_width {
                value |= usize::from(bytes[pos + i]) << (8 * i);
            }
            pos = end;
            let needed = count.saturating_sub(out.len());
            let to_push = run_len.min(needed);
            out.resize(out.len() + to_push, value);
        }
    }

    out.truncate(count);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_packed_block_caps_decode_to_requested_count() {
        // 4096 groups * 8 = 32768 values at bit_width = 1 -> 4096 payload bytes.
        // Header = (4096 << 1) | 1 = 8193 -> varint [0x81, 0x40].
        let mut buf = vec![0x81, 0x40];
        buf.push(0b0000_0001);
        buf.resize(2 + 4096, 0u8);

        let decoded = decode_rle_hybrid(&buf, 1, 1).expect("decode should succeed");
        assert_eq!(decoded, vec![1]);
        assert!(
            decoded.capacity() < 16,
            "expected no excess allocation for count=1, got capacity {}",
            decoded.capacity()
        );
    }
}
