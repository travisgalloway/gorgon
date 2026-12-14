//! Raw Snappy block decompression (used by Parquet's `SNAPPY` page codec).

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SnappyError {
    #[error("truncated Snappy data: {0}")]
    Truncated(String),
    #[error("malformed Snappy data: {0}")]
    Malformed(String),
}

/// Maximum uncompressed Snappy block size (256 MiB) to guard against adversarial decompression bombs.
pub const MAX_UNCOMPRESSED_LEN: usize = 256 * 1024 * 1024;

/// Decompress one raw Snappy block.
pub fn decompress(input: &[u8]) -> Result<Vec<u8>, SnappyError> {
    let mut pos = 0usize;

    let read_byte = |pos: &mut usize| -> Result<u8, SnappyError> {
        if *pos >= input.len() {
            return Err(SnappyError::Truncated(format!("byte at offset {}", *pos)));
        }
        let b = input[*pos];
        *pos += 1;
        Ok(b)
    };

    let read_le = |pos: &mut usize, n: usize| -> Result<usize, SnappyError> {
        let end = pos
            .checked_add(n)
            .ok_or_else(|| SnappyError::Malformed("offset overflow".to_string()))?;
        if end > input.len() {
            return Err(SnappyError::Truncated(format!(
                "{n}-byte little-endian field at offset {}",
                *pos
            )));
        }
        let mut v = 0usize;
        for i in 0..n {
            v |= usize::from(input[*pos + i]) << (8 * i);
        }
        *pos = end;
        Ok(v)
    };

    let read_varint = |pos: &mut usize| -> Result<usize, SnappyError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..5 {
            let b = read_byte(pos)?;
            if shift == 28 && b > 0x0f {
                return Err(SnappyError::Malformed(
                    "preamble varint exceeds 32 bits".to_string(),
                ));
            }
            result |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                let len = usize::try_from(result)
                    .map_err(|_| SnappyError::Malformed("preamble length overflow".to_string()))?;
                if len > MAX_UNCOMPRESSED_LEN {
                    return Err(SnappyError::Malformed(format!(
                        "preamble uncompressed length {len} exceeds limit {MAX_UNCOMPRESSED_LEN}"
                    )));
                }
                return Ok(len);
            }
            shift += 7;
        }
        Err(SnappyError::Malformed(
            "preamble varint exceeds 5 bytes".to_string(),
        ))
    };

    let uncompressed_length = read_varint(&mut pos)?;
    let mut out = Vec::with_capacity(uncompressed_length.min(16 * 1024 * 1024));

    while out.len() < uncompressed_length {
        let tag = read_byte(&mut pos)?;
        match tag & 0x03 {
            0 => {
                // LITERAL
                let n = usize::from(tag >> 2);
                let lit_len = if n < 60 {
                    n + 1
                } else {
                    read_le(&mut pos, n - 59)?
                        .checked_add(1)
                        .ok_or_else(|| SnappyError::Malformed("literal length overflow".into()))?
                };
                let end = pos
                    .checked_add(lit_len)
                    .ok_or_else(|| SnappyError::Malformed("literal offset overflow".into()))?;
                if end > input.len() {
                    return Err(SnappyError::Truncated(format!(
                        "{lit_len}-byte literal at offset {pos}"
                    )));
                }
                if out.len().saturating_add(lit_len) > uncompressed_length {
                    return Err(SnappyError::Malformed(format!(
                        "literal of {lit_len} bytes exceeds declared preamble length {uncompressed_length}"
                    )));
                }
                out.extend_from_slice(&input[pos..end]);
                pos = end;
            }
            1 => {
                // COPY_1B - 11-bit offset
                let length = 4 + usize::from((tag >> 2) & 0x07);
                let lo = read_byte(&mut pos)?;
                let offset = (usize::from(tag >> 5) << 8) | usize::from(lo);
                copy_backref(&mut out, offset, length, uncompressed_length)?;
            }
            2 => {
                // COPY_2B
                let length = usize::from(tag >> 2) + 1;
                let offset = read_le(&mut pos, 2)?;
                copy_backref(&mut out, offset, length, uncompressed_length)?;
            }
            3 => {
                // COPY_4B
                let length = usize::from(tag >> 2) + 1;
                let offset = read_le(&mut pos, 4)?;
                copy_backref(&mut out, offset, length, uncompressed_length)?;
            }
            _ => unreachable!(),
        }
    }

    if out.len() != uncompressed_length {
        return Err(SnappyError::Malformed(format!(
            "decompressed length {} != declared preamble length {}",
            out.len(),
            uncompressed_length
        )));
    }
    Ok(out)
}

fn copy_backref(
    out: &mut Vec<u8>,
    offset: usize,
    length: usize,
    max_len: usize,
) -> Result<(), SnappyError> {
    if offset == 0 || offset > out.len() {
        return Err(SnappyError::Malformed(format!(
            "copy offset {offset} out of range (have {} bytes)",
            out.len()
        )));
    }
    if out.len().saturating_add(length) > max_len {
        return Err(SnappyError::Malformed(format!(
            "copy of {length} bytes exceeds declared preamble length {max_len}"
        )));
    }
    let mut src = out.len() - offset;
    for _ in 0..length {
        let byte = out[src];
        out.push(byte);
        src += 1;
    }
    Ok(())
}
