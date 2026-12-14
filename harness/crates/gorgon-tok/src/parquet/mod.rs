//! Minimal pure-Rust Parquet reader for flat `BYTE_ARRAY` string columns.
//!
//! Supports `UNCOMPRESSED` and `SNAPPY` codecs, `DATA_PAGE` V1 and `DICTIONARY_PAGE`,
//! `PLAIN`/`PLAIN_DICTIONARY`/`RLE_DICTIONARY` encodings, and flat non-repeated schemas.
//! Anything outside that subset returns a structured `ParquetError`.

pub mod metadata;
pub mod rle;
pub mod snappy;
pub mod thrift_compact;

use metadata::{
    codec, decode_file_metadata, decode_page_header, encoding, page_type, physical_type,
    repetition_type, ParquetDataPageHeader,
};
use rle::decode_rle_hybrid;
use std::path::Path;
use thiserror::Error;
use thrift_compact::ThriftCompactReader;

#[derive(Debug, Error)]
pub enum ParquetError {
    #[error("not a Parquet file: {0}")]
    NotParquet(String),
    #[error("truncated Parquet file: {0}")]
    Truncated(String),
    #[error("malformed Parquet file: {0}")]
    Malformed(String),
    #[error("unsupported Parquet codec {codec} in {file}; re-write the shards with compression=\"snappy\" (src/data/corpus.py write_shards)")]
    UnsupportedCodec { codec: String, file: String },
    #[error("unsupported Parquet encoding {encoding} in {file}")]
    UnsupportedEncoding { encoding: String, file: String },
    #[error("unsupported Parquet page type {page} in {file} (only DATA_PAGE / DICTIONARY_PAGE V1 are supported)")]
    UnsupportedPageType { page: String, file: String },
    #[error("unsupported Parquet schema in {file}: {message}")]
    UnsupportedSchema { message: String, file: String },
    #[error("column '{column}' not found in {file}")]
    ColumnNotFound { column: String, file: String },
}

/// Read every non-null value of `column` (default `"text"`) from a Parquet file at `path`.
///
/// Returns `(values, nulls_skipped)` in row-group -> page -> row order.
pub fn read_string_column(path: &Path, column: &str) -> Result<(Vec<String>, usize), ParquetError> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>")
        .to_string();
    let data = std::fs::read(path)
        .map_err(|e| ParquetError::Truncated(format!("cannot read {file_name}: {e}")))?;
    read_string_column_bytes(&data, &file_name, column)
}

/// Read every non-null value of `column` from raw Parquet bytes.
pub fn read_string_column_bytes(
    data: &[u8],
    file_name: &str,
    column: &str,
) -> Result<(Vec<String>, usize), ParquetError> {
    let n = data.len();
    if n < 12 {
        return Err(ParquetError::NotParquet(format!(
            "{file_name} is only {n} bytes"
        )));
    }
    if &data[0..4] != b"PAR1" {
        return Err(ParquetError::NotParquet(format!(
            "{file_name} missing leading PAR1 magic"
        )));
    }
    let tail = &data[n - 4..n];
    if tail != b"PAR1" {
        if tail == b"PARE" {
            return Err(ParquetError::NotParquet(format!(
                "{file_name} has an encrypted footer (PARE) — not supported"
            )));
        }
        return Err(ParquetError::NotParquet(format!(
            "{file_name} missing trailing PAR1 magic"
        )));
    }

    let footer_len =
        u32::from_le_bytes([data[n - 8], data[n - 7], data[n - 6], data[n - 5]]) as usize;
    if 12usize.saturating_add(footer_len) > n {
        return Err(ParquetError::Truncated(format!(
            "{file_name} footer length {footer_len} exceeds file size {n}"
        )));
    }
    let footer_start = n - 8 - footer_len;
    let mut footer_reader = ThriftCompactReader::new(&data[footer_start..n - 8], 0);
    let meta = decode_file_metadata(&mut footer_reader)
        .map_err(|e| ParquetError::Malformed(format!("{file_name} footer: {e}")))?;

    if meta.schema.is_empty() {
        return Err(ParquetError::UnsupportedSchema {
            message: "empty schema".to_string(),
            file: file_name.to_string(),
        });
    }
    let root = &meta.schema[0];
    let children = &meta.schema[1..];
    if children.len() != root.num_children.max(0) as usize || root.num_children < 0 {
        return Err(ParquetError::UnsupportedSchema {
            message: format!(
                "root num_children ({}) does not match {} trailing schema elements",
                root.num_children,
                children.len()
            ),
            file: file_name.to_string(),
        });
    }
    if !children.iter().all(|c| c.num_children == 0) {
        return Err(ParquetError::UnsupportedSchema {
            message: "nested (non-flat) schema is not supported".to_string(),
            file: file_name.to_string(),
        });
    }
    let col =
        children
            .iter()
            .find(|c| c.name == column)
            .ok_or_else(|| ParquetError::ColumnNotFound {
                column: column.to_string(),
                file: file_name.to_string(),
            })?;
    if col.physical_type != Some(physical_type::BYTE_ARRAY) {
        return Err(ParquetError::UnsupportedSchema {
            message: format!(
                "column '{column}' has physical type {}, expected BYTE_ARRAY",
                physical_type::name(col.physical_type.unwrap_or(-1))
            ),
            file: file_name.to_string(),
        });
    }
    let rep = col.repetition_type.unwrap_or(repetition_type::REQUIRED);
    if rep == repetition_type::REPEATED {
        return Err(ParquetError::UnsupportedSchema {
            message: format!("column '{column}' is REPEATED (lists are not supported)"),
            file: file_name.to_string(),
        });
    }
    let max_def: usize = if rep == repetition_type::OPTIONAL {
        1
    } else {
        0
    };

    let mut values: Vec<String> = Vec::new();
    let mut nulls_skipped: usize = 0;

    for rg in &meta.row_groups {
        let chunk = rg
            .columns
            .iter()
            .find(|c| {
                c.meta_data
                    .as_ref()
                    .is_some_and(|m| m.path_in_schema.len() == 1 && m.path_in_schema[0] == column)
            })
            .ok_or_else(|| ParquetError::ColumnNotFound {
                column: column.to_string(),
                file: file_name.to_string(),
            })?;
        let cmeta = chunk.meta_data.as_ref().ok_or_else(|| {
            ParquetError::Malformed(format!("{file_name}: column chunk missing meta_data"))
        })?;
        if let Some(fp) = &chunk.file_path {
            if !fp.is_empty() {
                return Err(ParquetError::UnsupportedSchema {
                    message: format!(
                        "column chunk stored in an external file ({fp}) is not supported"
                    ),
                    file: file_name.to_string(),
                });
            }
        }
        if cmeta.codec != codec::UNCOMPRESSED && cmeta.codec != codec::SNAPPY {
            return Err(ParquetError::UnsupportedCodec {
                codec: codec::name(cmeta.codec),
                file: file_name.to_string(),
            });
        }

        let start_i64 = if cmeta.dictionary_page_offset > 0
            && cmeta.dictionary_page_offset < cmeta.data_page_offset
        {
            cmeta.dictionary_page_offset
        } else {
            cmeta.data_page_offset
        };
        let end_i64 = start_i64
            .checked_add(cmeta.total_compressed_size)
            .ok_or_else(|| {
                ParquetError::Truncated(format!("{file_name}: column chunk range overflow"))
            })?;
        if start_i64 < 0 || end_i64 < start_i64 || (end_i64 as usize) > n {
            return Err(ParquetError::Truncated(format!(
                "{file_name}: column chunk range [{start_i64}, {end_i64}) out of bounds (file is {n} bytes)"
            )));
        }
        let chunk_bytes = &data[start_i64 as usize..end_i64 as usize];

        let mut dictionary: Vec<Vec<u8>> = Vec::new();
        let mut local_off = 0usize;
        let mut values_read = 0usize;
        let num_values = usize::try_from(cmeta.num_values).map_err(|_| {
            ParquetError::Malformed(format!(
                "{file_name}: negative num_values {}",
                cmeta.num_values
            ))
        })?;

        while local_off < chunk_bytes.len() && values_read < num_values {
            let mut hr = ThriftCompactReader::new(chunk_bytes, local_off);
            let ph = decode_page_header(&mut hr)
                .map_err(|e| ParquetError::Malformed(format!("{file_name}: page header: {e}")))?;
            let body_start = hr.pos;
            if ph.compressed_page_size < 0 || ph.uncompressed_page_size < 0 {
                return Err(ParquetError::Truncated(format!(
                    "{file_name}: negative page size"
                )));
            }
            let comp_len = ph.compressed_page_size as usize;
            let uncomp_len = ph.uncompressed_page_size as usize;
            if uncomp_len > snappy::MAX_UNCOMPRESSED_LEN {
                return Err(ParquetError::Malformed(format!(
                    "{file_name}: uncompressed page size {uncomp_len} exceeds limit {}",
                    snappy::MAX_UNCOMPRESSED_LEN
                )));
            }
            let body_end = body_start.checked_add(comp_len).ok_or_else(|| {
                ParquetError::Truncated(format!("{file_name}: page body overflow"))
            })?;
            if body_end > chunk_bytes.len() {
                return Err(ParquetError::Truncated(format!(
                    "{file_name}: page body out of bounds"
                )));
            }
            let raw_body = &chunk_bytes[body_start..body_end];
            let decompressed: Vec<u8>;
            let body: &[u8] = if cmeta.codec == codec::UNCOMPRESSED {
                if raw_body.len() != uncomp_len {
                    return Err(ParquetError::Malformed(format!(
                        "{file_name}: uncompressed page size mismatch ({} != {uncomp_len})",
                        raw_body.len()
                    )));
                }
                raw_body
            } else {
                decompressed = snappy::decompress(raw_body)
                    .map_err(|e| ParquetError::Malformed(format!("{file_name}: {e}")))?;
                if decompressed.len() != uncomp_len {
                    return Err(ParquetError::Malformed(format!(
                        "{file_name}: decompressed page size mismatch ({} != {uncomp_len})",
                        decompressed.len()
                    )));
                }
                &decompressed
            };

            match ph.page_type {
                page_type::DICTIONARY_PAGE => {
                    let dph = ph.dictionary_page_header.as_ref().ok_or_else(|| {
                        ParquetError::Malformed(format!(
                            "{file_name}: DICTIONARY_PAGE missing dictionary_page_header"
                        ))
                    })?;
                    if dph.encoding != encoding::PLAIN && dph.encoding != encoding::PLAIN_DICTIONARY
                    {
                        return Err(ParquetError::UnsupportedEncoding {
                            encoding: format!("{} (dictionary page)", encoding::name(dph.encoding)),
                            file: file_name.to_string(),
                        });
                    }
                    let count = usize::try_from(dph.num_values).map_err(|_| {
                        ParquetError::Malformed(format!(
                            "{file_name}: negative dictionary num_values {}",
                            dph.num_values
                        ))
                    })?;
                    dictionary = decode_dictionary_page(body, count, file_name)?;
                }
                page_type::DATA_PAGE => {
                    let dh = ph.data_page_header.as_ref().ok_or_else(|| {
                        ParquetError::Malformed(format!(
                            "{file_name}: DATA_PAGE missing data_page_header"
                        ))
                    })?;
                    let page_values =
                        decode_data_page_v1(body, dh, max_def, &dictionary, file_name)?;
                    values_read += page_values.len();
                    for v in page_values {
                        match v {
                            Some(bytes) => {
                                values.push(String::from_utf8_lossy(&bytes).into_owned())
                            }
                            None => nulls_skipped += 1,
                        }
                    }
                }
                other => {
                    return Err(ParquetError::UnsupportedPageType {
                        page: page_type::name(other),
                        file: file_name.to_string(),
                    });
                }
            }

            local_off = body_end;
        }

        if values_read != num_values {
            return Err(ParquetError::Malformed(format!(
                "{file_name}: row group column chunk expected {num_values} values, read {values_read}"
            )));
        }
    }

    Ok((values, nulls_skipped))
}

fn decode_dictionary_page(
    body: &[u8],
    count: usize,
    file: &str,
) -> Result<Vec<Vec<u8>>, ParquetError> {
    if count > body.len() / 4 {
        return Err(ParquetError::Truncated(format!(
            "{file}: dictionary page count {count} exceeds available {} bytes",
            body.len()
        )));
    }
    let mut dict = Vec::with_capacity(count.min(65536));
    let mut pos = 0usize;
    for _ in 0..count {
        if pos + 4 > body.len() {
            return Err(ParquetError::Truncated(format!(
                "{file}: dictionary page entry length truncated"
            )));
        }
        let len =
            u32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| ParquetError::Truncated(format!("{file}: dictionary entry overflow")))?;
        if end > body.len() {
            return Err(ParquetError::Truncated(format!(
                "{file}: dictionary page entry bytes truncated"
            )));
        }
        dict.push(body[pos..end].to_vec());
        pos = end;
    }
    Ok(dict)
}

fn decode_data_page_v1(
    body: &[u8],
    header: &ParquetDataPageHeader,
    max_def: usize,
    dictionary: &[Vec<u8>],
    file: &str,
) -> Result<Vec<Option<Vec<u8>>>, ParquetError> {
    let num_values = usize::try_from(header.num_values).map_err(|_| {
        ParquetError::Malformed(format!(
            "{file}: negative data page num_values {}",
            header.num_values
        ))
    })?;
    if num_values > rle::MAX_RLE_VALUES {
        return Err(ParquetError::Malformed(format!(
            "{file}: data page num_values {num_values} exceeds limit {}",
            rle::MAX_RLE_VALUES
        )));
    }
    let mut pos = 0usize;

    let def_levels = if max_def > 0 {
        if header.definition_level_encoding != encoding::RLE {
            return Err(ParquetError::UnsupportedEncoding {
                encoding: format!(
                    "{} (definition levels; BIT_PACKED is the deprecated form and is not supported)",
                    encoding::name(header.definition_level_encoding)
                ),
                file: file.to_string(),
            });
        }
        if pos + 4 > body.len() {
            return Err(ParquetError::Truncated(format!(
                "{file}: definition-level length"
            )));
        }
        let byte_len =
            u32::from_le_bytes([body[pos], body[pos + 1], body[pos + 2], body[pos + 3]]) as usize;
        pos += 4;
        let end = pos.checked_add(byte_len).ok_or_else(|| {
            ParquetError::Truncated(format!("{file}: definition levels overflow"))
        })?;
        if end > body.len() {
            return Err(ParquetError::Truncated(format!(
                "{file}: definition levels truncated"
            )));
        }
        let level_bytes = &body[pos..end];
        pos = end;
        decode_rle_hybrid(level_bytes, num_values, 1)
            .map_err(|e| ParquetError::Malformed(format!("{file}: definition levels: {e}")))?
    } else {
        vec![0; num_values]
    };

    let non_null_count = def_levels.iter().filter(|&&d| d == max_def).count();
    let values_section = if pos <= body.len() { &body[pos..] } else { &[] };

    let mut raw_values: Vec<Vec<u8>> = Vec::with_capacity(non_null_count.min(65536));
    match header.encoding {
        encoding::RLE_DICTIONARY | encoding::PLAIN_DICTIONARY => {
            if non_null_count > 0 {
                if dictionary.is_empty() {
                    return Err(ParquetError::Malformed(format!(
                        "{file}: dictionary-encoded data page has {non_null_count} non-null values but empty dictionary"
                    )));
                }
                if values_section.is_empty() {
                    return Err(ParquetError::Truncated(format!(
                        "{file}: dictionary-index section missing bit-width byte"
                    )));
                }
                let bit_width = usize::from(values_section[0]);
                let idx_bytes = &values_section[1..];
                let idxs =
                    decode_rle_hybrid(idx_bytes, non_null_count, bit_width).map_err(|e| {
                        ParquetError::Malformed(format!("{file}: dictionary indices: {e}"))
                    })?;
                for idx in idxs {
                    let entry = dictionary.get(idx).ok_or_else(|| {
                        ParquetError::Malformed(format!(
                            "{file}: dictionary index {idx} out of range [0, {})",
                            dictionary.len()
                        ))
                    })?;
                    raw_values.push(entry.clone());
                }
            }
        }
        encoding::PLAIN => {
            if non_null_count > values_section.len() / 4 {
                return Err(ParquetError::Truncated(format!(
                    "{file}: PLAIN value count {non_null_count} exceeds available {} bytes",
                    values_section.len()
                )));
            }
            let mut p = 0usize;
            for _ in 0..non_null_count {
                if p + 4 > values_section.len() {
                    return Err(ParquetError::Truncated(format!(
                        "{file}: PLAIN value length truncated"
                    )));
                }
                let len = u32::from_le_bytes([
                    values_section[p],
                    values_section[p + 1],
                    values_section[p + 2],
                    values_section[p + 3],
                ]) as usize;
                p += 4;
                let end = p.checked_add(len).ok_or_else(|| {
                    ParquetError::Truncated(format!("{file}: PLAIN value overflow"))
                })?;
                if end > values_section.len() {
                    return Err(ParquetError::Truncated(format!(
                        "{file}: PLAIN value bytes truncated"
                    )));
                }
                raw_values.push(values_section[p..end].to_vec());
                p = end;
            }
        }
        other => {
            return Err(ParquetError::UnsupportedEncoding {
                encoding: encoding::name(other),
                file: file.to_string(),
            });
        }
    }

    if raw_values.len() != non_null_count {
        return Err(ParquetError::Malformed(format!(
            "{file}: expected {non_null_count} non-null values, decoded {}",
            raw_values.len()
        )));
    }

    let mut out = Vec::with_capacity(num_values.min(65536));
    let mut iter = raw_values.into_iter();
    for d in def_levels {
        if d == max_def {
            out.push(iter.next());
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures")
    }

    #[test]
    fn reads_snappy_dict_with_nulls() {
        let path = fixtures_dir().join("parquet-snappy-dict.parquet");
        let (values, nulls) = read_string_column(&path, "text").unwrap();
        assert_eq!(values, vec!["a", "", "ccc", "a", ""]);
        assert_eq!(nulls, 2);
    }

    #[test]
    fn reads_plain_multipage() {
        let path = fixtures_dir().join("parquet-plain-multipage.parquet");
        let (values, nulls) = read_string_column(&path, "text").unwrap();
        assert_eq!(values.len(), 24);
        assert_eq!(nulls, 0);
        assert_eq!(values[0], format!("doc 000 {}", "x".repeat(250)));
        assert_eq!(values[23], format!("doc 023 {}", "x".repeat(250)));
    }

    #[test]
    fn rejects_zstd_with_actionable_message() {
        let path = fixtures_dir().join("parquet-zstd.parquet");
        let err = read_string_column(&path, "text").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("ZSTD"), "error must name ZSTD: {msg}");
        assert!(msg.contains("snappy"), "error must suggest snappy: {msg}");
    }

    #[test]
    fn rejects_corrupted_parquet_without_panicking() {
        let path = fixtures_dir().join("parquet-snappy-dict.parquet");
        let valid = std::fs::read(&path).unwrap();

        // Truncated
        assert!(
            read_string_column_bytes(&valid[..valid.len() - 20], "trunc.parquet", "text").is_err()
        );

        // Bad head magic
        let mut bad_head = valid.clone();
        bad_head[0..4].copy_from_slice(&[0, 0, 0, 0]);
        assert!(read_string_column_bytes(&bad_head, "bad-head.parquet", "text").is_err());

        // Absurd footer length
        let mut bad_footer = valid.clone();
        let n = bad_footer.len();
        bad_footer[n - 8..n - 4].copy_from_slice(&[0xff, 0xff, 0xff, 0x7f]);
        assert!(read_string_column_bytes(&bad_footer, "bad-footer.parquet", "text").is_err());

        // Missing column
        assert!(matches!(
            read_string_column(&path, "nonexistent"),
            Err(ParquetError::ColumnNotFound { .. })
        ));
    }

    #[test]
    fn adversarial_thrift_rle_snappy_and_parquet_fuzz_never_panics() {
        use crate::fim::SplitMix64;

        // 1. Deeply nested Thrift structs must hit depth limit instead of stack overflow.
        let deep_structs = vec![0x1c; 512];
        let mut r = ThriftCompactReader::new(&deep_structs, 0);
        assert!(r.skip_struct().is_err());

        // 2. Thrift map claiming i32::MAX entries with BOOL_TRUE/BOOL_TRUE must fail fast (no CPU hang).
        let huge_bool_map = [0xff, 0xff, 0xff, 0xff, 0x07, 0x11];
        let mut r = ThriftCompactReader::new(&huge_bool_map, 0);
        assert!(r.skip_map().is_err());

        // 3. Thrift 10-byte overflowing varint.
        let overflow_varint = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02];
        let mut r = ThriftCompactReader::new(&overflow_varint, 0);
        assert!(r.read_varint().is_err());

        // 4. RLE decoder must reject absurd value counts without OOM.
        assert!(decode_rle_hybrid(&[], i32::MAX as usize, 0).is_err());
        assert!(decode_rle_hybrid(&[0x00, 0x00], i32::MAX as usize, 1).is_err());
        assert!(decode_rle_hybrid(&[0x00], 4, 33).is_err());

        // 5. Snappy decoder rejects huge preambles, 32-bit overflow varints, bad backrefs, and overruns.
        assert!(snappy::decompress(&[0xff, 0xff, 0xff, 0xff, 0x0f]).is_err());
        assert!(snappy::decompress(&[0xff, 0xff, 0xff, 0xff, 0x10]).is_err());
        // Preamble=4, literal 1 byte 'A', COPY_1B with offset 0 (invalid)
        assert!(snappy::decompress(&[0x04, 0x00, b'A', 0x01, 0x00]).is_err());
        // Preamble=4, literal 1 byte 'A', COPY_1B with offset 2 > out.len() (invalid)
        assert!(snappy::decompress(&[0x04, 0x00, b'A', 0x01, 0x02]).is_err());
        // Preamble=2, literal 1 byte 'A', COPY_1B length 4 exceeds preamble 2
        assert!(snappy::decompress(&[0x02, 0x00, b'A', 0x01, 0x01]).is_err());

        // 6. Encrypted footer (PARE) and <12-byte inputs.
        assert!(read_string_column_bytes(b"PAR1xxxx", "short.parquet", "text").is_err());
        assert!(read_string_column_bytes(b"PAR1xxxxPARE", "enc.parquet", "text").is_err());

        // 7. Randomized mutation fuzz over real fixtures + random PAR1-wrapped blobs: never panics.
        let snappy_valid =
            std::fs::read(fixtures_dir().join("parquet-snappy-dict.parquet")).unwrap();
        let plain_valid =
            std::fs::read(fixtures_dir().join("parquet-plain-multipage.parquet")).unwrap();
        let mut rng = SplitMix64::new(0xFA22_BEEF);
        for i in 0..300 {
            let base = if i % 2 == 0 {
                &snappy_valid
            } else {
                &plain_valid
            };
            let mut buf = base.clone();
            let mutations = (rng.next_bounded(6) + 1) as usize;
            for _ in 0..mutations {
                let idx = rng.next_bounded(buf.len() as u64) as usize;
                buf[idx] ^= (rng.next_bounded(255) + 1) as u8;
            }
            let _ = read_string_column_bytes(&buf, "fuzz.parquet", "text");

            // Random blob wrapped in PAR1 ... <footer_len> PAR1
            let body_len = (rng.next_bounded(128) + 1) as usize;
            let mut rand_pq = Vec::with_capacity(body_len + 12);
            rand_pq.extend_from_slice(b"PAR1");
            for _ in 0..body_len {
                rand_pq.push(rng.next_u64() as u8);
            }
            let flen = (rng.next_bounded((body_len + 1) as u64)) as u32;
            rand_pq.extend_from_slice(&flen.to_le_bytes());
            rand_pq.extend_from_slice(b"PAR1");
            let _ = read_string_column_bytes(&rand_pq, "rand.parquet", "text");
        }
    }
}
