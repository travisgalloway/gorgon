//! Parquet `FileMetaData` and `PageHeader` Thrift decoders.

use super::thrift_compact::{thrift_type, ThriftCompactReader, ThriftError};

pub mod physical_type {
    pub const BOOLEAN: i32 = 0;
    pub const INT32: i32 = 1;
    pub const INT64: i32 = 2;
    pub const INT96: i32 = 3;
    pub const FLOAT: i32 = 4;
    pub const DOUBLE: i32 = 5;
    pub const BYTE_ARRAY: i32 = 6;
    pub const FIXED_LEN_BYTE_ARRAY: i32 = 7;

    pub fn name(v: i32) -> String {
        match v {
            BOOLEAN => "BOOLEAN".to_string(),
            INT32 => "INT32".to_string(),
            INT64 => "INT64".to_string(),
            INT96 => "INT96".to_string(),
            FLOAT => "FLOAT".to_string(),
            DOUBLE => "DOUBLE".to_string(),
            BYTE_ARRAY => "BYTE_ARRAY".to_string(),
            FIXED_LEN_BYTE_ARRAY => "FIXED_LEN_BYTE_ARRAY".to_string(),
            other => format!("TYPE({other})"),
        }
    }
}

pub mod repetition_type {
    pub const REQUIRED: i32 = 0;
    pub const OPTIONAL: i32 = 1;
    pub const REPEATED: i32 = 2;
}

pub mod page_type {
    pub const DATA_PAGE: i32 = 0;
    pub const INDEX_PAGE: i32 = 1;
    pub const DICTIONARY_PAGE: i32 = 2;
    pub const DATA_PAGE_V2: i32 = 3;

    pub fn name(v: i32) -> String {
        match v {
            DATA_PAGE => "DATA_PAGE".to_string(),
            INDEX_PAGE => "INDEX_PAGE".to_string(),
            DICTIONARY_PAGE => "DICTIONARY_PAGE".to_string(),
            DATA_PAGE_V2 => "DATA_PAGE_V2".to_string(),
            other => format!("PAGE_TYPE({other})"),
        }
    }
}

pub mod encoding {
    pub const PLAIN: i32 = 0;
    pub const PLAIN_DICTIONARY: i32 = 2;
    pub const RLE: i32 = 3;
    pub const BIT_PACKED: i32 = 4;
    pub const DELTA_BINARY_PACKED: i32 = 5;
    pub const DELTA_LENGTH_BYTE_ARRAY: i32 = 6;
    pub const DELTA_BYTE_ARRAY: i32 = 7;
    pub const RLE_DICTIONARY: i32 = 8;
    pub const BYTE_STREAM_SPLIT: i32 = 9;

    pub fn name(v: i32) -> String {
        match v {
            PLAIN => "PLAIN".to_string(),
            PLAIN_DICTIONARY => "PLAIN_DICTIONARY".to_string(),
            RLE => "RLE".to_string(),
            BIT_PACKED => "BIT_PACKED".to_string(),
            DELTA_BINARY_PACKED => "DELTA_BINARY_PACKED".to_string(),
            DELTA_LENGTH_BYTE_ARRAY => "DELTA_LENGTH_BYTE_ARRAY".to_string(),
            DELTA_BYTE_ARRAY => "DELTA_BYTE_ARRAY".to_string(),
            RLE_DICTIONARY => "RLE_DICTIONARY".to_string(),
            BYTE_STREAM_SPLIT => "BYTE_STREAM_SPLIT".to_string(),
            other => format!("ENCODING({other})"),
        }
    }
}

pub mod codec {
    pub const UNCOMPRESSED: i32 = 0;
    pub const SNAPPY: i32 = 1;
    pub const GZIP: i32 = 2;
    pub const LZO: i32 = 3;
    pub const BROTLI: i32 = 4;
    pub const LZ4: i32 = 5;
    pub const ZSTD: i32 = 6;
    pub const LZ4_RAW: i32 = 7;

    pub fn name(v: i32) -> String {
        match v {
            UNCOMPRESSED => "UNCOMPRESSED".to_string(),
            SNAPPY => "SNAPPY".to_string(),
            GZIP => "GZIP".to_string(),
            LZO => "LZO".to_string(),
            BROTLI => "BROTLI".to_string(),
            LZ4 => "LZ4".to_string(),
            ZSTD => "ZSTD".to_string(),
            LZ4_RAW => "LZ4_RAW".to_string(),
            other => format!("CODEC({other})"),
        }
    }
}

#[derive(Debug, Default)]
pub struct ParquetSchemaElement {
    pub physical_type: Option<i32>,
    pub repetition_type: Option<i32>,
    pub name: String,
    pub num_children: i32,
}

#[derive(Debug, Default)]
pub struct ParquetColumnMetaData {
    pub physical_type: i32,
    pub encodings: Vec<i32>,
    pub path_in_schema: Vec<String>,
    pub codec: i32,
    pub num_values: i64,
    pub total_compressed_size: i64,
    pub data_page_offset: i64,
    pub dictionary_page_offset: i64,
}

#[derive(Debug, Default)]
pub struct ParquetColumnChunk {
    pub file_path: Option<String>,
    pub file_offset: i64,
    pub meta_data: Option<ParquetColumnMetaData>,
}

#[derive(Debug, Default)]
pub struct ParquetRowGroup {
    pub columns: Vec<ParquetColumnChunk>,
    pub num_rows: i64,
}

#[derive(Debug, Default)]
pub struct ParquetFileMetaData {
    pub version: i32,
    pub schema: Vec<ParquetSchemaElement>,
    pub num_rows: i64,
    pub row_groups: Vec<ParquetRowGroup>,
}

#[derive(Debug, Default)]
pub struct ParquetDataPageHeader {
    pub num_values: i32,
    pub encoding: i32,
    pub definition_level_encoding: i32,
    pub repetition_level_encoding: i32,
}

#[derive(Debug, Default)]
pub struct ParquetDictionaryPageHeader {
    pub num_values: i32,
    pub encoding: i32,
    pub is_sorted: bool,
}

#[derive(Debug, Default)]
pub struct ParquetPageHeader {
    pub page_type: i32,
    pub uncompressed_page_size: i32,
    pub compressed_page_size: i32,
    pub data_page_header: Option<ParquetDataPageHeader>,
    pub dictionary_page_header: Option<ParquetDictionaryPageHeader>,
}

pub fn decode_file_metadata(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetFileMetaData, ThriftError> {
    let mut out = ParquetFileMetaData::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.version = r.read_zigzag32()?,
            2 => {
                let (size, elem_type) = r.read_list_header()?;
                if elem_type != thrift_type::STRUCT {
                    return Err(ThriftError::Malformed(
                        "FileMetaData.schema: expected struct elements".to_string(),
                    ));
                }
                let mut schema = Vec::with_capacity(size.min(4096));
                for _ in 0..size {
                    schema.push(decode_schema_element(r)?);
                }
                out.schema = schema;
            }
            3 => out.num_rows = r.read_zigzag64()?,
            4 => {
                let (size, elem_type) = r.read_list_header()?;
                if elem_type != thrift_type::STRUCT {
                    return Err(ThriftError::Malformed(
                        "FileMetaData.row_groups: expected struct elements".to_string(),
                    ));
                }
                let mut rgs = Vec::with_capacity(size.min(4096));
                for _ in 0..size {
                    rgs.push(decode_row_group(r)?);
                }
                out.row_groups = rgs;
            }
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_schema_element(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetSchemaElement, ThriftError> {
    let mut out = ParquetSchemaElement::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.physical_type = Some(r.read_zigzag32()?),
            3 => out.repetition_type = Some(r.read_zigzag32()?),
            4 => out.name = r.read_string()?,
            5 => out.num_children = r.read_zigzag32()?,
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_row_group(r: &mut ThriftCompactReader<'_>) -> Result<ParquetRowGroup, ThriftError> {
    let mut out = ParquetRowGroup::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => {
                let (size, elem_type) = r.read_list_header()?;
                if elem_type != thrift_type::STRUCT {
                    return Err(ThriftError::Malformed(
                        "RowGroup.columns: expected struct elements".to_string(),
                    ));
                }
                let mut cols = Vec::with_capacity(size.min(4096));
                for _ in 0..size {
                    cols.push(decode_column_chunk(r)?);
                }
                out.columns = cols;
            }
            3 => out.num_rows = r.read_zigzag64()?,
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_column_chunk(r: &mut ThriftCompactReader<'_>) -> Result<ParquetColumnChunk, ThriftError> {
    let mut out = ParquetColumnChunk::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.file_path = Some(r.read_string()?),
            2 => out.file_offset = r.read_zigzag64()?,
            3 => out.meta_data = Some(decode_column_metadata(r)?),
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_column_metadata(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetColumnMetaData, ThriftError> {
    let mut out = ParquetColumnMetaData::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.physical_type = r.read_zigzag32()?,
            2 => {
                let (size, elem_type) = r.read_list_header()?;
                let mut encs = Vec::with_capacity(size.min(256));
                for _ in 0..size {
                    encs.push(r.read_int_element(elem_type)? as i32);
                }
                out.encodings = encs;
            }
            3 => {
                let (size, elem_type) = r.read_list_header()?;
                if elem_type != thrift_type::BINARY {
                    return Err(ThriftError::Malformed(
                        "ColumnMetaData.path_in_schema: expected binary elements".to_string(),
                    ));
                }
                let mut path = Vec::with_capacity(size.min(256));
                for _ in 0..size {
                    path.push(r.read_string()?);
                }
                out.path_in_schema = path;
            }
            4 => out.codec = r.read_zigzag32()?,
            5 => out.num_values = r.read_zigzag64()?,
            7 => out.total_compressed_size = r.read_zigzag64()?,
            9 => out.data_page_offset = r.read_zigzag64()?,
            11 => out.dictionary_page_offset = r.read_zigzag64()?,
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

pub fn decode_page_header(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetPageHeader, ThriftError> {
    let mut out = ParquetPageHeader::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.page_type = r.read_zigzag32()?,
            2 => out.uncompressed_page_size = r.read_zigzag32()?,
            3 => out.compressed_page_size = r.read_zigzag32()?,
            5 => out.data_page_header = Some(decode_data_page_header(r)?),
            7 => out.dictionary_page_header = Some(decode_dictionary_page_header(r)?),
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_data_page_header(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetDataPageHeader, ThriftError> {
    let mut out = ParquetDataPageHeader::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.num_values = r.read_zigzag32()?,
            2 => out.encoding = r.read_zigzag32()?,
            3 => out.definition_level_encoding = r.read_zigzag32()?,
            4 => out.repetition_level_encoding = r.read_zigzag32()?,
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}

fn decode_dictionary_page_header(
    r: &mut ThriftCompactReader<'_>,
) -> Result<ParquetDictionaryPageHeader, ThriftError> {
    let mut out = ParquetDictionaryPageHeader::default();
    let mut last_field_id: i16 = 0;
    while let Some(fh) = r.read_field_begin(&mut last_field_id)? {
        match fh.id {
            1 => out.num_values = r.read_zigzag32()?,
            2 => out.encoding = r.read_zigzag32()?,
            3 => out.is_sorted = fh.field_type == thrift_type::BOOL_TRUE,
            _ => r.skip(fh.field_type)?,
        }
    }
    Ok(out)
}
