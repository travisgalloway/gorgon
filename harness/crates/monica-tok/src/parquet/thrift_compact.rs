//! Minimal Thrift Compact Protocol reader over an in-memory byte slice.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ThriftError {
    #[error("truncated Thrift compact data: {0}")]
    Truncated(String),
    #[error("malformed Thrift compact data: {0}")]
    Malformed(String),
}

pub mod thrift_type {
    pub const BOOL_TRUE: u8 = 1;
    pub const BOOL_FALSE: u8 = 2;
    pub const I8: u8 = 3;
    pub const I16: u8 = 4;
    pub const I32: u8 = 5;
    pub const I64: u8 = 6;
    pub const DOUBLE: u8 = 7;
    pub const BINARY: u8 = 8;
    pub const LIST: u8 = 9;
    pub const SET: u8 = 10;
    pub const MAP: u8 = 11;
    pub const STRUCT: u8 = 12;
}

#[derive(Debug, Clone, Copy)]
pub struct ThriftFieldHeader {
    pub id: i16,
    pub field_type: u8,
}

pub struct ThriftCompactReader<'a> {
    bytes: &'a [u8],
    pub pos: usize,
    depth: usize,
}

impl<'a> ThriftCompactReader<'a> {
    const MAX_DEPTH: usize = 64;

    pub fn new(bytes: &'a [u8], start: usize) -> Self {
        Self {
            bytes,
            pos: start,
            depth: 0,
        }
    }

    pub fn read_byte(&mut self) -> Result<u8, ThriftError> {
        if self.pos >= self.bytes.len() {
            return Err(ThriftError::Truncated(format!(
                "byte at offset {}",
                self.pos
            )));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    pub fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ThriftError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ThriftError::Malformed(format!("length overflow {n}")))?;
        if end > self.bytes.len() {
            return Err(ThriftError::Truncated(format!(
                "{n} bytes at offset {} (have {})",
                self.pos,
                self.bytes.len().saturating_sub(self.pos)
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_varint(&mut self) -> Result<u64, ThriftError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let b = self.read_byte()?;
            if shift == 63 && b > 1 {
                return Err(ThriftError::Malformed("varint exceeds 64 bits".to_string()));
            }
            result |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(ThriftError::Malformed(
            "varint exceeds 10 bytes".to_string(),
        ))
    }

    pub fn read_zigzag32(&mut self) -> Result<i32, ThriftError> {
        let n = self.read_varint()?;
        if n > u64::from(u32::MAX) {
            return Err(ThriftError::Malformed("zigzag32 overflow".to_string()));
        }
        let u = n as u32;
        Ok(((u >> 1) ^ 0u32.wrapping_sub(u & 1)) as i32)
    }

    pub fn read_zigzag64(&mut self) -> Result<i64, ThriftError> {
        let n = self.read_varint()?;
        Ok(((n >> 1) ^ 0u64.wrapping_sub(n & 1)) as i64)
    }

    pub fn read_binary(&mut self) -> Result<&'a [u8], ThriftError> {
        let n = self.read_varint()?;
        if n > i32::MAX as u64 {
            return Err(ThriftError::Malformed(
                "binary length too large".to_string(),
            ));
        }
        self.read_bytes(n as usize)
    }

    pub fn read_string(&mut self) -> Result<String, ThriftError> {
        let bytes = self.read_binary()?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn read_field_begin(
        &mut self,
        last_field_id: &mut i16,
    ) -> Result<Option<ThriftFieldHeader>, ThriftError> {
        let header = self.read_byte()?;
        if header == 0x00 {
            return Ok(None);
        }
        let delta = (header & 0xf0) >> 4;
        let field_type = header & 0x0f;
        let id = if delta == 0 {
            self.read_zigzag32()? as i16
        } else {
            last_field_id.wrapping_add(i16::from(delta))
        };
        *last_field_id = id;
        Ok(Some(ThriftFieldHeader { id, field_type }))
    }

    pub fn read_list_header(&mut self) -> Result<(usize, u8), ThriftError> {
        let header = self.read_byte()?;
        let mut size = usize::from((header & 0xf0) >> 4);
        let elem_type = header & 0x0f;
        if size == 15 {
            let n = self.read_varint()?;
            if n > i32::MAX as u64 {
                return Err(ThriftError::Malformed("list size too large".to_string()));
            }
            size = n as usize;
        }
        if size > self.bytes.len().saturating_sub(self.pos) {
            return Err(ThriftError::Truncated(format!(
                "list size {size} exceeds remaining {} bytes",
                self.bytes.len().saturating_sub(self.pos)
            )));
        }
        Ok((size, elem_type))
    }

    pub fn read_int_element(&mut self, elem_type: u8) -> Result<i64, ThriftError> {
        match elem_type {
            thrift_type::I8 => Ok(i64::from(self.read_byte()? as i8)),
            thrift_type::I16 | thrift_type::I32 => Ok(i64::from(self.read_zigzag32()?)),
            thrift_type::I64 => self.read_zigzag64(),
            other => Err(ThriftError::Malformed(format!(
                "expected an integer list element, got type {other}"
            ))),
        }
    }

    pub fn skip(&mut self, field_type: u8) -> Result<(), ThriftError> {
        match field_type {
            thrift_type::BOOL_TRUE | thrift_type::BOOL_FALSE => Ok(()),
            thrift_type::I8 => {
                let _ = self.read_byte()?;
                Ok(())
            }
            thrift_type::I16 | thrift_type::I32 | thrift_type::I64 => {
                let _ = self.read_varint()?;
                Ok(())
            }
            thrift_type::DOUBLE => {
                let _ = self.read_bytes(8)?;
                Ok(())
            }
            thrift_type::BINARY => {
                let _ = self.read_binary()?;
                Ok(())
            }
            thrift_type::LIST | thrift_type::SET => self.skip_list(),
            thrift_type::MAP => self.skip_map(),
            thrift_type::STRUCT => self.skip_struct(),
            other => Err(ThriftError::Malformed(format!(
                "unknown Thrift compact type code {other}"
            ))),
        }
    }

    fn skip_container_elem(&mut self, elem_type: u8) -> Result<(), ThriftError> {
        if elem_type == thrift_type::BOOL_TRUE || elem_type == thrift_type::BOOL_FALSE {
            let _ = self.read_byte()?;
            Ok(())
        } else {
            self.skip(elem_type)
        }
    }

    pub fn skip_struct(&mut self) -> Result<(), ThriftError> {
        if self.depth >= Self::MAX_DEPTH {
            return Err(ThriftError::Malformed(
                "Thrift nesting depth limit exceeded".to_string(),
            ));
        }
        self.depth += 1;
        let res = (|| {
            let mut last_field_id: i16 = 0;
            while let Some(fh) = self.read_field_begin(&mut last_field_id)? {
                self.skip(fh.field_type)?;
            }
            Ok(())
        })();
        self.depth -= 1;
        res
    }

    pub fn skip_list(&mut self) -> Result<(), ThriftError> {
        if self.depth >= Self::MAX_DEPTH {
            return Err(ThriftError::Malformed(
                "Thrift nesting depth limit exceeded".to_string(),
            ));
        }
        self.depth += 1;
        let res = (|| {
            let (size, elem_type) = self.read_list_header()?;
            for _ in 0..size {
                self.skip_container_elem(elem_type)?;
            }
            Ok(())
        })();
        self.depth -= 1;
        res
    }

    pub fn skip_map(&mut self) -> Result<(), ThriftError> {
        if self.depth >= Self::MAX_DEPTH {
            return Err(ThriftError::Malformed(
                "Thrift nesting depth limit exceeded".to_string(),
            ));
        }
        self.depth += 1;
        let res = (|| {
            let n = self.read_varint()?;
            if n > i32::MAX as u64 {
                return Err(ThriftError::Malformed("map size too large".to_string()));
            }
            let size = n as usize;
            if size == 0 {
                return Ok(());
            }
            let types = self.read_byte()?;
            let remaining = self.bytes.len().saturating_sub(self.pos);
            if size > remaining / 2 {
                return Err(ThriftError::Truncated(format!(
                    "map size {size} exceeds remaining {remaining} bytes"
                )));
            }
            let key_type = (types & 0xf0) >> 4;
            let val_type = types & 0x0f;
            for _ in 0..size {
                self.skip_container_elem(key_type)?;
                self.skip_container_elem(val_type)?;
            }
            Ok(())
        })();
        self.depth -= 1;
        res
    }
}
