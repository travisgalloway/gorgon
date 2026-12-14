//! Incremental Server-Sent Events (SSE) byte-chunk decoder.
//!
//! Handles LF (`\n`) and CRLF (`\r\n`) delimiters, arbitrary chunk splits across line or
//! multi-byte UTF-8 boundaries, comment lines (`: ...`), `event:` / `id:` fields, and
//! multi-line `data:` concatenation.

use crate::error::ClientError;

/// A single decoded SSE event frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    /// Optional `event:` field value.
    pub event: Option<String>,
    /// Concatenated `data:` lines joined with `\n`.
    pub data: String,
    /// Optional `id:` field value.
    pub id: Option<String>,
}

/// Default maximum byte size for a single SSE line or accumulated frame data (4 MiB).
pub const DEFAULT_MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Streaming incremental SSE parser operating on raw byte chunks.
#[derive(Debug)]
pub struct SseDecoder {
    raw_buf: Vec<u8>,
    skip_next_lf: bool,
    started: bool,
    current_event: Option<String>,
    current_id: Option<String>,
    current_data: Vec<String>,
    current_data_bytes: usize,
    max_frame_bytes: usize,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SseDecoder {
    /// Creates a new empty SSE decoder with the default [`DEFAULT_MAX_FRAME_BYTES`] cap.
    pub fn new() -> Self {
        Self::with_max_frame_bytes(DEFAULT_MAX_FRAME_BYTES)
    }

    /// Creates a new empty SSE decoder with a custom maximum line/frame byte cap.
    pub fn with_max_frame_bytes(max_bytes: usize) -> Self {
        Self {
            raw_buf: Vec::new(),
            skip_next_lf: false,
            started: false,
            current_event: None,
            current_id: None,
            current_data: Vec::new(),
            current_data_bytes: 0,
            max_frame_bytes: max_bytes,
        }
    }

    /// Feeds a raw byte chunk into the decoder and returns all complete frames decoded so far.
    ///
    /// Supports LF (`\n`), CRLF (`\r\n`), and CR-only (`\r`) line endings per the WHATWG SSE
    /// specification, including arbitrary splits across `\r`/`\n` and multi-byte UTF-8 boundaries.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, ClientError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        self.raw_buf.extend_from_slice(chunk);
        let mut frames = Vec::new();

        loop {
            if self.skip_next_lf {
                if self.raw_buf.is_empty() {
                    break;
                }
                self.skip_next_lf = false;
                if self.raw_buf[0] == b'\n' {
                    self.raw_buf.drain(..1);
                    continue;
                }
            }

            let Some(eol_pos) = self.raw_buf.iter().position(|&b| b == b'\n' || b == b'\r') else {
                if self.raw_buf.len() > self.max_frame_bytes {
                    self.raw_buf.clear();
                    return Err(ClientError::SseProtocol(format!(
                        "SSE line exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    )));
                }
                break;
            };
            if eol_pos > self.max_frame_bytes {
                self.raw_buf.clear();
                return Err(ClientError::SseProtocol(format!(
                    "SSE line exceeded maximum size of {} bytes",
                    self.max_frame_bytes
                )));
            }
            let delim = self.raw_buf[eol_pos];
            let line_bytes: Vec<u8> = self.raw_buf.drain(..eol_pos).collect();
            // Consume the delimiter byte (`\n` or `\r`).
            self.raw_buf.drain(..1);
            if delim == b'\r' {
                if self.raw_buf.first() == Some(&b'\n') {
                    self.raw_buf.drain(..1);
                } else {
                    self.skip_next_lf = true;
                }
            }

            let line = self.decode_line(line_bytes)?;
            if let Some(frame) = self.process_line(&line)? {
                frames.push(frame);
            }
        }

        Ok(frames)
    }

    /// Finalizes the stream, flushing any trailing buffered line or pending frame.
    pub fn finish(&mut self) -> Result<Vec<SseFrame>, ClientError> {
        let mut frames = Vec::new();
        self.skip_next_lf = false;

        if !self.raw_buf.is_empty() {
            let trailing = std::mem::take(&mut self.raw_buf);
            let line = self.decode_line(trailing)?;
            if let Some(frame) = self.process_line(&line)? {
                frames.push(frame);
            }
        }

        if let Some(frame) = self.dispatch_pending() {
            frames.push(frame);
        }

        Ok(frames)
    }

    fn decode_line(&mut self, bytes: Vec<u8>) -> Result<String, ClientError> {
        let mut line = String::from_utf8(bytes)
            .map_err(|err| ClientError::SseProtocol(format!("invalid UTF-8 in SSE line: {err}")))?;
        if !self.started {
            self.started = true;
            if let Some(stripped) = line.strip_prefix('\u{FEFF}') {
                line = stripped.to_string();
            }
        }
        Ok(line)
    }

    fn process_line(&mut self, line: &str) -> Result<Option<SseFrame>, ClientError> {
        if line.is_empty() {
            return Ok(self.dispatch_pending());
        }
        if line.starts_with(':') {
            // Comment / keep-alive line; ignored per SSE specification.
            return Ok(None);
        }

        let (field, raw_value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };

        match field {
            "event" => self.current_event = Some(raw_value.to_string()),
            "data" => {
                let added = raw_value.len() + usize::from(!self.current_data.is_empty());
                self.current_data_bytes = self.current_data_bytes.saturating_add(added);
                if self.current_data_bytes > self.max_frame_bytes {
                    self.current_data.clear();
                    self.current_data_bytes = 0;
                    self.current_event = None;
                    self.current_id = None;
                    return Err(ClientError::SseProtocol(format!(
                        "SSE frame data exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    )));
                }
                self.current_data.push(raw_value.to_string());
            }
            "id" => self.current_id = Some(raw_value.to_string()),
            _ => {}
        }
        Ok(None)
    }

    fn dispatch_pending(&mut self) -> Option<SseFrame> {
        if self.current_data.is_empty() && self.current_event.is_none() {
            self.current_id = None;
            self.current_data_bytes = 0;
            return None;
        }
        let frame = SseFrame {
            event: self.current_event.take(),
            data: self.current_data.join("\n"),
            id: self.current_id.take(),
        };
        self.current_data.clear();
        self.current_data_bytes = 0;
        Some(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_split_chunks_crlf_comments_and_multiline_data() {
        let mut dec = SseDecoder::new();
        let stream = concat!(
            ": keep-alive\r\n",
            "event: token\r\n",
            "data: {\"text\":\"héllo\"}\r\n",
            "\r\n",
            "event: multi\n",
            "data: line1\n",
            "data: line2\n",
            "\n"
        );

        // Feed 1 byte at a time to stress-test multi-byte UTF-8 and CRLF splits.
        let mut frames = Vec::new();
        for b in stream.as_bytes() {
            frames.extend(dec.push(&[*b]).unwrap());
        }
        frames.extend(dec.finish().unwrap());

        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].event.as_deref(), Some("token"));
        assert_eq!(frames[0].data, r#"{"text":"héllo"}"#);
        assert_eq!(frames[1].event.as_deref(), Some("multi"));
        assert_eq!(frames[1].data, "line1\nline2");
    }

    #[test]
    fn finish_flushes_frame_without_trailing_blank_line() {
        let mut dec = SseDecoder::new();
        assert!(dec.push(b"event: done\ndata: ok").unwrap().is_empty());
        let tail = dec.finish().unwrap();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].event.as_deref(), Some("done"));
        assert_eq!(tail[0].data, "ok");
    }

    #[test]
    fn decodes_cr_only_mixed_endings_bom_and_arbitrary_chunking_invariant() {
        let payload = concat!(
            "\u{FEFF}",
            ": comment with cr\r",
            "event: token\r",
            "id: 1\r",
            "data: {\"text\":\"🦀日本語\"}\r",
            "\r",
            "event: token\r\n",
            "data: part1\r\n",
            "data: part2\n",
            "\r\n",
            "event: done\n",
            "data: {\"finish_reason\":\"eos\"}\n\n"
        );
        let bytes = payload.as_bytes();

        // Reference decode (single chunk).
        let mut ref_dec = SseDecoder::new();
        let mut expected = ref_dec.push(bytes).unwrap();
        expected.extend(ref_dec.finish().unwrap());
        assert_eq!(expected.len(), 3);
        assert_eq!(expected[0].event.as_deref(), Some("token"));
        assert_eq!(expected[0].id.as_deref(), Some("1"));
        assert_eq!(expected[0].data, r#"{"text":"🦀日本語"}"#);
        assert_eq!(expected[1].data, "part1\npart2");
        assert_eq!(expected[2].event.as_deref(), Some("done"));

        // Fixed stride splits: 1, 2, 3, 5, 7 bytes (splits multi-byte UTF-8 and \r|\n).
        for step in [1usize, 2, 3, 5, 7] {
            let mut dec = SseDecoder::new();
            let mut got = Vec::new();
            for chunk in bytes.chunks(step) {
                got.extend(dec.push(chunk).unwrap());
            }
            got.extend(dec.finish().unwrap());
            assert_eq!(got, expected, "mismatch for fixed chunk size {step}");
        }

        // Deterministic PRNG arbitrary chunking across 50 schedules.
        let mut seed: u64 = 0x5EED_CAFE_1234_5678;
        for trial in 0..50 {
            let mut dec = SseDecoder::new();
            let mut got = Vec::new();
            let mut idx = 0;
            while idx < bytes.len() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let len = ((seed >> 33) as usize % 9) + 1;
                let end = (idx + len).min(bytes.len());
                got.extend(dec.push(&bytes[idx..end]).unwrap());
                idx = end;
            }
            got.extend(dec.finish().unwrap());
            assert_eq!(got, expected, "mismatch on random chunk trial {trial}");
        }
    }

    #[test]
    fn enforces_max_frame_bytes_for_raw_line_and_accumulated_data() {
        // Unterminated line exceeding cap fails cleanly.
        let mut dec = SseDecoder::with_max_frame_bytes(32);
        assert!(matches!(
            dec.push(&[b'a'; 33]),
            Err(ClientError::SseProtocol(msg)) if msg.contains("maximum size")
        ));

        // Terminated single line exceeding cap fails cleanly.
        let mut dec2 = SseDecoder::with_max_frame_bytes(16);
        assert!(matches!(
            dec2.push(b"data: 0123456789abcdef\n\n"),
            Err(ClientError::SseProtocol(msg)) if msg.contains("maximum size")
        ));

        // Multiple short `data:` lines whose combined payload exceeds cap fails cleanly.
        let mut dec3 = SseDecoder::with_max_frame_bytes(20);
        dec3.push(b"data: 0123456789\n").unwrap();
        assert!(matches!(
            dec3.push(b"data: 0123456789\n"),
            Err(ClientError::SseProtocol(msg)) if msg.contains("maximum size")
        ));

        // Multiple small complete frames in one chunk larger than the cap succeed.
        let mut dec4 = SseDecoder::with_max_frame_bytes(24);
        let batch = b"data: one\n\ndata: two\n\ndata: three\n\n";
        let frames = dec4.push(batch).unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[2].data, "three");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_sse_decoder_bounded_bytes_no_panic() {
        // Representative 8-byte ASCII alphabet covering LF, CR, CRLF splits, comments (`:`),
        // field separators, leading spaces, and payload bytes without UTF-8 multi-byte blowup.
        const ALPHABET: [u8; 8] = [b'\n', b'\r', b':', b' ', b'd', b'a', b't', b'x'];
        let max_bytes: usize = kani::any();
        kani::assume((1..=3).contains(&max_bytes));
        let mut dec = SseDecoder::with_max_frame_bytes(max_bytes);

        let idx1: [u8; 2] = kani::any();
        let l1: usize = kani::any();
        kani::assume(l1 <= idx1.len());
        let c1 = [
            ALPHABET[(idx1[0] & 0x07) as usize],
            ALPHABET[(idx1[1] & 0x07) as usize],
        ];

        let idx2: [u8; 2] = kani::any();
        let l2: usize = kani::any();
        kani::assume(l2 <= idx2.len());
        let c2 = [
            ALPHABET[(idx2[0] & 0x07) as usize],
            ALPHABET[(idx2[1] & 0x07) as usize],
        ];

        if let Ok(frames) = dec.push(&c1[..l1]) {
            for frame in &frames {
                assert!(frame.data.len() <= max_bytes);
            }
            if let Ok(frames2) = dec.push(&c2[..l2]) {
                for frame in &frames2 {
                    assert!(frame.data.len() <= max_bytes);
                }
                if let Ok(tail) = dec.finish() {
                    for frame in &tail {
                        assert!(frame.data.len() <= max_bytes);
                    }
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_sse_decoder_rejects_oversized_line() {
        let max_bytes: usize = kani::any();
        kani::assume((1..=3).contains(&max_bytes));
        let buf: [u8; 4] = kani::any();
        for (i, &b) in buf.iter().enumerate() {
            if i <= max_bytes {
                kani::assume(b < 128 && b != b'\n' && b != b'\r');
            }
        }

        let mut dec = SseDecoder::with_max_frame_bytes(max_bytes);
        let res = dec.push(&buf[..=max_bytes]);
        assert!(matches!(res, Err(ClientError::SseProtocol(_))));
        assert!(dec.raw_buf.is_empty());
    }
}
