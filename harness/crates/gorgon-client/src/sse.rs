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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NextLineStep {
    NeedMore {
        consumed: usize,
        next_skip_lf: bool,
    },
    Line {
        start: usize,
        end: usize,
        consumed: usize,
        next_skip_lf: bool,
    },
    LineTooLong,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SseFieldKind {
    Blank,
    Comment,
    Event,
    Data,
    Id,
    Other,
}

/// Scans `raw_buf` for the next complete SSE line (LF, CRLF, or CR-only) while enforcing
/// `max_frame_bytes` on both terminated and unterminated lines.
fn scan_next_sse_line(raw_buf: &[u8], skip_next_lf: bool, max_frame_bytes: usize) -> NextLineStep {
    if raw_buf.is_empty() {
        return NextLineStep::NeedMore {
            consumed: 0,
            next_skip_lf: skip_next_lf,
        };
    }

    let start = usize::from(skip_next_lf && raw_buf[0] == b'\n');
    let mut i = start;
    while i < raw_buf.len() {
        let b = raw_buf[i];
        if b == b'\n' || b == b'\r' {
            let line_len = i - start;
            if line_len > max_frame_bytes {
                return NextLineStep::LineTooLong;
            }
            let (consumed, next_skip_lf) = if b == b'\r' {
                if i + 1 < raw_buf.len() && raw_buf[i + 1] == b'\n' {
                    (i + 2, false)
                } else {
                    (i + 1, i + 1 == raw_buf.len())
                }
            } else {
                (i + 1, false)
            };
            return NextLineStep::Line {
                start,
                end: i,
                consumed,
                next_skip_lf,
            };
        }
        i += 1;
    }

    if raw_buf.len() - start > max_frame_bytes {
        return NextLineStep::LineTooLong;
    }
    NextLineStep::NeedMore {
        consumed: start,
        next_skip_lf: false,
    }
}

/// Parses a single SSE line (without trailing CR/LF) into `(kind, value_start, value_end)`.
/// Because `:` and ` ` are single-byte ASCII, `value_start` and `value_end` are always valid
/// UTF-8 character boundaries when `line` is valid UTF-8.
fn parse_sse_line_bytes(line: &[u8]) -> (SseFieldKind, usize, usize) {
    if line.is_empty() {
        return (SseFieldKind::Blank, 0, 0);
    }
    if line[0] == b':' {
        return (SseFieldKind::Comment, 0, 0);
    }

    let mut colon = None;
    let mut i = 0;
    while i < line.len() {
        if line[i] == b':' {
            colon = Some(i);
            break;
        }
        i += 1;
    }

    let (field, val_start) = match colon {
        Some(pos) => {
            let mut vs = pos + 1;
            if vs < line.len() && line[vs] == b' ' {
                vs += 1;
            }
            (&line[..pos], vs)
        }
        None => (line, line.len()),
    };

    let kind = match field {
        b"event" => SseFieldKind::Event,
        b"data" => SseFieldKind::Data,
        b"id" => SseFieldKind::Id,
        _ => SseFieldKind::Other,
    };
    (kind, val_start, line.len())
}

fn checked_add_data_bytes(
    current_data_bytes: usize,
    has_existing_data: bool,
    value_len: usize,
    max_frame_bytes: usize,
) -> Option<usize> {
    let added = value_len.saturating_add(usize::from(has_existing_data));
    let next = current_data_bytes.saturating_add(added);
    if next > max_frame_bytes {
        None
    } else {
        Some(next)
    }
}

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
            match scan_next_sse_line(&self.raw_buf, self.skip_next_lf, self.max_frame_bytes) {
                NextLineStep::NeedMore {
                    consumed,
                    next_skip_lf,
                } => {
                    if consumed > 0 {
                        self.raw_buf.drain(..consumed);
                    }
                    self.skip_next_lf = next_skip_lf;
                    break;
                }
                NextLineStep::LineTooLong => {
                    self.raw_buf.clear();
                    self.skip_next_lf = false;
                    return Err(ClientError::SseProtocol(format!(
                        "SSE line exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    )));
                }
                NextLineStep::Line {
                    start,
                    end,
                    consumed,
                    next_skip_lf,
                } => {
                    let line_bytes = self.raw_buf[start..end].to_vec();
                    self.raw_buf.drain(..consumed);
                    self.skip_next_lf = next_skip_lf;

                    let line = self.decode_line(line_bytes)?;
                    if let Some(frame) = self.process_line(&line)? {
                        frames.push(frame);
                    }
                }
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
        let (kind, val_start, val_end) = parse_sse_line_bytes(line.as_bytes());
        let raw_value = &line[val_start..val_end];

        match kind {
            SseFieldKind::Blank => return Ok(self.dispatch_pending()),
            SseFieldKind::Comment | SseFieldKind::Other => {}
            SseFieldKind::Event => self.current_event = Some(raw_value.to_string()),
            SseFieldKind::Data => {
                let Some(next_bytes) = checked_add_data_bytes(
                    self.current_data_bytes,
                    !self.current_data.is_empty(),
                    raw_value.len(),
                    self.max_frame_bytes,
                ) else {
                    self.current_data.clear();
                    self.current_data_bytes = 0;
                    self.current_event = None;
                    self.current_id = None;
                    return Err(ClientError::SseProtocol(format!(
                        "SSE frame data exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    )));
                };
                self.current_data_bytes = next_bytes;
                self.current_data.push(raw_value.to_string());
            }
            SseFieldKind::Id => self.current_id = Some(raw_value.to_string()),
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

    fn drain_prefix(buf: &mut [u8; 4], buf_len: &mut usize, consumed: usize) {
        let remaining = *buf_len - consumed;
        let mut i = 0;
        while i < remaining {
            buf[i] = buf[i + consumed];
            i += 1;
        }
        *buf_len = remaining;
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_sse_decoder_bounded_bytes_no_panic() {
        // Representative 8-byte ASCII alphabet covering LF, CR, CRLF splits, comments (`:`),
        // field separators, leading spaces, and payload bytes without UTF-8 multi-byte blowup.
        const ALPHABET: [u8; 8] = [b'\n', b'\r', b':', b' ', b'd', b'a', b't', b'x'];
        let max_bytes: usize = kani::any();
        kani::assume((1..=3).contains(&max_bytes));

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

        let mut buf = [0u8; 4];
        let mut buf_len = 0usize;
        let mut skip_next_lf = false;
        let mut data_bytes = 0usize;
        let mut has_data = false;

        let chunks: [(&[u8], usize); 2] = [(&c1, l1), (&c2, l2)];
        for (chunk, clen) in chunks {
            let mut k = 0;
            while k < clen {
                buf[buf_len] = chunk[k];
                buf_len += 1;
                k += 1;
            }

            loop {
                match scan_next_sse_line(&buf[..buf_len], skip_next_lf, max_bytes) {
                    NextLineStep::NeedMore {
                        consumed,
                        next_skip_lf,
                    } => {
                        assert!(consumed <= buf_len);
                        if consumed > 0 {
                            drain_prefix(&mut buf, &mut buf_len, consumed);
                        }
                        skip_next_lf = next_skip_lf;
                        assert!(buf_len <= max_bytes);
                        break;
                    }
                    NextLineStep::LineTooLong => {
                        buf_len = 0;
                        skip_next_lf = false;
                        return;
                    }
                    NextLineStep::Line {
                        start,
                        end,
                        consumed,
                        next_skip_lf,
                    } => {
                        assert!(start <= end);
                        assert!(end < consumed);
                        assert!(consumed <= buf_len);
                        assert!(end - start <= max_bytes);

                        let line = &buf[start..end];
                        let (kind, val_start, val_end) = parse_sse_line_bytes(line);
                        assert!(val_start <= val_end);
                        assert!(val_end <= line.len());

                        match kind {
                            SseFieldKind::Blank => {
                                data_bytes = 0;
                                has_data = false;
                            }
                            SseFieldKind::Data => {
                                if let Some(next) = checked_add_data_bytes(
                                    data_bytes,
                                    has_data,
                                    val_end - val_start,
                                    max_bytes,
                                ) {
                                    assert!(next <= max_bytes);
                                    data_bytes = next;
                                    has_data = true;
                                } else {
                                    return;
                                }
                            }
                            SseFieldKind::Comment
                            | SseFieldKind::Event
                            | SseFieldKind::Id
                            | SseFieldKind::Other => {}
                        }

                        drain_prefix(&mut buf, &mut buf_len, consumed);
                        skip_next_lf = next_skip_lf;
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
        let mut buf: [u8; 5] = kani::any();
        for (i, &b) in buf.iter().enumerate() {
            if i <= max_bytes {
                kani::assume(b < 128 && b != b'\n' && b != b'\r');
            }
        }

        // Unterminated line of length max_bytes + 1 is rejected.
        assert_eq!(
            scan_next_sse_line(&buf[..=max_bytes], false, max_bytes),
            NextLineStep::LineTooLong
        );

        // Terminated line of length max_bytes + 1 is also rejected.
        let use_cr: bool = kani::any();
        buf[max_bytes + 1] = if use_cr { b'\r' } else { b'\n' };
        assert_eq!(
            scan_next_sse_line(&buf[..=max_bytes + 1], false, max_bytes),
            NextLineStep::LineTooLong
        );
    }
}
