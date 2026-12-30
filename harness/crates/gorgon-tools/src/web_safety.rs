//! Shared web-tool safety utilities: SSRF/scheme URL validation, HTML text
//! sanitization, char-bounded truncation, and credential redaction.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::OnceLock;

use regex::Regex;
use reqwest::Url;

use crate::error::ToolError;

/// Validates that `raw_url` is a public `http://` or `https://` URL.
///
/// Rejects non-HTTP(S) schemes, missing hosts, embedded credentials, localhost /
/// internal hostnames (`.localhost`, `.local`, `.internal`, cloud metadata hosts),
/// and loopback, private, link-local, unspecified, CGNAT, multicast, or reserved
/// IPv4/IPv6 addresses (including IPv4-mapped IPv6 addresses).
pub fn validate_public_http_url(raw_url: &str) -> Result<Url, ToolError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(ToolError::SsrfBlocked {
            url: raw_url.to_string(),
            reason: "URL cannot be empty".to_string(),
        });
    }

    let parsed = Url::parse(trimmed).map_err(|e| ToolError::SsrfBlocked {
        url: trimmed.to_string(),
        reason: format!("invalid URL: {e}"),
    })?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(ToolError::SsrfBlocked {
                url: trimmed.to_string(),
                reason: format!(
                    "unsupported URL scheme `{other}`; only http and https are allowed"
                ),
            });
        }
    }

    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ToolError::SsrfBlocked {
            url: trimmed.to_string(),
            reason: "embedded URL credentials (userinfo) are not allowed".to_string(),
        });
    }

    let host_str = parsed.host_str().ok_or_else(|| ToolError::SsrfBlocked {
        url: trimmed.to_string(),
        reason: "URL must include a host".to_string(),
    })?;

    // Strip IPv6 brackets if present and normalize to lowercase without trailing dot.
    let unbracketed = host_str
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_str);
    let normalized = unbracketed.trim_end_matches('.').to_ascii_lowercase();

    if normalized.is_empty() {
        return Err(ToolError::SsrfBlocked {
            url: trimmed.to_string(),
            reason: "URL host cannot be empty".to_string(),
        });
    }

    if is_blocked_hostname(&normalized) {
        return Err(ToolError::SsrfBlocked {
            url: trimmed.to_string(),
            reason: format!("host `{normalized}` is loopback, local, or internal"),
        });
    }

    if let Ok(ip) = normalized.parse::<IpAddr>() {
        if let Some(reason) = blocked_ip_reason(ip) {
            return Err(ToolError::SsrfBlocked {
                url: trimmed.to_string(),
                reason: format!("IP address `{ip}` is blocked ({reason})"),
            });
        }
    }

    Ok(parsed)
}

fn is_blocked_hostname(host: &str) -> bool {
    matches!(
        host,
        "localhost"
            | "localhost.localdomain"
            | "ip6-localhost"
            | "ip6-loopback"
            | "metadata"
            | "metadata.google.internal"
            | "metadata.goog"
            | "instance-data"
    ) || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host.ends_with(".internal")
        || host.ends_with(".home.arpa")
}

fn blocked_ipv4_reason(ip: Ipv4Addr) -> Option<&'static str> {
    let octets = ip.octets();
    if ip.is_loopback() {
        return Some("loopback");
    }
    if ip.is_private() {
        return Some("private network");
    }
    if ip.is_link_local() {
        return Some("link-local / cloud metadata");
    }
    if ip.is_unspecified() {
        return Some("unspecified");
    }
    if ip.is_broadcast() {
        return Some("broadcast");
    }
    if ip.is_multicast() {
        return Some("multicast");
    }
    if ip.is_documentation() {
        return Some("documentation range");
    }
    // Shared Address Space / CGNAT (100.64.0.0/10)
    if octets[0] == 100 && (octets[1] & 0b1100_0000) == 64 {
        return Some("CGNAT / shared address space");
    }
    // Benchmarking (198.18.0.0/15)
    if octets[0] == 198 && (octets[1] == 18 || octets[1] == 19) {
        return Some("benchmarking range");
    }
    // Reserved (240.0.0.0/4) and current network (0.0.0.0/8)
    if octets[0] == 0 || octets[0] >= 240 {
        return Some("reserved range");
    }
    None
}

fn blocked_ipv6_reason(ip: Ipv6Addr) -> Option<&'static str> {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return blocked_ipv4_reason(v4);
    }
    if ip.is_loopback() {
        return Some("loopback");
    }
    if ip.is_unspecified() {
        return Some("unspecified");
    }
    if ip.is_multicast() {
        return Some("multicast");
    }
    let segs = ip.segments();
    // Unique local addresses (fc00::/7)
    if (segs[0] & 0xfe00) == 0xfc00 {
        return Some("unique local address");
    }
    // Link-local unicast (fe80::/10)
    if (segs[0] & 0xffc0) == 0xfe80 {
        return Some("link-local");
    }
    // Documentation (2001:db8::/32)
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return Some("documentation range");
    }
    None
}

fn blocked_ip_reason(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => blocked_ipv4_reason(v4),
        IpAddr::V6(v6) => blocked_ipv6_reason(v6),
    }
}

/// Strips HTML tags, decodes common HTML entities, and collapses whitespace to single spaces.
pub fn clean_text(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    static HTML_TAG_RE: OnceLock<Regex> = OnceLock::new();
    let tag_re = HTML_TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("valid html tag regex"));
    let stripped = tag_re.replace_all(input, "");
    let unescaped = decode_html_entities(&stripped);
    unescaped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }
        let rest = &input[idx + 1..];
        if let Some(semi_pos) = rest.find(';') {
            if semi_pos > 0 && semi_pos <= 12 {
                let entity = &rest[..semi_pos];
                let decoded = match entity {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if entity.starts_with('#') => {
                        entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(decoded_ch) = decoded {
                    out.push(decoded_ch);
                    // Advance iterator past the entity and trailing ';'
                    let end_offset = idx + 1 + semi_pos;
                    while let Some(&(next_idx, _)) = chars.peek() {
                        if next_idx <= end_offset {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

/// Truncates `input` to at most `max_chars` Unicode scalar values.
/// Returns `(result, truncated)`.
pub fn truncate_chars(input: &str, max_chars: usize) -> (String, bool) {
    if max_chars == 0 {
        return (String::new(), !input.is_empty());
    }
    let count = input.chars().count();
    if count <= max_chars {
        return (input.to_string(), false);
    }
    let truncated: String = input.chars().take(max_chars).collect();
    (truncated, true)
}

/// Truncates `input` to at most `max_chars` Unicode scalar values, appending `"..."` when truncated.
pub fn truncate_snippet(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    if max_chars <= 3 {
        return input.chars().take(max_chars).collect();
    }
    let prefix: String = input.chars().take(max_chars - 3).collect();
    format!("{}...", prefix.trim_end())
}

/// Redacts explicit credential values and URL `key=...` query parameters from error strings.
pub fn redact_secret(message: &str, secret: Option<&str>) -> String {
    static QUERY_KEY_RE: OnceLock<Regex> = OnceLock::new();
    let mut redacted = message.to_string();
    if let Some(sec) = secret {
        if !sec.is_empty() {
            redacted = redacted.replace(sec, "[REDACTED]");
        }
    }
    let key_re =
        QUERY_KEY_RE.get_or_init(|| Regex::new(r"key=[^&\s]+").expect("valid query key regex"));
    key_re.replace_all(&redacted, "key=[REDACTED]").into_owned()
}
