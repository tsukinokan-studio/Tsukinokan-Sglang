// SPDX-License-Identifier: Apache-2.0
// Modified by Tsukinokan Studio (2026): native Rust port of Muse Glimmer wire format
// (python/sglang/srt/function_call/muse_glimmer_format.py).

//! Muse Glimmer wire format, shared by its reasoning and function-call detectors.

pub(crate) const MESSAGE: &str = "<|message|>";
pub(crate) const EOM: &str = "<|eom|>";
pub(crate) const EOT: &str = "<|eot|>";
pub(crate) const START: &str = "<|start|>";
#[allow(dead_code)]
pub(crate) const END_OF_TEXT: &str = "<|end_of_text|>";

pub(crate) const REASONING_RECIPIENT: &str = "self";
pub(crate) const ANSWER_RECIPIENT: &str = "user";
pub(crate) const COMMENTARY_RECIPIENT: &str = "commentary";

pub(crate) const FUNCTION_CALLS_OPEN: &str = "<atem:function_calls>";
#[allow(dead_code)]
pub(crate) const FUNCTION_CALLS_CLOSE: &str = "</atem:function_calls>";
pub(crate) const INVOKE_OPEN: &str = "<atem:invoke";
pub(crate) const INVOKE_CLOSE: &str = "</atem:invoke>";

/// Longest channel marker that could straddle a chunk boundary while streaming.
pub(crate) const MAX_CHANNEL_MARKER: usize = MESSAGE.len(); // 11 bytes (longest of MESSAGE/EOM/EOT/START)
/// Longest marker held back by the tool-call detector while streaming.
pub(crate) const MAX_MARKER: usize = FUNCTION_CALLS_OPEN.len(); // 21 bytes

const _: () = {
    assert!(MESSAGE.len() >= EOM.len());
    assert!(MESSAGE.len() >= EOT.len());
    assert!(MESSAGE.len() >= START.len());
    assert!(FUNCTION_CALLS_OPEN.len() >= MAX_CHANNEL_MARKER);
    assert!(FUNCTION_CALLS_OPEN.len() >= INVOKE_OPEN.len());
};

/// Whether the leading buffer tail at stream start could still grow into a channel header.
pub(crate) fn could_start_header(text: &str) -> bool {
    let stripped = text.trim_start();
    if stripped.is_empty() {
        return true;
    }
    if stripped.len() < 3 && "to=".starts_with(stripped) {
        return true;
    }
    if !stripped.starts_with("to=") {
        return false;
    }
    if stripped.contains(MESSAGE) {
        return true;
    }
    let after_prefix = &stripped[3..];
    match after_prefix.find('<') {
        None => !after_prefix.chars().any(char::is_whitespace),
        Some(pos) => {
            let recipient = &after_prefix[..pos];
            if recipient.chars().any(char::is_whitespace) {
                return false;
            }
            MESSAGE.starts_with(&after_prefix[pos..])
        }
    }
}

/// True when `text` contains an ATEM tool-call opening marker.
pub(crate) fn has_atem_markers(text: &str) -> bool {
    text.contains(INVOKE_OPEN) || text.contains(FUNCTION_CALLS_OPEN)
}

/// Extract the recipient matching Python's `re.compile(r"to=([^\s<]+)")`.
pub(crate) fn extract_recipient(header: &str) -> Option<&str> {
    let start = header.find("to=")? + 3;
    let rest = &header[start..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    (end > 0).then_some(&rest[..end])
}

/// Length in bytes of the longest UTF-8-safe suffix of `text` that is a proper prefix
/// of any marker in `markers`. Returns 0 when ordinary text can stream immediately.
pub(crate) fn partial_marker_len(text: &str, markers: &[&str], max_len: usize) -> usize {
    let upper = text.len().min(max_len.saturating_sub(1));
    for k in (1..=upper).rev() {
        let start = text.len() - k;
        if !text.is_char_boundary(start) {
            continue;
        }
        let tail = &text[start..];
        if markers.iter().any(|m| m.starts_with(tail)) {
            return k;
        }
    }
    0
}

/// Earliest occurrence of `<|eom|>` or `<|eot|>` in `text`.
pub(crate) fn find_earliest_terminator(text: &str) -> Option<(usize, &'static str)> {
    match (text.find(EOM), text.find(EOT)) {
        (Some(a), Some(b)) => {
            if a <= b {
                Some((a, EOM))
            } else {
                Some((b, EOT))
            }
        }
        (Some(a), None) => Some((a, EOM)),
        (None, Some(b)) => Some((b, EOT)),
        (None, None) => None,
    }
}

/// True if `rest` starts with `<|start|>` or is a prefix of `<|start|>` (UTF-8 safe).
pub(crate) fn matches_start_prefix(rest: &str) -> bool {
    rest.starts_with(START) || START.starts_with(rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn could_start_header_matches_python_semantics() {
        assert!(could_start_header(""));
        assert!(could_start_header("   \n"));
        assert!(could_start_header(" t"));
        assert!(could_start_header("to"));
        assert!(could_start_header("to=self"));
        assert!(could_start_header(" to=functions.get_weather<|mess"));
        assert!(could_start_header(" to=self<|message|>hi"));
        assert!(!could_start_header("Hello world"));
        assert!(!could_start_header("to=self extra"));
        assert!(!could_start_header(" to=user<|bad"));
        assert!(!could_start_header("中文前缀"));
    }

    #[test]
    fn extract_recipient_parses_channel_names() {
        assert_eq!(extract_recipient(" to=self"), Some("self"));
        assert_eq!(
            extract_recipient("<|start|>assistant to=get_weather.get_weather"),
            Some("get_weather.get_weather")
        );
        assert_eq!(extract_recipient(" to=user<|extra"), Some("user"));
        assert_eq!(extract_recipient(" to= "), None);
        assert_eq!(extract_recipient("no header here"), None);
    }

    #[test]
    fn partial_marker_len_is_utf8_safe() {
        let markers = [EOM, EOT, START];
        assert_eq!(partial_marker_len("hello world", &markers, MAX_CHANNEL_MARKER), 0);
        assert_eq!(partial_marker_len("你好<|eo", &markers, MAX_CHANNEL_MARKER), 4);
        assert_eq!(partial_marker_len("😀<|st", &markers, MAX_CHANNEL_MARKER), 4);
        assert_eq!(partial_marker_len("你好", &markers, MAX_CHANNEL_MARKER), 0);
        assert_eq!(partial_marker_len("<|eom|>", &markers, MAX_CHANNEL_MARKER), 0);
    }
}
