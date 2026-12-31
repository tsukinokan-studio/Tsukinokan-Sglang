// SPDX-License-Identifier: Apache-2.0
// Modified by Tsukinokan Studio (2026): native Rust port of MuseGlimmerDetector
// (python/sglang/srt/function_call/muse_glimmer_detector.py).

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::muse_format::{
    EOM, EOT, FUNCTION_CALLS_OPEN, INVOKE_CLOSE, INVOKE_OPEN, MAX_MARKER, MESSAGE, START,
    could_start_header, extract_recipient, find_earliest_terminator, has_atem_markers,
    matches_start_prefix, partial_marker_len,
};
use crate::py::{python_dict, python_json, python_json_reencode};
use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};

static INVOKE_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*?>"#).expect("valid regex"));
static PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>"#)
        .expect("valid regex")
});

fn forward_unknown_tools_env() -> bool {
    std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn is_tool_channel(recipient: Option<&str>) -> bool {
    recipient.is_some_and(|r| !matches!(r, "commentary" | "self" | "user"))
}

fn decode_value(raw: &str) -> String {
    python_json_reencode(raw).unwrap_or_else(|| python_json(&Value::String(raw.into()), false))
}

fn normalize_name(emitted: &str, registered: &HashSet<String>) -> String {
    if registered.is_empty() || registered.contains(emitted) {
        return emitted.to_owned();
    }
    if let Some((head, tail)) = emitted.split_once('.') {
        if head == tail && registered.contains(head) {
            return head.to_owned();
        }
        let leaf = emitted.rsplit_once('.').map_or(emitted, |(_, l)| l);
        let mut matched: Option<&str> = None;
        for name in registered {
            let name_leaf = name.rsplit_once('.').map_or(name.as_str(), |(_, l)| l);
            if name_leaf == leaf {
                if matched.is_some() {
                    return emitted.to_owned();
                }
                matched = Some(name.as_str());
            }
        }
        if let Some(name) = matched {
            return name.to_owned();
        }
    }
    emitted.to_owned()
}

/// Consume body bytes without holding an extra borrow on `self.buffer`.
fn consume_body(
    chunk: &str,
    recipient: Option<&str>,
    open_invoke: &mut Option<String>,
    current_tool_id: &mut i64,
    registered: &HashSet<String>,
    forward_unknown: bool,
    calls: &mut Vec<ToolCallItem>,
    normal: &mut String,
    final_chunk: bool,
) -> usize {
    if !is_tool_channel(recipient) {
        normal.push_str(chunk);
        return chunk.len();
    }

    let mut pos = 0usize;
    while pos < chunk.len() {
        if open_invoke.is_none() {
            let Some(m) = INVOKE_OPEN_RE.find(&chunk[pos..]) else {
                return if final_chunk { chunk.len() } else { pos };
            };
            let caps = INVOKE_OPEN_RE
                .captures(&chunk[pos + m.start()..pos + m.end()])
                .expect("just matched invoke opener");
            *open_invoke = Some(caps[1].to_owned());
            pos += m.end();
            continue;
        }

        let Some(rel_close) = chunk[pos..].find(INVOKE_CLOSE) else {
            return if final_chunk { chunk.len() } else { pos };
        };
        let close_at = pos + rel_close;
        let body = &chunk[pos..close_at];
        let args = PARAM_RE
            .captures_iter(body)
            .map(|caps| (caps[1].to_owned(), decode_value(&caps[2])));
        let raw_name = open_invoke.take().expect("open_invoke is Some");
        let name = normalize_name(&raw_name, registered);
        if registered.contains(&name) || forward_unknown {
            *current_tool_id += 1;
            calls.push(ToolCallItem {
                tool_index: *current_tool_id,
                name,
                parameters: python_dict(args),
            });
        } else {
            tracing::warn!(name = %name, "model attempted to call undefined function");
        }
        pos = close_at + INVOKE_CLOSE.len();
    }

    chunk.len()
}

pub(super) struct MuseGlimmerToolDetector {
    registered: HashSet<String>,
    forward_unknown: bool,
    buffer: String,
    recipient: Option<String>,
    in_body: bool,
    at_stream_start: bool,
    open_invoke: Option<String>,
    current_tool_id: i64,
}

impl MuseGlimmerToolDetector {
    pub(super) fn new(tools: &[Value]) -> Self {
        let registered = tools
            .iter()
            .filter_map(|tool| tool["function"]["name"].as_str())
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect();
        Self {
            registered,
            forward_unknown: forward_unknown_tools_env(),
            buffer: String::new(),
            recipient: None,
            in_body: false,
            at_stream_start: true,
            open_invoke: None,
            current_tool_id: -1,
        }
    }

    fn fresh(&self) -> Self {
        Self {
            registered: self.registered.clone(),
            forward_unknown: self.forward_unknown,
            buffer: String::new(),
            recipient: None,
            in_body: false,
            at_stream_start: true,
            open_invoke: None,
            current_tool_id: -1,
        }
    }

    fn held_back(text: &str) -> usize {
        const MARKERS: &[&str] = &[MESSAGE, EOM, EOT, START, FUNCTION_CALLS_OPEN, INVOKE_OPEN];
        partial_marker_len(text, MARKERS, MAX_MARKER)
    }

    fn push_increment(&mut self, new_text: &str) -> Parsed {
        self.buffer.push_str(new_text);
        let mut calls = Vec::new();
        let mut normal = String::new();

        while !self.buffer.is_empty() {
            if !self.in_body {
                if !(self.at_stream_start && could_start_header(&self.buffer)) {
                    let ws = self.buffer.len() - self.buffer.trim_start().len();
                    if !matches_start_prefix(&self.buffer[ws..]) {
                        self.in_body = true;
                        self.recipient = None;
                        self.at_stream_start = false;
                        continue;
                    }
                    if ws > 0 {
                        normal.push_str(&self.buffer[..ws]);
                        self.buffer.drain(..ws);
                    }
                    if self.buffer.len() < START.len() {
                        break;
                    }
                }

                let Some(idx) = self.buffer.find(MESSAGE) else {
                    break;
                };
                let recipient = extract_recipient(&self.buffer[..idx])
                    .unwrap_or("user")
                    .to_owned();
                self.buffer.drain(..idx + MESSAGE.len());
                self.recipient = Some(recipient);
                self.in_body = true;
                self.at_stream_start = false;
                continue;
            }

            if let Some((end_at, end_tok)) = find_earliest_terminator(&self.buffer) {
                consume_body(
                    &self.buffer[..end_at],
                    self.recipient.as_deref(),
                    &mut self.open_invoke,
                    &mut self.current_tool_id,
                    &self.registered,
                    self.forward_unknown,
                    &mut calls,
                    &mut normal,
                    true,
                );
                self.buffer.drain(..end_at + end_tok.len());
                self.in_body = false;
                self.recipient = None;
                self.open_invoke = None;
                continue;
            }

            let keep = Self::held_back(&self.buffer);
            let chunk_len = self.buffer.len() - keep;
            if chunk_len == 0 {
                break;
            }
            let consumed = consume_body(
                &self.buffer[..chunk_len],
                self.recipient.as_deref(),
                &mut self.open_invoke,
                &mut self.current_tool_id,
                &self.registered,
                self.forward_unknown,
                &mut calls,
                &mut normal,
                false,
            );
            if consumed == 0 {
                break;
            }
            self.buffer.drain(..consumed);
        }

        (normal, calls)
    }

    fn finish(&mut self) -> Parsed {
        let mut calls = Vec::new();
        let mut normal = String::new();
        if !self.buffer.is_empty() {
            if self.in_body {
                consume_body(
                    &self.buffer,
                    self.recipient.as_deref(),
                    &mut self.open_invoke,
                    &mut self.current_tool_id,
                    &self.registered,
                    self.forward_unknown,
                    &mut calls,
                    &mut normal,
                    true,
                );
            } else {
                normal.push_str(&self.buffer);
            }
            self.buffer.clear();
        }
        (normal, calls)
    }
}

impl ToolDetector for MuseGlimmerToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        has_atem_markers(text)
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        self.fresh().parse_stream(text, true)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        let (mut normal, mut calls) = self.push_increment(text);
        if flush {
            let (end_normal, end_calls) = self.finish();
            normal.push_str(&end_normal);
            calls.extend(end_calls);
        }
        (normal, calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        })]
    }

    fn atem(name: &str, city: &str) -> String {
        format!(
            "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        )
    }

    fn run_stream(detector: &mut MuseGlimmerToolDetector, text: &str, chunk_bytes: usize) -> Parsed {
        let mut normal = String::new();
        let mut calls = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let mut end = (i + chunk_bytes).min(text.len());
            while end < text.len() && !text.is_char_boundary(end) {
                end += 1;
            }
            let (n, c) = detector.parse_stream(&text[i..end], end == text.len());
            normal.push_str(&n);
            calls.extend(c);
            i = end;
        }
        (normal, calls)
    }

    #[test]
    fn extracts_single_parallel_and_trailing_answer() {
        let tools = sample_tools();
        let text = format!(
            " to=self<|message|>Need weather.<|eom|><|start|>assistant to=get_weather.get_weather<|message|>{}<|eom|><|start|>assistant to=get_weather.get_weather<|message|>{}<|eom|><|start|>assistant to=user<|message|>It is sunny.",
            atem("get_weather.get_weather", "Paris"),
            atem("get_weather.get_weather", "Tokyo")
        );
        let unary = MuseGlimmerToolDetector::new(&tools).parse_non_stream(&text);
        assert_eq!(unary.1.len(), 2);
        assert_eq!(unary.1[0].name, "get_weather");
        assert_eq!(unary.1[0].parameters, "{\"city\": \"Paris\"}");
        assert_eq!(unary.1[1].tool_index, 1);
        assert_eq!(unary.1[1].parameters, "{\"city\": \"Tokyo\"}");
        assert_eq!(unary.0, "Need weather.It is sunny.");
        for chunk in [1, 2, 3, 5, 7, 13, 29] {
            let mut det = MuseGlimmerToolDetector::new(&tools);
            assert_eq!(run_stream(&mut det, &text, chunk), unary, "chunk={chunk}");
        }
    }

    #[test]
    fn ignores_quoted_atem_inside_user_channel_and_drops_unknown_tool() {
        let tools = sample_tools();
        let quoted = format!(
            "<|start|>assistant to=user<|message|>Example: <|start|>assistant to=get_weather<|message|>{}<|eot|>",
            atem("get_weather", "Paris")
        );
        let unary = MuseGlimmerToolDetector::new(&tools).parse_non_stream(&quoted);
        assert!(unary.1.is_empty());
        assert!(unary.0.contains("Example:"));

        let mut det = MuseGlimmerToolDetector::new(&tools);
        det.forward_unknown = false;
        let unknown = format!(
            "<|start|>assistant to=functions.nope<|message|>{}<|eot|>",
            atem("functions.nope", "Paris")
        );
        assert!(det.parse_non_stream(&unknown).1.is_empty());
    }
}
