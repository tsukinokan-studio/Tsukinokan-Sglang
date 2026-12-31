// SPDX-License-Identifier: Apache-2.0
// Modified by Tsukinokan Studio (2026): native Rust port of MuseGlimmerDetector
// (python/sglang/srt/parser/reasoning_parser.py).

use crate::muse_format::{
    ANSWER_RECIPIENT, COMMENTARY_RECIPIENT, EOM, EOT, MAX_CHANNEL_MARKER, MESSAGE,
    REASONING_RECIPIENT, START, could_start_header, extract_recipient, find_earliest_terminator,
    has_atem_markers, matches_start_prefix, partial_marker_len,
};
use crate::think::ReasoningOptions;

#[derive(Debug, Clone)]
pub(crate) struct MuseThinkDetector {
    recipient: Option<String>,
    in_body: bool,
    at_stream_start: bool,
    buffer: String,
    pending_reasoning: String,
    accumulated_reasoning: String,
    saw_reasoning_block: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    tool_call_parser_active: bool,
    commentary_is_reasoning: bool,
}

impl MuseThinkDetector {
    pub(crate) fn new(options: &ReasoningOptions) -> Self {
        Self {
            recipient: None,
            in_body: false,
            at_stream_start: true,
            buffer: String::new(),
            pending_reasoning: String::new(),
            accumulated_reasoning: String::new(),
            saw_reasoning_block: false,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: options.force_nonempty_content,
            tool_call_parser_active: options.tool_call_parser_active,
            commentary_is_reasoning: options.commentary_is_reasoning,
        }
    }

    fn is_reasoning(&self, recipient: Option<&str>) -> bool {
        matches!(recipient, Some(REASONING_RECIPIENT))
            || (self.commentary_is_reasoning && recipient == Some(COMMENTARY_RECIPIENT))
    }

    fn is_visible_role(recipient: Option<&str>) -> bool {
        matches!(recipient, Some(ANSWER_RECIPIENT | COMMENTARY_RECIPIENT))
    }

    fn consume(&mut self, flush: bool, preserve_channels: bool) -> (String, String) {
        let mut reasoning = String::new();
        let mut normal = String::new();

        while !self.buffer.is_empty() {
            if !self.in_body {
                // Without this, unframed prose buffers forever waiting for `<|message|>`.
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
                    if !flush && self.buffer.len() < START.len() {
                        break;
                    }
                }

                let Some(idx) = self.buffer.find(MESSAGE) else {
                    if flush {
                        normal.push_str(&self.buffer);
                        self.buffer.clear();
                    }
                    break;
                };
                self.at_stream_start = false;
                let header = self.buffer[..idx].to_owned();
                let recipient = extract_recipient(&header)
                    .unwrap_or(ANSWER_RECIPIENT)
                    .to_owned();
                self.buffer.drain(..idx + MESSAGE.len());
                self.in_body = true;

                if self.is_reasoning(Some(&recipient)) {
                    if self.saw_reasoning_block {
                        reasoning.push('\n');
                    }
                    self.saw_reasoning_block = true;
                } else if !Self::is_visible_role(Some(&recipient)) || preserve_channels {
                    // Keep the header so the downstream tool-call detector sees channel framing.
                    normal.push_str(&header);
                    normal.push_str(MESSAGE);
                }
                self.recipient = Some(recipient);
                continue;
            }

            if let Some((end_idx, end_tok)) = find_earliest_terminator(&self.buffer) {
                let is_reason = self.is_reasoning(self.recipient.as_deref());
                if is_reason {
                    reasoning.push_str(&self.buffer[..end_idx]);
                } else {
                    normal.push_str(&self.buffer[..end_idx]);
                    if !Self::is_visible_role(self.recipient.as_deref()) || preserve_channels {
                        normal.push_str(end_tok);
                    }
                }
                self.buffer.drain(..end_idx + end_tok.len());
                self.in_body = false;
                self.recipient = None;
                continue;
            }

            let body_len = if flush {
                self.buffer.len()
            } else {
                let keep =
                    partial_marker_len(&self.buffer, &[EOM, EOT, START], MAX_CHANNEL_MARKER);
                if keep == self.buffer.len() {
                    break;
                }
                self.buffer.len() - keep
            };
            if body_len == 0 {
                break;
            }
            if self.is_reasoning(self.recipient.as_deref()) {
                reasoning.push_str(&self.buffer[..body_len]);
            } else {
                normal.push_str(&self.buffer[..body_len]);
            }
            self.buffer.drain(..body_len);
        }

        (reasoning, normal)
    }

    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        self.buffer.push_str(text);
        let raw = self.buffer.clone();
        let (mut reasoning, mut normal) = self.consume(true, false);
        if self.tool_call_parser_active && has_atem_markers(&normal) {
            self.buffer = raw;
            self.recipient = None;
            self.in_body = false;
            self.at_stream_start = true;
            self.saw_reasoning_block = false;
            (reasoning, normal) = self.consume(true, true);
        }
        if self.force_nonempty_content && normal.is_empty() && !reasoning.is_empty() {
            return (String::new(), reasoning);
        }
        (reasoning, normal)
    }

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        self.buffer.push_str(text);
        let (mut reasoning, normal) = self.consume(false, self.tool_call_parser_active);
        if !self.stream_reasoning {
            self.pending_reasoning.push_str(&reasoning);
            reasoning.clear();
            if !self.in_body && !self.pending_reasoning.is_empty() {
                reasoning = std::mem::take(&mut self.pending_reasoning);
            }
        }
        if self.force_nonempty_content {
            self.accumulated_reasoning.push_str(&reasoning);
            if !normal.is_empty() {
                self.accumulated_reasoning.clear();
            }
        }
        (reasoning, normal)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        let (mut reasoning, normal) = self.consume(true, self.tool_call_parser_active);
        if !self.pending_reasoning.is_empty() {
            let mut pending = std::mem::take(&mut self.pending_reasoning);
            pending.push_str(&reasoning);
            reasoning = pending;
        }
        if self.force_nonempty_content {
            let mut promoted = std::mem::take(&mut self.accumulated_reasoning);
            promoted.push_str(&reasoning);
            if normal.is_empty() && !promoted.is_empty() {
                return (String::new(), promoted);
            }
        }
        (reasoning, normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_stream(options: &ReasoningOptions, text: &str, chunk_bytes: usize) -> (String, String) {
        let mut detector = MuseThinkDetector::new(options);
        let mut r_out = String::new();
        let mut n_out = String::new();
        let mut i = 0;
        while i < text.len() {
            let mut end = (i + chunk_bytes).min(text.len());
            while end < text.len() && !text.is_char_boundary(end) {
                end += 1;
            }
            let (r, n) = detector.push(&text[i..end]);
            r_out.push_str(&r);
            n_out.push_str(&n);
            i = end;
        }
        let (r, n) = detector.finish();
        r_out.push_str(&r);
        n_out.push_str(&n);
        (r_out, n_out)
    }

    #[test]
    fn splits_reasoning_and_visible_channels_across_chunk_boundaries() {
        let text = " to=self<|message|>先想一想😀<|eom|><|start|>assistant to=self<|message|>再确认<|eom|><|start|>assistant to=user<|message|>答案是42<|eot|>";
        let opts = ReasoningOptions::default();
        let expected = ("先想一想😀\n再确认".to_owned(), "答案是42".to_owned());
        assert_eq!(MuseThinkDetector::new(&opts).parse(text), expected);
        for chunk in [1, 2, 3, 7, 29] {
            assert_eq!(run_stream(&opts, text, chunk), expected, "chunk={chunk}");
        }
    }

    #[test]
    fn preserves_framing_for_quoted_and_real_atem_when_tool_parser_active() {
        let opts = ReasoningOptions {
            tool_call_parser_active: true,
            ..Default::default()
        };
        let text = " to=self<|message|>check<|eom|><|start|>assistant to=user<|message|>Quote: <|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\"></atem:invoke><|eot|>";
        let (r, n) = MuseThinkDetector::new(&opts).parse(text);
        assert_eq!(r, "check");
        assert!(n.starts_with("<|start|>assistant to=user<|message|>"));
        assert!(n.ends_with("<|eot|>"));
        for chunk in [1, 3, 11] {
            assert_eq!(run_stream(&opts, text, chunk), (r.clone(), n.clone()));
        }

        // Without ATEM markers, unary output unwraps visible framing.
        let plain = " to=self<|message|>r<|eom|><|start|>assistant to=user<|message|>Hello<|eot|>";
        assert_eq!(
            MuseThinkDetector::new(&opts).parse(plain),
            ("r".to_owned(), "Hello".to_owned())
        );
    }

    #[test]
    fn honors_commentary_stream_reasoning_and_force_nonempty() {
        let text = " to=commentary<|message|>progress<|eom|><|start|>assistant to=user<|message|>done<|eot|>";
        let opts = ReasoningOptions {
            commentary_is_reasoning: true,
            stream_reasoning: false,
            ..Default::default()
        };
        assert_eq!(
            run_stream(&opts, text, 5),
            ("progress".to_owned(), "done".to_owned())
        );

        let only_reasoning = " to=self<|message|>only thoughts<|eom|>";
        let promote = ReasoningOptions {
            force_nonempty_content: true,
            ..Default::default()
        };
        assert_eq!(
            MuseThinkDetector::new(&promote).parse(only_reasoning),
            (String::new(), "only thoughts".to_owned())
        );
        assert_eq!(
            run_stream(&promote, only_reasoning, 4),
            ("only thoughts".to_owned(), "only thoughts".to_owned())
        );
        let promote_buffered = ReasoningOptions {
            stream_reasoning: false,
            force_nonempty_content: true,
            ..Default::default()
        };
        assert_eq!(
            run_stream(&promote_buffered, only_reasoning, 4),
            (String::new(), "only thoughts".to_owned())
        );
    }

    #[test]
    fn streams_unframed_prose_immediately() {
        let opts = ReasoningOptions::default();
        assert_eq!(
            run_stream(&opts, "Plain answer", 2),
            (String::new(), "Plain answer".to_owned())
        );
    }
}
