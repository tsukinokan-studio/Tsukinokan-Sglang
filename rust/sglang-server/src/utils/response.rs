//! Modified by Tsukinokan Studio (2026): SSE keepalive helpers
//! (`sse_response_with_keepalive` / `sse_response_anthropic_with_keepalive`)
//! for `--Tsukinokan-Sglang-sse-keepalive-interval-sec`.
//!
//! Shared HTTP error-response shaping for the api-server endpoint modules.
//!
//! Two mechanics live here; the WIRE SHAPES stay owned by their endpoints:
//! the native `{"error": {"message", "code"}}` body (Python
//! `http_server.generate_request` parity) built by [`error_value`] and formed
//! by [`json_error`], and the SSE variant [`sse_error_response`] used by any
//! endpoint family (native and OpenAI alike — the caller supplies its own
//! body shape). The OpenAI error payload and the PD bootstrap registry's
//! plain-text bodies are protocol-owned and deliberately not unified here.

use std::convert::Infallible;
use std::time::Duration;

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures::Stream;

/// The streaming content type Python's `StreamingResponse` sends: a `text/*`
/// media type gets its charset, so clients decode the frames as UTF-8.
pub const SSE_CONTENT_TYPE: &str = "text/event-stream; charset=utf-8";

/// An SSE response over `events`, with Python's content type.
pub fn sse_response(
    events: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
) -> Response {
    sse_response_with_keep_alive(events, None)
}

/// An SSE response over `events`, with Python's content type, plus an OpenAI
/// keepalive heartbeat (`: keep-alive`) after `interval_sec` of idle silence.
///
/// When `interval_sec` is `<= 0.0` or non-finite no keepalive is attached and
/// the response is exactly [`sse_response`]. Axum's keepalive polls (never
/// cancels) the source stream while it pends, so a heartbeat does not interrupt
/// an in-flight chunk.
pub fn sse_response_with_keepalive(
    events: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
    interval_sec: f64,
) -> Response {
    sse_response_with_keep_alive(
        events,
        keepalive_interval(interval_sec).map(|interval| {
            KeepAlive::new()
                .interval(interval)
                .text("keep-alive")
        }),
    )
}

/// The Anthropic `/v1/messages` form of [`sse_response_with_keepalive`]:
/// heartbeats are `event: ping` frames with `data: {"type": "ping"}`,
/// not comment lines. Disabled
/// (`<= 0.0` or non-finite) exactly as for the OpenAI form.
pub fn sse_response_anthropic_with_keepalive(
    events: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
    interval_sec: f64,
) -> Response {
    sse_response_with_keep_alive(
        events,
        keepalive_interval(interval_sec).map(|interval| {
            KeepAlive::new()
                .interval(interval)
                .event(Event::default().event("ping").data(r#"{"type": "ping"}"#))
        }),
    )
}

/// `Some(interval)` only for a finite, positive keepalive interval; `<= 0.0`
/// or non-finite (NaN / infinities) disables heartbeats. Checked before
/// `Duration::from_secs_f64`, which panics on non-finite or negative input.
fn keepalive_interval(interval_sec: f64) -> Option<Duration> {
    if interval_sec.is_finite() && interval_sec > 0.0 {
        Some(Duration::from_secs_f64(interval_sec))
    } else {
        None
    }
}

fn sse_response_with_keep_alive(
    events: impl Stream<Item = Result<Event, Infallible>> + Send + 'static,
    keep_alive: Option<KeepAlive>,
) -> Response {
    let mut response = match keep_alive {
        Some(keep_alive) => Sse::new(events).keep_alive(keep_alive).into_response(),
        None => Sse::new(events).into_response(),
    };
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(SSE_CONTENT_TYPE));
    response
}

/// The native error body — the same `{"error": {...}}` object every native
/// path emits, not bare text, which a client parsing JSON chokes on.
pub fn error_value(code: u16, message: &str) -> serde_json::Value {
    serde_json::json!({ "error": { "message": message, "code": code } })
}

/// Unary native-shape error response: `code` + [`error_value`] body.
pub fn json_error(code: StatusCode, message: &str) -> Response {
    error_response(code, error_value(code.as_u16(), message), false)
}

/// Form an error in the shape the client committed to: unary → `code` plus
/// the JSON `body`; streaming → 200 with one SSE error frame + `[DONE]` (the
/// client is already reading a stream — Python answers in-stream too, from
/// `stream_results()`). The `body` is caller-shaped: native [`error_value`]
/// or the OpenAI error payload.
pub fn error_response(code: StatusCode, body: serde_json::Value, stream: bool) -> Response {
    if !stream {
        return (code, Json(body)).into_response();
    }
    sse_error_response(body)
}

/// A 200 SSE response carrying one error frame + `[DONE]` — how a stream the
/// client is already committed to reading reports a failure. Shared by every
/// endpoint family: the native API and the OpenAI
/// frontend's `openai_error_response`.
pub fn sse_error_response(body: serde_json::Value) -> Response {
    let frames = [body.to_string(), "[DONE]".to_string()];
    sse_response(futures::stream::iter(
        frames.map(|data| Ok::<_, Infallible>(Event::default().data(data))),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python-parity pins for the native error shapes (`generate_request`):
    /// unary errors are a 4xx/5xx with a JSON `{"error": ...}` body; streaming
    /// ones are 200 + one SSE error frame + `[DONE]`, because Python answers
    /// from inside `stream_results()` once the stream is committed.
    #[tokio::test]
    async fn error_responses_match_python_shape() {
        let unary = error_response(
            StatusCode::BAD_REQUEST,
            error_value(400, "bad input"),
            false,
        );
        assert_eq!(unary.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(unary.into_body(), 64 * 1024)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).expect("JSON body");
        assert_eq!(v["error"]["message"], "bad input");
        assert_eq!(v["error"]["code"], 400);

        let streamed = error_response(StatusCode::BAD_REQUEST, error_value(400, "bad input"), true);
        assert_eq!(
            streamed.status(),
            StatusCode::OK,
            "the stream itself is 200"
        );
        let body = axum::body::to_bytes(streamed.into_body(), 64 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            text.contains(r#""code":400"#),
            "carries the status in-band: {text}"
        );
        assert!(
            text.trim_end().ends_with("data: [DONE]"),
            "terminated: {text}"
        );
    }

    /// One event that only becomes ready after `delay`: the stream is idle
    /// (pending) for that whole window, so a keepalive timer can fire.
    fn delayed_event(delay: Duration) -> impl Stream<Item = Result<Event, Infallible>> + Send + 'static {
        futures::stream::once(async move {
            tokio::time::sleep(delay).await;
            Ok::<_, Infallible>(Event::default().data("hello"))
        })
    }

    async fn body_text(response: Response) -> String {
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        String::from_utf8(body.to_vec()).unwrap()
    }

    /// (a) Disabled intervals emit no heartbeat on an idle stream, for both
    /// the OpenAI and Anthropic forms: only the delayed event arrives.
    #[tokio::test]
    async fn keepalive_disabled_intervals_emit_no_heartbeat() {
        for interval in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let text = body_text(sse_response_with_keepalive(
                delayed_event(Duration::from_millis(30)),
                interval,
            ))
            .await;
            assert_eq!(text, "data: hello\n\n", "interval {interval}");
            let text = body_text(sse_response_anthropic_with_keepalive(
                delayed_event(Duration::from_millis(30)),
                interval,
            ))
            .await;
            assert_eq!(text, "data: hello\n\n", "interval {interval}");
        }
    }

    /// (b) A positive interval emits `: keep-alive` during idle silence and
    /// still delivers the source stream's event afterwards (not cancelled).
    #[tokio::test]
    async fn keepalive_openai_emits_comment_and_preserves_stream() {
        let text = body_text(sse_response_with_keepalive(
            delayed_event(Duration::from_millis(60)),
            0.01,
        ))
        .await;
        assert!(
            text.starts_with(": keep-alive\n\n"),
            "heartbeat first, during the idle window: {text:?}"
        );
        assert!(
            text.ends_with("data: hello\n\n"),
            "source event still delivered after heartbeats: {text:?}"
        );
        assert!(text.contains(": keep-alive\n\n"), "{text:?}");
    }

    /// (c) A positive interval emits the Anthropic ping event on an idle
    /// stream and still delivers the source stream's event afterwards.
    #[tokio::test]
    async fn keepalive_anthropic_emits_ping_and_preserves_stream() {
        let text = body_text(sse_response_anthropic_with_keepalive(
            delayed_event(Duration::from_millis(60)),
            0.01,
        ))
        .await;
        assert!(
            text.starts_with("event: ping\ndata: {\"type\": \"ping\"}\n\n"),
            "ping first, during the idle window: {text:?}"
        );
        assert!(
            text.ends_with("data: hello\n\n"),
            "source event still delivered after pings: {text:?}"
        );
    }
}
