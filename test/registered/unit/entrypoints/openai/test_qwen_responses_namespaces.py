"""Regression tests for the Qwen flat namespace Responses adapter."""
import asyncio

import pytest
from utils import engine_chunk, event_payloads, make_serving

from sglang.srt.entrypoints.openai.protocol import MessageProcessingResult, ResponsesRequest
from sglang.srt.entrypoints.openai.responses_tools.flat_namespace import FlatNamespaceToolAdapter
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def group(**kwargs):
    return {
        "type": "namespace", "name": "office", "tools": [{
            "type": "function", "name": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }], **kwargs,
    }


def test_regular_function_is_unchanged():
    request = ResponsesRequest(input="hi", tools=[{"type": "function", "name": "weather"}])
    assert not FlatNamespaceToolAdapter.applies(request)


def test_named_choice_and_replay():
    request = ResponsesRequest(input="hi", tools=[group()],
        tool_choice={"type": "function", "namespace": "office", "name": "weather"})
    adapted, adapter = FlatNamespaceToolAdapter.from_request(request, tool_call_parser="qwen4")
    assert adapted.tools[0].name == "office__weather"
    assert adapted.tool_choice == {"type": "function", "name": "office__weather"}
    assert adapted._tool_state.names["office__weather"] == {"namespace": "office", "name": "weather"}
    item = {"type": "function_call", "namespace": "office", "name": "weather",
            "call_id": "call_x", "arguments": "{}"}
    assert adapter.input_item(item)["name"] == "office__weather"
    assert item["name"] == "weather"


@pytest.mark.parametrize("tools", [
    [group(), {"type": "function", "name": "office__weather"}],
    [group(defer_loading=True)],
    [group(), {"type": "tool_search", "execution": "client"}],
    [group(), {"type": "shell", "environment": {"type": "local"}}],
])
def test_fail_closed(tools):
    request = ResponsesRequest(input="hi", tools=tools)
    with pytest.raises(ValueError):
        FlatNamespaceToolAdapter.from_request(request, tool_call_parser="qwen4")


def test_replay_alias_collision():
    request = ResponsesRequest(input="hi", tools=[{"type": "function", "name": "office__weather"}])
    history = [{"type": "function_call", "namespace": "office", "name": "weather"}]
    assert FlatNamespaceToolAdapter.applies(request, history)
    with pytest.raises(ValueError, match="colliding historic"):
        FlatNamespaceToolAdapter.from_request(request, tool_call_parser="qwen4", input_items=history)


@pytest.mark.parametrize("stream", [False, True])
def test_required_qwen4_namespace(stream, monkeypatch):
    serving = make_serving()
    serving.tool_call_parser = "qwen4"
    serving.enable_response_store = True
    captured = []
    raw = ("<tool_call>\n<function=office__weather>\n"
           "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")

    def render(chat_request, is_multimodal):
        captured.append(chat_request)
        return MessageProcessingResult(
            prompt="hi", prompt_ids=[1], image_data=None, audio_data=None,
            video_data=None, modalities=[], stop=[],
        )

    async def generate(adapted, raw_request):
        text = "Sunny" if len(captured) > 1 else raw
        for i in range(1, len(text)+1) if stream else [len(text)]:
            yield engine_chunk(text[:i], i, finish=i == len(text))

    monkeypatch.setattr(serving, "_apply_conversation_template", render)
    monkeypatch.setattr(serving.tokenizer_manager, "generate_request", generate)

    async def run():
        result = await serving.create_responses(ResponsesRequest(
            model="x", input="Check weather", tools=[group()], tool_choice="required",
            stream=stream, store=True))
        assert captured[-1].tools[0].function.name == "office__weather"
        if stream:
            events = event_payloads([e async for e in result])
            result = next(e["response"] for e in events if e["type"] == "response.completed")
            calls = [e["item"] for e in events
                     if e["type"] in ("response.output_item.added", "response.output_item.done")
                     and e["item"]["type"] == "function_call"]
            assert calls and all(c["namespace"] == "office" and c["name"] == "weather"
                                 for c in calls)
        else:
            result = result.model_dump()
        call = result["output"][-1]
        assert call["namespace"] == "office" and call["name"] == "weather"
        assert result["tools"][0]["type"] == "namespace"
        await serving.create_responses(ResponsesRequest(
            model="x", previous_response_id=result["id"], store=False,
            input=[{"type": "function_call_output", "call_id": call["call_id"], "output": "Sunny"}]))
        replay = next(m for m in captured[-1].messages if getattr(m, "tool_calls", None))
        assert replay.tool_calls[0].function.name == "office__weather"

    asyncio.run(run())
