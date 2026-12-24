import threading
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest import mock

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.entrypoints.openai.serving_chat import (
    OpenAIServingChat,
    _normalize_qwen4_request,
    _qwen4_reasoning_effort,
)
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

register_cpu_ci(est_time=2.0, suite="base-a-test-cpu")


def _tokenizer_manager(model_type, chat_template=None, source_model_type=None):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
    )
    tokenizer.chat_template = chat_template
    hf_config = SimpleNamespace(model_type=model_type, architectures=[])
    if source_model_type is not None:
        hf_config.text_config = SimpleNamespace(
            model_type="qwen4_exp_text", source_model_type=source_model_type
        )
    return SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_config=SimpleNamespace(hf_config=hf_config),
    )


class TestQwen4ContentFormat(CustomTestCase):
    def _format(self, model_type, chat_template=None):
        manager = TemplateManager()
        manager.load_chat_template(
            _tokenizer_manager(model_type, chat_template), None, "some/model"
        )
        return manager.jinja_template_content_format

    def test_qwen4_without_template_keeps_structured_content(self):
        self.assertEqual(self._format("qwen4_exp"), "openai")

    def test_other_models_without_template_flatten_content(self):
        self.assertEqual(self._format("llama"), "string")

    def test_qwen4_jinja_template_is_detected(self):
        template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        self.assertEqual(self._format("qwen4_exp", template), "string")


class TestQwen4SegmentTokenCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.tokenize = mock.Mock(
            side_effect=lambda text, allow_special: list(map(ord, text))
        )
        tokenizer = SimpleNamespace(tokenize_segment=self.tokenize)
        encoder = SimpleNamespace(
            encode=lambda messages, **kwargs: [
                SimpleNamespace(text=m["content"], allow_special=False)
                for m in messages
            ]
        )
        self.cache = OrderedDict()
        self.chat = object.__new__(OpenAIServingChat)
        self.chat.tokenizer_manager = SimpleNamespace(tokenizer=tokenizer)
        self.chat._qwen4_chat_encoder_cls = lambda tokenizer: encoder
        self.chat._qwen4_encode_kwarg_names = frozenset()
        self.chat._qwen4_segment_token_cache = self.cache
        self.chat._qwen4_segment_token_cache_lock = threading.Lock()
        self.chat._qwen4_segment_token_cache_total_tokens = 0
        patcher = mock.patch.multiple(
            OpenAIServingChat.__module__,
            _QWEN4_SEGMENT_TOKEN_CACHE_MAX_TOKENS=4,
            _QWEN4_SEGMENT_TOKEN_CACHE_MAX_SIZE=2,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _encode(self, *texts):
        return self.chat._encode_qwen4_chat_segments_cached(
            [{"role": "user", "content": text} for text in texts],
            tools=None,
            add_generation_prompt=False,
            template_kwargs={},
        )

    def test_hit_promotes_entry_before_size_eviction(self):
        self._encode("a", "b", "a", "c")
        self.assertEqual(self.tokenize.call_count, 3)
        self.assertEqual([key[0] for key in self.cache], ["a", "c"])
        self.assertEqual(self.chat._qwen4_segment_token_cache_total_tokens, 2)

    def test_exact_budget_segment_evicts_multiple_entries(self):
        self._encode("aa", "bb")
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self._encode("abcd"), list(map(ord, "abcd")))
        self.assertEqual([key[0] for key in self.cache], ["abcd"])
        self.assertEqual(self.chat._qwen4_segment_token_cache_total_tokens, 4)

    def test_oversized_segment_leaves_cache_unchanged(self):
        self._encode("aa", "bb")
        before = self.cache.copy()
        self.assertEqual(self._encode("abcde"), list(map(ord, "abcde")))
        self.assertEqual(self.cache, before)
        self.assertEqual(self.chat._qwen4_segment_token_cache_total_tokens, 4)


class TestQwen4InlineSystemSupport(CustomTestCase):
    """Verify that _resolve_inline_system_support correctly returns True for
    Qwen4 checkpoints without a chat_template, and respects explicit templates."""

    def _make_chat(self, model_type, chat_template=None, chat_template_name=None,
                   source_model_type=None, is_qwen4_tokenizer=False):
        stub = object.__new__(OpenAIServingChat)
        stub.chat_encoding_spec = None
        stub.template_manager = SimpleNamespace(
            chat_template_name=chat_template_name,
            python_chat_template=None,
        )
        stub.tokenizer_manager = _tokenizer_manager(
            model_type,
            chat_template=chat_template,
            source_model_type=source_model_type,
        )
        stub.is_qwen4_tokenizer = is_qwen4_tokenizer
        return stub

    def test_qwen4_exp_without_chat_template_returns_true(self):
        """Qwen4 checkpoints without a Jinja template use encoding_qwen4.py,
        which supports inline system."""
        chat = self._make_chat("qwen4_exp")
        self.assertTrue(chat._resolve_inline_system_support())

    def test_qwen4_moe_without_chat_template_returns_true(self):
        """Qwen4 MoE checkpoints also have no Jinja template."""
        chat = self._make_chat("qwen4_moe")
        self.assertTrue(chat._resolve_inline_system_support())

    def test_qwen4_moe_nested_text_config_without_chat_template_returns_true(self):
        """Nested text_config with qwen4_moe source_model_type is also detected."""
        chat = self._make_chat("custom_multimodal", source_model_type="qwen4_moe")
        self.assertTrue(chat._resolve_inline_system_support())

    def test_llama_without_chat_template_returns_false(self):
        """Non-Qwen4 checkpoints without a template fall through to False."""
        chat = self._make_chat("llama")
        self.assertFalse(chat._resolve_inline_system_support())

    def test_qwen4_exp_with_non_inline_chat_template_returns_false(self):
        """A template that only processes the leading system message does not
        support inline system; detect_inline_system_support returns False."""
        # This template renders only the leading system message and then loops
        # over non-system messages only, so a mid-conversation system message
        # (the sentinel) is silently dropped and never appears in the output.
        template = (
            "{% if messages[0]['role'] == 'system' %}"
            "{{ messages[0]['content'] }}"
            "{% endif %}"
            "{% for m in messages if m['role'] != 'system' %}"
            "{{ m['content'] }}"
            "{% endfor %}"
        )
        chat = self._make_chat("qwen4_exp", chat_template=template)
        self.assertFalse(chat._resolve_inline_system_support())

    def test_qwen4_exp_with_chat_template_name_returns_false(self):
        """An explicit named template disables inline system support."""
        chat = self._make_chat("qwen4_exp", chat_template_name="chatml")
        self.assertFalse(chat._resolve_inline_system_support())

    def test_qwen4_tokenizer_returns_true(self):
        """The Python encoder renders a system turn wherever it appears, so a
        chat template reading it as leading-only cannot decide this."""
        chat = self._make_chat("llama", is_qwen4_tokenizer=True)
        self.assertTrue(chat._resolve_inline_system_support())


class TestQwen4ServingChatAdaptations(CustomTestCase):
    """The request-side thinking resolution and token preservation Qwen4 needs.

    Qwen4's encoder rejects contradictory thinking inputs and turns quoted
    control-token text into the control token itself, so the mappings pinned
    here are the contract the server has to honor.
    """

    def test_reasoning_effort_maps_onto_encoder_tiers(self):
        self.assertEqual(_qwen4_reasoning_effort("medium"), "high")
        self.assertEqual(_qwen4_reasoning_effort("max"), "xhigh")
        self.assertEqual(_qwen4_reasoning_effort("none"), "off")

    def test_reasoning_effort_maps_numbers_onto_encoder_tiers(self):
        self.assertEqual(_qwen4_reasoning_effort(0.0), "off")
        self.assertEqual(_qwen4_reasoning_effort(0.2), "low")
        self.assertEqual(_qwen4_reasoning_effort(0.5), "high")
        self.assertEqual(_qwen4_reasoning_effort(0.8), "xhigh")

    def test_reasoning_effort_rejects_unsupported_values(self):
        for value in ("extreme", 1.0, True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _qwen4_reasoning_effort(value)

    def test_request_effort_becomes_template_kwargs(self):
        request = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "hi"}]
        )
        request.reasoning_effort = "medium"

        _normalize_qwen4_request(request, {})

        self.assertEqual(
            request.chat_template_kwargs,
            {"reasoning_effort": "high", "enable_thinking": True},
        )
        self.assertIsNone(request.reasoning_effort)

    def test_disabled_thinking_outranks_no_effort(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={"enable_thinking": False},
        )

        _normalize_qwen4_request(request, {})

        self.assertEqual(
            request.chat_template_kwargs,
            {"reasoning_effort": "off", "enable_thinking": False},
        )

    def test_conflicting_thinking_settings_are_rejected(self):
        request = ChatCompletionRequest(
            model="x",
            messages=[{"role": "user", "content": "hi"}],
            chat_template_kwargs={
                "enable_thinking": False,
                "reasoning_effort": "high",
            },
        )

        with self.assertRaises(ValueError):
            _normalize_qwen4_request(request, {})

    def _patch_chat(self, reasoning_parser, is_qwen4_tokenizer):
        stub = object.__new__(OpenAIServingChat)
        stub.reasoning_parser = reasoning_parser
        stub.is_qwen4_tokenizer = is_qwen4_tokenizer
        stub.chat_encoding_spec = None
        stub._uses_mistral_common_tokenizer = False
        return stub

    def test_qwen4_parser_keeps_special_tokens(self):
        """</think> delimits the reasoning block; dropping it would splice the block into
        the answer."""
        request = ChatCompletionRequest(model="x", messages=[])

        self._patch_chat("qwen4", False)._patch_reasoning_skip_special_tokens(request)

        self.assertFalse(request.skip_special_tokens)

    def test_other_parser_on_qwen4_tokenizer_keeps_special_tokens(self):
        """The tokenizer's control tokens carry the reasoning block even when a
        different parser reads the stream."""
        request = ChatCompletionRequest(model="x", messages=[])

        self._patch_chat("think", True)._patch_reasoning_skip_special_tokens(request)

        self.assertFalse(request.skip_special_tokens)

    def test_unrelated_parser_without_qwen4_tokenizer_keeps_default(self):
        request = ChatCompletionRequest(model="x", messages=[])

        self._patch_chat("think", False)._patch_reasoning_skip_special_tokens(request)

        self.assertTrue(request.skip_special_tokens)

    def test_qwen4_tokenizer_owns_reasoning_history_without_detector(self):
        """No detector is built for a parser-less Qwen4 server, yet the encoder
        still takes history as reasoning_content; rewrapping would double it."""
        stub = object.__new__(OpenAIServingChat)
        stub.chat_encoding_spec = None
        stub.is_qwen4_tokenizer = True
        stub._reasoning_detector = None
        stub.template_manager = SimpleNamespace(chat_template_name=None)
        stub._template_reads_reasoning_content = False

        self.assertTrue(stub.supports_native_reasoning_history())

    def test_non_qwen4_tokenizer_without_detector_does_not_own_history(self):
        stub = object.__new__(OpenAIServingChat)
        stub.chat_encoding_spec = None
        stub.is_qwen4_tokenizer = False
        stub._reasoning_detector = None
        stub.template_manager = SimpleNamespace(chat_template_name=None)
        stub._template_reads_reasoning_content = False

        self.assertFalse(stub.supports_native_reasoning_history())


if __name__ == "__main__":
    unittest.main()
