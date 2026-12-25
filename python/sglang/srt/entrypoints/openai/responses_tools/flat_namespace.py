# SPDX-License-Identifier: Apache-2.0
"""Flatten client-side Responses namespaces for ordinary function parsers."""

from sglang.srt.entrypoints.openai.responses_tools.beam import (
    flat_namespace_tool_name,
    flatten_response_input,
    flatten_response_tools,
    response_tool_choice,
)


def _item_dict(item):
    return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else item


def _namespace_call(item):
    item = _item_dict(item)
    return (
        isinstance(item, dict)
        and item.get("type") in ("function_call", "custom_tool_call")
        and "namespace" in item
    )


class FlatNamespaceToolAdapter:
    """Reuse flat-name translation without enabling Beam hosted shell tools."""

    def __init__(self):
        self.builtins = {}

    @staticmethod
    def applies(request, previous_items=()):
        if any(tool.type == "namespace" for tool in request.tools):
            return True
        if isinstance(request.input, list) and any(
            _namespace_call(item) for item in request.input
        ):
            return True
        return any(_namespace_call(item) for item in previous_items)

    @classmethod
    def from_request(cls, request, *, tool_call_parser, input_items=None):
        from sglang.srt.entrypoints.openai.protocol import (
            ResponseTool,
            ResponseToolState,
        )

        # A plain function parser cannot load deferred tools. Do not silently
        # expose restricted declarations or enable model-specific hosted tools.
        for tool in request.tools:
            if tool.type in ("shell", "tool_search"):
                raise ValueError(f"{tool.type} is unsupported with flat namespace tools")
            if tool.defer_loading or (
                tool.type == "namespace"
                and any(
                    isinstance(member, dict) and member.get("defer_loading")
                    for member in (tool.tools or [])
                )
            ):
                raise ValueError("Deferred tool loading requires a supported tool_search adapter")

        flat_tools, names = flatten_response_tools(request.tools)
        seen = dict(names)
        for original in input_items or ():
            item = _item_dict(original)
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind in ("tool_search_call", "tool_search_output"):
                raise ValueError("Tool search history requires a supported tool_search adapter")
            if kind not in ("function_call", "custom_tool_call"):
                continue
            name, namespace = item.get("name"), item.get("namespace")
            if not isinstance(name, str) or not name:
                raise ValueError("Client tool calls require a name")
            if namespace is not None and (
                not isinstance(namespace, str) or not namespace
            ):
                raise ValueError("Client tool namespaces require a nonempty name")
            alias = flat_namespace_tool_name(namespace, name)
            public = {"name": name}
            if namespace is not None:
                public["namespace"] = namespace
            if alias in seen and seen[alias] != public:
                raise ValueError(f"Duplicate or colliding historic tool name: {alias!r}")
            seen[alias] = public

        choice = response_tool_choice(request.tool_choice, flat_tools, names)
        translated = request.model_copy(
            update={
                "tools": [ResponseTool.model_validate(tool) for tool in flat_tools],
                "tool_choice": choice,
            }
        )
        translated._tool_state = ResponseToolState(
            public_tools=request.tools,
            public_choice=request.effective_tool_choice(),
            names=names,
        )
        return translated, cls()

    @staticmethod
    def input_item(item):
        return flatten_response_input(item)
