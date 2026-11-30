"""The model-based tool router is tested separately from agent/tool-loop fakes."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.agent import _select_tools_with_model


class RouterModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.seen = []

    def bind(self, **options):
        assert options["max_tokens"] == 160
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content=self.answer)


@pytest.mark.asyncio
async def test_router_selects_only_named_available_tool_with_history() -> None:
    model = RouterModel('{"tools": ["calculator"]}')
    tools = [
        SimpleNamespace(name="calculator", description="Calculate numbers"),
        SimpleNamespace(name="web_search", description="Search current pages"),
    ]
    selected, routed = await _select_tools_with_model(
        model,
        "Tính 2 + 2",
        tools,
        [{"role": "user", "content": "Tôi cần tính toán", "status": "complete"}],
        allow_memory_write=False,
    )
    assert routed is True
    assert [item.name for item in selected] == ["calculator"]
    assert "Tôi cần tính toán" in model.seen[0][1][1]


@pytest.mark.asyncio
async def test_router_can_select_configured_mcp_tool_by_user_intent() -> None:
    model = RouterModel('{"tools": ["mcp_hr_search_policy"]}')
    tools = [
        SimpleNamespace(name="mcp_hr_search_policy", description="Search the HR policy library"),
        SimpleNamespace(name="calculator", description="Calculate numbers"),
    ]
    selected, routed = await _select_tools_with_model(
        model, "Tìm chính sách nghỉ phép của nhân viên", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [item.name for item in selected] == ["mcp_hr_search_policy"]


@pytest.mark.asyncio
async def test_router_rejects_unknown_name_and_uses_safe_fallback() -> None:
    model = RouterModel('{"tools": ["invented_tool"]}')
    tools = [SimpleNamespace(name="calculator", description="Calculate")]
    selected, routed = await _select_tools_with_model(
        model, "Tính 2 + 2", tools, [], allow_memory_write=False
    )
    assert routed is False
    assert [item.name for item in selected] == ["calculator"]


@pytest.mark.asyncio
async def test_router_cannot_offer_memory_write_without_current_turn_permission() -> None:
    model = RouterModel('{"tools": []}')
    tools = [
        SimpleNamespace(name="save_user_memory", description="Save memory"),
        SimpleNamespace(name="calculator", description="Calculate"),
    ]
    selected, routed = await _select_tools_with_model(
        model, "Xin chào", tools, [], allow_memory_write=False
    )
    assert routed is True
    assert selected == []
    assert "save_user_memory" not in model.seen[0][1][1]
