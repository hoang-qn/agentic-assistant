"""Model-based tool selection contract and intent coverage."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.agent import _select_tools_with_model


class RouterModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.seen = []

    def bind(self, **options):
        assert options["max_tokens"] == 240
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content=self.answer)


@pytest.mark.asyncio
async def test_router_selects_tool_from_semantic_description_and_context() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["calculator"],"plan":"Tính biểu thức.",'
        '"clarification_question":null}'
    )
    tools = [
        SimpleNamespace(
            name="calculator",
            description="Safely evaluate arithmetic expressions.",
            args_schema=None,
        ),
        SimpleNamespace(
            name="web_search",
            description="Search public Internet pages for current information.",
            args_schema=None,
        ),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Tính 2 + 2",
        tools,
        [{"role": "user", "content": "Tôi cần tính toán", "status": "complete"}],
        allow_memory_write=False,
    )

    assert routed is True
    assert [item.name for item in selected] == ["calculator"]
    assert plan.action == "use_tools"
    assert plan.plan == "Tính biểu thức."
    assert "Tôi cần tính toán" in model.seen[0][1][1]
    assert "Search public Internet pages" in model.seen[0][1][1]


@pytest.mark.asyncio
async def test_router_can_choose_configured_mcp_tool_from_natural_language() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["mcp_hr_search_policy"],'
        '"plan":"Tra cứu chính sách nghỉ phép.","clarification_question":null}'
    )
    tools = [
        SimpleNamespace(
            name="mcp_hr_search_policy",
            description="Search the connected HR policy library for employee policies.",
            args_schema=None,
        ),
        SimpleNamespace(
            name="calculator", description="Evaluate arithmetic.", args_schema=None
        ),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Can you look up how much paid leave employees get?",
        tools,
        [],
        allow_memory_write=False,
    )

    assert routed is True
    assert [item.name for item in selected] == ["mcp_hr_search_policy"]
    assert plan.action == "use_tools"


@pytest.mark.asyncio
async def test_router_falls_back_to_main_model_when_plan_is_invalid() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["invented_tool"],"plan":"Tính.",'
        '"clarification_question":null}'
    )
    tools = [SimpleNamespace(name="calculator", description="Calculate.", args_schema=None)]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tính 2 + 2", tools, [], allow_memory_write=False
    )

    assert routed is False
    assert [item.name for item in selected] == ["calculator"]
    assert plan.action == "use_tools"
    assert plan.needs_clarification is False
    assert plan.source == "router_fallback"


@pytest.mark.asyncio
async def test_router_does_not_expose_memory_write_without_current_turn_permission() -> None:
    model = RouterModel(
        '{"action":"answer","tools":[],"plan":"Chào lại người dùng.",'
        '"clarification_question":null}'
    )
    tools = [
        SimpleNamespace(name="save_user_memory", description="Save an approved memory."),
        SimpleNamespace(name="calculator", description="Calculate."),
    ]

    selected, routed, _plan = await _select_tools_with_model(
        model, "Xin chào", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert selected == []
    assert "save_user_memory" not in model.seen[0][1][1]


@pytest.mark.asyncio
async def test_router_requests_clarification_without_running_tools() -> None:
    model = RouterModel(
        '{"action":"clarify","tools":[],"plan":"Thiếu thông tin.","'
        'clarification_question":"Bạn muốn tra cứu trên web hay trong tài liệu đã tải lên?"}'
    )
    tools = [
        SimpleNamespace(
            name="web_search", description="Search public web pages.", args_schema=None
        ),
        SimpleNamespace(
            name="search_knowledge_base",
            description="Search uploaded documents.",
            args_schema=None,
        ),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tìm giúp tôi", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert selected == []
    assert plan.needs_clarification is True
    assert plan.clarification_question.startswith("Bạn muốn tra cứu")


@pytest.mark.asyncio
async def test_router_can_answer_a_document_correction_without_searching_rag() -> None:
    model = RouterModel(
        '{"action":"answer","tools":[],"plan":"Phản hồi nội dung đính chính.",'
        '"clarification_question":null}'
    )
    tools = [
        SimpleNamespace(
            name="search_knowledge_base", description="Search files the user uploaded."
        ),
        SimpleNamespace(name="web_search", description="Search public web pages."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Bạn đang nhầm sang tài liệu số 2 đó.",
        tools,
        [{
            "role": "assistant",
            "content": "Tài liệu 1 nói về dự án.",
            "status": "complete",
        }],
        allow_memory_write=False,
    )

    assert routed is True
    assert selected == []
    assert plan.action == "answer"


@pytest.mark.asyncio
async def test_router_can_choose_document_inventory_for_an_indirect_question() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["list_uploaded_documents"],'
        '"plan":"Liệt kê các tệp hiện có.","clarification_question":null}'
    )
    tools = [
        SimpleNamespace(
            name="list_uploaded_documents",
            description="List the current user's files with filename and indexing status.",
            args_schema=None,
        ),
        SimpleNamespace(
            name="search_knowledge_base", description="Search the contents of uploaded files."
        ),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "What files can I ask you about?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["list_uploaded_documents"]
    assert plan.action == "use_tools"


@pytest.mark.asyncio
async def test_router_can_select_tools_across_capability_areas() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["web_search","search_knowledge_base"],'
        '"plan":"Đối chiếu thông tin trên web với tài liệu tải lên.",'
        '"clarification_question":null}'
    )
    tools = [
        SimpleNamespace(name="web_search", description="Search public sources."),
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded files."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Compare the public guidance with what my uploaded handbook says.",
        tools,
        [],
        allow_memory_write=False,
    )

    assert routed is True
    assert {tool.name for tool in selected} == {"web_search", "search_knowledge_base"}
    assert plan.action == "use_tools"


@pytest.mark.asyncio
async def test_router_sees_connected_tools_without_keyword_prefiltering() -> None:
    model = RouterModel(
        '{"action":"use_tools","tools":["calendar_events"],'
        '"plan":"Xem các sự kiện sắp tới.", "clarification_question":null}'
    )
    tools = [
        SimpleNamespace(
            name="calendar_events", description="List events in the connected calendar."
        )
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Show me what's coming up next week",
        tools,
        [],
        allow_memory_write=False,
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["calendar_events"]
    assert plan.action == "use_tools"
    assert '"calendar_events"' in model.seen[0][1][1]
