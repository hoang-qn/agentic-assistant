"""Model-based tool selection contract and intent coverage."""

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import agent
from app.agent import _select_tools_with_model
from app.config import Settings


class RouterModel:
    def __init__(self, answer: str | list[str]) -> None:
        self.answers = [answer] if isinstance(answer, str) else list(answer)
        self.seen = []

    def bind(self, **options):
        assert options["max_tokens"] in {120, 240}
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        return AIMessage(content=self.answers.pop(0))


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


@pytest.mark.asyncio
async def test_router_corrects_document_search_for_assistant_capabilities() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tìm tài liệu.","clarification_question":null}',
        '{"tools":[]}',
    ])
    tools = [SimpleNamespace(
        name="search_knowledge_base", description="Search uploaded document contents."
    )]

    selected, routed, plan = await _select_tools_with_model(
        model, "Bạn có những chức năng gì?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert selected == []
    assert plan.action == "answer"
    assert plan.source == "route_reviewed"
    assert len(model.seen) == 2
    assert "assistant's own capabilities" in model.seen[1][0][1]


@pytest.mark.asyncio
async def test_router_keeps_document_search_when_question_is_about_file_contents() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tìm trong tài liệu.","clarification_question":null}',
        '{"tools":["search_knowledge_base"]}',
    ])
    tools = [SimpleNamespace(
        name="search_knowledge_base", description="Search uploaded document contents."
    )]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tài liệu tôi tải lên nói về gì?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["search_knowledge_base"]
    assert plan.action == "use_tools"


@pytest.mark.asyncio
async def test_router_replaces_document_search_with_web_for_changing_fact() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tìm tài liệu.","clarification_question":null}',
        '{"tools":["web_search"]}',
    ])
    tools = [
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded documents."),
        SimpleNamespace(name="web_search", description="Search current public web pages."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Giá vàng hôm nay là bao nhiêu?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["web_search"]
    assert plan.action == "use_tools"
    assert plan.source == "route_reviewed"


@pytest.mark.asyncio
async def test_router_replaces_irrelevant_rag_with_datetime_tool() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tra cứu tài liệu.","clarification_question":null}',
        '{"tools":["datetime_tool"]}',
    ])
    tools = [
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded files."),
        SimpleNamespace(
            name="datetime_tool", description="Get current local time and convert timezones."
        ),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Bây giờ là mấy giờ?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["datetime_tool"]
    assert plan.source == "route_reviewed"
    assert '"datetime_tool"' in model.seen[1][1][1]


@pytest.mark.asyncio
async def test_router_replaces_web_with_document_search_for_file_question() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["web_search"],'
        '"plan":"Tìm web.","clarification_question":null}',
        '{"tools":["search_knowledge_base"]}',
    ])
    tools = [
        SimpleNamespace(name="web_search", description="Search current public web pages."),
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded documents."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tóm tắt tài liệu tôi vừa tải lên", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["search_knowledge_base"]
    assert plan.source == "route_reviewed"


@pytest.mark.asyncio
async def test_router_review_preserves_multiple_sources_for_comparison() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["web_search","search_knowledge_base"],'
        '"plan":"Đối chiếu.","clarification_question":null}',
        '{"tools":["web_search","search_knowledge_base"]}',
    ])
    tools = [
        SimpleNamespace(name="web_search", description="Search public web pages."),
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded documents."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Đối chiếu chính sách trong file tôi tải lên với quy định mới trên web",
        tools, [], allow_memory_write=False,
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["web_search", "search_knowledge_base"]
    assert plan.action == "use_tools"


@pytest.mark.asyncio
async def test_router_ignores_invalid_review_and_keeps_valid_first_route() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tra cứu tài liệu.","clarification_question":null}',
        '{"tools":["invented_tool"]}',
    ])
    tools = [SimpleNamespace(
        name="search_knowledge_base", description="Search uploaded documents."
    )]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tài liệu nói gì?", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["search_knowledge_base"]
    assert plan.source == "model"


@pytest.mark.asyncio
async def test_route_review_preserves_non_evidence_tool() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["calculator","search_knowledge_base"],'
        '"plan":"Tính và tra cứu.","clarification_question":null}',
        '{"tools":["calculator","web_search"]}',
    ])
    tools = [
        SimpleNamespace(name="calculator", description="Evaluate arithmetic."),
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded files."),
        SimpleNamespace(name="web_search", description="Search public current prices."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tìm giá hiện tại rồi tính tổng", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["calculator", "web_search"]
    assert plan.source == "route_reviewed"
    assert "calculator" in model.seen[1][1][1].split("Available read-only tools:")[1]


@pytest.mark.asyncio
async def test_route_review_cannot_add_non_evidence_action() -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["web_search"],'
        '"plan":"Tra cứu web.","clarification_question":null}',
        '{"tools":["propose_email_send"]}',
    ])
    tools = [
        SimpleNamespace(name="web_search", description="Search public pages."),
        SimpleNamespace(name="propose_email_send", description="Propose sending an email."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model, "Tìm tin mới", tools, [], allow_memory_write=False
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["web_search"]
    assert plan.source == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize("review", [
    '{"tools":["search_knowledge_base"]}',
    '{"tools":["unknown_tool"]}',
])
async def test_explicit_web_request_cannot_be_routed_to_rag(review) -> None:
    model = RouterModel([
        '{"action":"use_tools","tools":["search_knowledge_base"],'
        '"plan":"Tìm tài liệu.","clarification_question":null}',
        review,
    ])
    tools = [
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded files."),
        SimpleNamespace(name="web_search", description="Search current public web pages."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Tìm kiếm trên web giá vàng SJC ngày hôm nay là bao nhiêu",
        tools, [], allow_memory_write=False,
    )

    assert routed is True
    assert [tool.name for tool in selected] == ["web_search"]
    assert plan.source == "explicit_source_request"


@pytest.mark.asyncio
async def test_explicit_web_request_survives_router_failure() -> None:
    model = RouterModel("not valid JSON")
    tools = [
        SimpleNamespace(name="search_knowledge_base", description="Search uploaded files."),
        SimpleNamespace(name="web_search", description="Search current public web pages."),
    ]

    selected, routed, plan = await _select_tools_with_model(
        model,
        "Tìm trên web giá vàng SJC hôm nay",
        tools, [], allow_memory_write=False,
    )

    assert routed is False
    assert [tool.name for tool in selected] == ["web_search"]
    assert plan.source == "explicit_source_request"


class RoutedConversationModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "test-routed-conversation"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        system = str(messages[0].content)
        if "intent-aware tool selector" in system:
            answer = (
                '{"action":"use_tools","tools":["search_knowledge_base"],'
                '"plan":"Tra cứu tài liệu.","clarification_question":null}'
            )
        elif "Independently check" in system:
            answer = '{"tools":[]}'
        else:
            answer = "Mình có thể trò chuyện, tra cứu web và hỏi đáp tài liệu."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])


@pytest.mark.asyncio
async def test_corrected_route_skips_automatic_document_search_in_chat(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: RoutedConversationModel())
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        database_path=str(tmp_path / "chat.db"),
        upload_dir=str(tmp_path / "uploads"),
    )
    events = [
        event async for event in agent.stream_conversation_response(
            "Bạn có chức năng gì?", settings, "cloud",
            thread_id=str(uuid.uuid4()), database_path=settings.database_path,
            history=[], user_message_id=str(uuid.uuid4()),
            assistant_message_id=str(uuid.uuid4()),
        )
    ]

    routes = [event.data for event in events if event.event == "route"]
    tools = [event.data for event in events if event.event == "tool"]
    answer = "".join(event.data["text"] for event in events if event.event == "token")
    assert routes[-1]["source"] == "route_reviewed"
    assert routes[-1]["tools"] == []
    assert tools == []
    assert "trò chuyện" in answer
