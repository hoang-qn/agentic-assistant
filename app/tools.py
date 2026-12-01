"""Registry of explicitly enabled tools exposed to the assistant agent."""

from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool

AgentTool = BaseTool | Callable[..., Any]


class ToolRegistry:
    """Keep the agent's available tools explicit and reject ambiguous names."""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> AgentTool:
        name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A registered tool must have a non-empty name.")
        if name in self._tools:
            raise ValueError(f"A tool named {name!r} is already registered.")
        self._tools[name] = tool
        return tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def clear(self) -> None:
        self._tools.clear()

    def get_tools(self) -> tuple[AgentTool, ...]:
        return tuple(self._tools.values())


tool_registry = ToolRegistry()
_builtins_loaded = False


def register_tool(tool: AgentTool) -> AgentTool:
    """Register a callable or LangChain tool for future agent runs."""

    return tool_registry.register(tool)


def get_agent_tools() -> tuple[AgentTool, ...]:
    """Return an immutable snapshot of tools enabled for the agent."""

    global _builtins_loaded
    if not _builtins_loaded:
        from app.actions import (
            propose_calendar_event,
            propose_email_draft,
            propose_email_send,
            propose_task_create,
            propose_task_update,
            propose_telegram_notification,
        )
        from app.browser import browser_fill, browser_observe, browser_open, browser_propose_click
        from app.calculator import calculator, simple_interest
        from app.datetime_tools import datetime_tool
        from app.documents import list_uploaded_documents, read_uploaded_document
        from app.fetch import web_fetch
        from app.integrations import (
            calendar_events,
            currency_convert,
            github_releases,
            github_search,
            gmail_read,
            gmail_search,
            task_list,
            weather_lookup,
        )
        from app.knowledge import search_knowledge_base
        from app.memory import forget_user_memory, save_user_memory
        from app.search import web_search

        registered_names = {
            getattr(tool, "name", None) or getattr(tool, "__name__", None)
            for tool in tool_registry.get_tools()
        }
        for builtin in (
            calculator,
            simple_interest,
            datetime_tool,
            web_search,
            web_fetch,
            read_uploaded_document,
            list_uploaded_documents,
            search_knowledge_base,
            save_user_memory,
            forget_user_memory,
            weather_lookup,
            currency_convert,
            github_search,
            github_releases,
            gmail_search,
            gmail_read,
            calendar_events,
            task_list,
            propose_email_send,
            propose_email_draft,
            propose_calendar_event,
            propose_task_create,
            propose_task_update,
            propose_telegram_notification,
            browser_open,
            browser_observe,
            browser_fill,
            browser_propose_click,
        ):
            name = getattr(builtin, "name", None) or getattr(builtin, "__name__", None)
            if name not in registered_names:
                tool_registry.register(builtin)
        _builtins_loaded = True
    return tool_registry.get_tools()
