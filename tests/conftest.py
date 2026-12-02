"""Shared test fixtures for isolating the agent stage under test."""

import pytest

from app import agent
from app.config import Settings

# Test imports create the module-level ASGI app. Never load a developer's private
# .env while collecting tests; individual tests provide their own settings.
Settings.model_config["env_file"] = None


@pytest.fixture
def without_tool_router(monkeypatch):
    """Exercise the agent/tool loop without consuming a scripted model turn in routing.

    Tool routing has its own focused tests. The older agent tests script only the
    answer/tool loop, so the router must not consume their first scripted response.
    """

    async def use_available_tools(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del max_tool_selections
        candidates = [
            item for item in tools
            if getattr(item, "name", None) not in {
                "read_uploaded_document", "list_uploaded_documents", "search_knowledge_base"
            }
            and (
                allow_memory_write or getattr(item, "name", None) not in {
                    "save_user_memory", "forget_user_memory"
                }
            )
        ]
        return candidates, True

    monkeypatch.setattr(agent, "_select_tools_with_model", use_available_tools)
