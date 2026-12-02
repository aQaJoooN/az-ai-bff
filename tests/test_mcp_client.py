"""Tests for MCPClient, _fix_tool_args, run_agentic_analysis, and the analyze route agentic fork."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from az_ai_bff.app import create_app
from az_ai_bff.config import Settings
from az_ai_bff.mcp_client import AgenticLoopError, MCPClient, _fix_tool_args, run_agentic_analysis


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

BUILD_URL = (
    "https://stageazure.asax.ir/tfs/AsaProjects"
    "/967834e8-8a18-4a43-88aa-02bd7f158589/_build/results?buildId=1116401"
)
_API_BASE = (
    "https://stageazure.asax.ir/tfs/AsaProjects"
    "/967834e8-8a18-4a43-88aa-02bd7f158589/_apis"
)
AUTH = {"Authorization": "Bearer secret"}

_BUILD_DETAIL = {
    "definition": {"id": 42},
    "_links": {"timeline": {"href": f"{_API_BASE}/build/builds/1116401/timeline"}},
    "status": "completed",
}
_TIMELINE = {
    "records": [
        {
            "type": "Task",
            "result": "failed",
            "name": "Compile",
            "log": {"id": 7, "url": f"{_API_BASE}/build/builds/1116401/logs/7"},
        }
    ]
}
_LOG_TEXT = "step 1 ok\nerror: build failed\nstep 3 ok"

_TOOLS_RESPONSE = {
    "tools": [
        {
            "name": "get_pipeline_run_yaml",
            "description": "Get the expanded YAML for a pipeline run",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "runId": {"type": "integer", "description": "Run ID"},
                    "projectId": {"type": "string", "description": "Project"},
                },
                "required": ["runId"],
            },
        },
        {
            "name": "list_pipeline_runs",
            "description": "List recent runs for a pipeline",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pipelineId": {"type": "integer"},
                    "top": {"type": "integer"},
                    "orderBy": {"type": "string"},
                },
                "required": ["pipelineId", "top", "orderBy"],
            },
        },
    ]
}

_DEFAULT_SYSTEM_PROMPT = Settings(
    trusted_proxy_addresses=["127.0.0.1"],
    backend_url="http://ai.test/chat",
    backend_model="m",
    response_timeout_seconds=30,
    azure_token="tok",
).analyze_system_prompt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mcp_rpc_response(result: object) -> httpx.Response:
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result})


def _mcp_tool_response(text: str, is_error: bool = False) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
            },
        },
    )


def _ai_stop_response(answer: str) -> dict:
    """Minimal AI response with finish_reason=stop."""
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": answer, "reasoning_content": ""},
            }
        ]
    }


def _ai_tool_call_response(tool_name: str, arguments: dict, call_id: str = "tc1") -> dict:
    """Minimal AI response with finish_reason=tool_calls."""
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
            }
        ]
    }


def _azure_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/builds/1116401") and "timeline" not in path and "logs" not in path:
        return httpx.Response(200, json=_BUILD_DETAIL)
    if "timeline" in path:
        return httpx.Response(200, json=_TIMELINE)
    if path.endswith("/logs/7"):
        return httpx.Response(200, text=_LOG_TEXT)
    if "tags" in path:
        return httpx.Response(200, json=[])
    return httpx.Response(404)


def _make_settings(
    mcp_enabled: bool = False,
    mcp_url: str | None = None,
    mcp_token: str | None = None,
) -> Settings:
    return Settings(
        trusted_proxy_addresses=["127.0.0.1"],
        access_credential="secret",
        backend_url="http://ai.test/v1/chat/completions",
        backend_model="test-model",
        response_timeout_seconds=30,
        azure_token="valid-pat",
        require_client_signature=False,
        mcp_enabled=mcp_enabled,
        mcp_url=mcp_url or ("http://mcp.test:8888" if mcp_enabled else None),
        mcp_token=mcp_token,
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def test_mcp_disabled_by_default() -> None:
    s = _make_settings()
    assert s.mcp_enabled is False
    assert s.mcp_url is None
    assert s.mcp_token is None


def test_mcp_enabled_requires_url() -> None:
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="mcp_url is required"):
        Settings(
            trusted_proxy_addresses=["127.0.0.1"],
            backend_url="http://ai.test/chat",
            backend_model="m",
            response_timeout_seconds=30,
            azure_token="tok",
            mcp_enabled=True,
            mcp_url=None,
        )


def test_mcp_token_stored_as_secret() -> None:
    s = _make_settings(mcp_enabled=True, mcp_token="my-tok")
    assert s.mcp_token.get_secret_value() == "my-tok"


def test_blank_mcp_token_treated_as_none() -> None:
    s = _make_settings(mcp_enabled=True, mcp_token="   ")
    assert s.mcp_token is None


# ---------------------------------------------------------------------------
# _fix_tool_args — Layer 1: named aliases
# ---------------------------------------------------------------------------

# Declared IDs used across all _fix_tool_args tests.
_DECLARED = {"projectId": "proj-guid", "runId": 1244924, "pipelineId": 7426}


def test_fix_named_runid_truncated() -> None:
    fixed, corrections = _fix_tool_args("get_pipeline_run", {"runId": 1244}, _DECLARED)
    assert fixed["runId"] == 1244924
    assert len(corrections) == 1
    assert "runId" in corrections[0]
    assert "1244924" in corrections[0]


def test_fix_named_buildid_truncated() -> None:
    fixed, corrections = _fix_tool_args("get_failed_tasks", {"buildId": 1244}, _DECLARED)
    assert fixed["buildId"] == 1244924
    assert len(corrections) == 1
    assert "buildId" in corrections[0]
    assert "1244924" in corrections[0]


def test_fix_named_pipelineid_truncated() -> None:
    fixed, corrections = _fix_tool_args("list_pipeline_runs", {"pipelineId": 74}, _DECLARED)
    assert fixed["pipelineId"] == 7426
    assert len(corrections) == 1
    assert "pipelineId" in corrections[0]


def test_fix_named_definitionid_truncated() -> None:
    """definitionId is an alias for pipelineId used by get_pipeline_definition."""
    fixed, corrections = _fix_tool_args("get_pipeline_definition", {"definitionId": 742}, _DECLARED)
    assert fixed["definitionId"] == 7426
    assert len(corrections) == 1
    assert "definitionId" in corrections[0]
    assert "7426" in corrections[0]


def test_fix_named_already_correct_is_noop() -> None:
    args = {"buildId": 1244924, "logId": 7}
    fixed, corrections = _fix_tool_args("get_task_log", args, _DECLARED)
    assert fixed == args
    assert corrections == []


def test_fix_no_declared_ids_is_noop() -> None:
    args = {"runId": 999, "pipelineId": 1}
    fixed, corrections = _fix_tool_args("some_tool", args, {})
    assert fixed == args
    assert corrections == []


# ---------------------------------------------------------------------------
# _fix_tool_args — Layer 2: prefix heuristic
# ---------------------------------------------------------------------------

def test_heuristic_catches_unknown_alias() -> None:
    """An unrecognised argument name that is a prefix of a declared ID is corrected."""
    # 'definitionId' is now in Layer 1, so use a hypothetical unknown alias.
    args = {"someUnknownRunAlias": 1244}
    fixed, corrections = _fix_tool_args("future_tool", args, _DECLARED)
    assert fixed["someUnknownRunAlias"] == 1244924
    assert len(corrections) == 1
    assert "1244924" in corrections[0]


def test_heuristic_catches_definition_id_prefix() -> None:
    """definitionId=742 is a prefix of pipelineId=7426 — heuristic must catch it
    even if the named map didn't exist (validate the heuristic independently)."""
    # Remove 'definitionId' from named map by using a declared dict with no pipelineId,
    # forcing the heuristic path for a custom key.
    declared_run_only = {"projectId": "p", "runId": 1244924}
    args = {"customRunField": 1244}
    fixed, corrections = _fix_tool_args("tool", args, declared_run_only)
    assert fixed["customRunField"] == 1244924
    assert corrections


def test_heuristic_ignores_small_integers() -> None:
    """Values with fewer than 3 digits must never be treated as truncated IDs."""
    # logId=7 — single digit, must not be matched against 7426
    args = {"logId": 7}
    fixed, corrections = _fix_tool_args("get_task_log", args, _DECLARED)
    assert fixed["logId"] == 7
    assert corrections == []


def test_heuristic_ignores_non_prefix_integers() -> None:
    """An integer that is not a prefix of any declared ID must not be touched."""
    args = {"someCount": 999}  # 999 is not a prefix of 1244924 or 7426
    fixed, corrections = _fix_tool_args("tool", args, _DECLARED)
    assert fixed["someCount"] == 999
    assert corrections == []


def test_heuristic_ignores_string_values() -> None:
    """Non-integer arguments must never be matched by the heuristic."""
    args = {"ref": "124"}  # string "124" — not an int, must not be touched
    fixed, corrections = _fix_tool_args("tool", args, _DECLARED)
    assert fixed["ref"] == "124"
    assert corrections == []


def test_named_layer_takes_priority_over_heuristic() -> None:
    """When a key is in the named map, the heuristic must not fire a second correction."""
    # buildId=1244 is handled by Layer 1; Layer 2 must not add a duplicate correction.
    _, corrections = _fix_tool_args("get_failed_tasks", {"buildId": 1244}, _DECLARED)
    assert len(corrections) == 1


# ---------------------------------------------------------------------------
# MCPClient.list_tools
# ---------------------------------------------------------------------------

def test_list_tools_returns_openai_format() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _mcp_rpc_response(_TOOLS_RESPONSE)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.list_tools()

    tools = asyncio.run(run())
    assert len(tools) == 2
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "get_pipeline_run_yaml"
    assert "parameters" in tools[0]["function"]


def test_list_tools_returns_empty_on_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.list_tools()

    assert asyncio.run(run()) == []


# ---------------------------------------------------------------------------
# MCPClient.call_tool
# ---------------------------------------------------------------------------

def test_call_tool_returns_text_on_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _mcp_tool_response("trigger:\n  - main")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.call_tool("get_pipeline_run_yaml", {"runId": 1})

    assert "trigger:" in asyncio.run(run())


def test_call_tool_returns_error_string_on_mcp_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _mcp_tool_response("Only available for Azure DevOps Services", is_error=True)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.call_tool("get_me", {})

    assert "[tool error:" in asyncio.run(run())


def test_call_tool_returns_error_string_on_network_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.call_tool("get_pipeline_run_yaml", {"runId": 1})

    assert "[tool error:" in asyncio.run(run())


def test_call_tool_returns_error_string_on_http_500() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await mc.call_tool("get_pipeline_run_yaml", {"runId": 1})

    assert "[tool error:" in asyncio.run(run())


# ---------------------------------------------------------------------------
# MCPClient auth headers
# ---------------------------------------------------------------------------

def test_bearer_token_sent_when_configured() -> None:
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.headers.get("Authorization", ""))
        return _mcp_rpc_response(_TOOLS_RESPONSE)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test", token="tok-123")
            await mc.list_tools()

    asyncio.run(run())
    assert captured[0] == "Bearer tok-123"


def test_no_auth_header_when_no_token() -> None:
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.headers.get("Authorization", ""))
        return _mcp_rpc_response(_TOOLS_RESPONSE)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test", token=None)
            await mc.list_tools()

    asyncio.run(run())
    assert captured[0] == ""


# ---------------------------------------------------------------------------
# run_agentic_analysis
# ---------------------------------------------------------------------------

def test_agentic_single_round_no_tool_calls() -> None:
    """AI answers immediately without calling any tools."""
    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            return _mcp_rpc_response(_TOOLS_RESPONSE)
        return httpx.Response(200, json=_ai_stop_response("## Problem\nRoot cause.\n## Solution\n1. Fix it.\n## Summary\nFixed."))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await run_agentic_analysis(
                error_logs="error: build failed",
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    result = asyncio.run(run())
    assert "Problem" in result
    assert "Solution" in result


def test_agentic_one_tool_call_then_stop() -> None:
    """AI calls one tool, gets result, then produces final answer."""
    call_sequence: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            call_sequence.append(body.get("params", {}).get("name", ""))
            return _mcp_tool_response("trigger:\n  - main\nsteps:\n  - script: echo hello")
        if len(call_sequence) == 0:
            return httpx.Response(200, json=_ai_tool_call_response("get_pipeline_run_yaml", {"runId": 1}))
        return httpx.Response(200, json=_ai_stop_response("## Problem\nFound via YAML.\n## Solution\n1. Fix.\n## Summary\nDone."))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await run_agentic_analysis(
                error_logs="error: nuget restore failed",
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    result = asyncio.run(run())
    assert "get_pipeline_run_yaml" in call_sequence
    assert "Problem" in result


def test_agentic_raises_on_ai_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            return _mcp_rpc_response(_TOOLS_RESPONSE)
        raise httpx.ConnectError("refused")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            await run_agentic_analysis(
                error_logs="error: build failed",
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    with pytest.raises(AgenticLoopError):
        asyncio.run(run())


def test_agentic_tool_error_does_not_abort_loop() -> None:
    """A tool failure is embedded as an error string — the AI still gets a response."""
    ai_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return httpx.Response(503)
        ai_calls["n"] += 1
        if ai_calls["n"] == 1:
            return httpx.Response(200, json=_ai_tool_call_response("get_pipeline_run_yaml", {"runId": 1}))
        return httpx.Response(200, json=_ai_stop_response("## Problem\nTool failed but I answered.\n## Solution\n1. Fix.\n## Summary\nDone."))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await run_agentic_analysis(
                error_logs="error: build failed",
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    assert "Problem" in asyncio.run(run())


def test_agentic_id_correction_appears_in_tool_result() -> None:
    """When the AI uses a wrong ID the correction notice must be prepended to the
    tool result message so the AI sees it in the conversation history."""
    DECLARED_RUN_ID = 1244924
    user_message = (
        "CRITICAL: when calling MCP tools use ONLY these exact values\n"
        f'MCP:{{"projectId":"proj-1","runId":"{DECLARED_RUN_ID}","pipelineId":"42"}}\n'
        "Some log text here."
    )

    captured_messages: list[list[dict]] = []
    ai_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("timeline data here")
        ai_calls["n"] += 1
        captured_messages.append(json.loads(request.content)["messages"])
        if ai_calls["n"] == 1:
            return httpx.Response(
                200,
                json=_ai_tool_call_response(
                    "get_failed_tasks",
                    {"projectId": "proj-1", "buildId": 1244},  # truncated — should be 1244924
                ),
            )
        return httpx.Response(200, json=_ai_stop_response("## Problem\nFixed.\n## Solution\n1. Done.\n## Summary\nOK."))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await run_agentic_analysis(
                error_logs=user_message,
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    result = asyncio.run(run())
    assert "Problem" in result

    assert len(captured_messages) >= 2, "expected at least two AI calls"
    tool_messages = [m for m in captured_messages[1] if m.get("role") == "tool"]
    assert tool_messages, "expected a tool result message in the second AI call"
    tool_content = tool_messages[0]["content"]
    assert "BFF correction" in tool_content
    assert str(DECLARED_RUN_ID) in tool_content
    assert "1244" in tool_content
    # MCP result must still be present after the correction prefix
    assert "timeline data here" in tool_content


def test_agentic_definitionid_correction_appears_in_tool_result() -> None:
    """definitionId truncation (742 instead of 7426) must be caught and corrected."""
    DECLARED_PIPELINE_ID = 7426
    user_message = (
        "CRITICAL: when calling MCP tools use ONLY these exact values\n"
        f'MCP:{{"projectId":"proj-1","runId":"1245181","pipelineId":"{DECLARED_PIPELINE_ID}"}}\n'
        "Some log text here."
    )

    captured_messages: list[list[dict]] = []
    ai_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("definition data here")
        ai_calls["n"] += 1
        captured_messages.append(json.loads(request.content)["messages"])
        if ai_calls["n"] == 1:
            return httpx.Response(
                200,
                json=_ai_tool_call_response(
                    "get_pipeline_definition",
                    {"projectId": "proj-1", "definitionId": 742},  # truncated — should be 7426
                ),
            )
        return httpx.Response(200, json=_ai_stop_response("## Problem\nFixed.\n## Solution\n1. Done.\n## Summary\nOK."))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            mc = MCPClient(client, "http://mcp.test")
            return await run_agentic_analysis(
                error_logs=user_message,
                mcp_client=mc,
                ai_base_url="http://ai.test/v1/chat/completions",
                ai_model="test-model",
                ai_credential="",
                http_client=client,
                system_prompt=_DEFAULT_SYSTEM_PROMPT,
            )

    result = asyncio.run(run())
    assert "Problem" in result

    assert len(captured_messages) >= 2, "expected at least two AI calls"
    tool_messages = [m for m in captured_messages[1] if m.get("role") == "tool"]
    assert tool_messages, "expected a tool result message in the second AI call"
    tool_content = tool_messages[0]["content"]
    assert "BFF correction" in tool_content
    assert str(DECLARED_PIPELINE_ID) in tool_content
    assert "742" in tool_content
    assert "definition data here" in tool_content


# ---------------------------------------------------------------------------
# Integration: analyze route — mcp_enabled=false (standard path)
# ---------------------------------------------------------------------------

def test_analyze_standard_path_unchanged_when_mcp_disabled() -> None:
    """With mcp_enabled=false the route behaves exactly as before."""
    ai_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        ai_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"answer": "The standard path analysis found the root cause in the build configuration and suggests the following remediation steps."})

    settings = _make_settings(mcp_enabled=False)
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("**Elapsed:**")
    assert body["answer"].endswith("the following remediation steps.")
    assert isinstance(body["elapsed_seconds"], float)
    assert not any("tools" in p for p in ai_payloads)


# ---------------------------------------------------------------------------
# Integration: analyze route — mcp_enabled=true (agentic path)
# ---------------------------------------------------------------------------

def test_analyze_agentic_path_sends_tools_to_ai() -> None:
    """With mcp_enabled=true the AI request includes the MCP tool catalogue."""
    ai_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("yaml content here")
        ai_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=_ai_stop_response("## Problem\nThe build failed due to a network error connecting to the Docker registry.\n## Solution\n1. Check the agent firewall rules and retry the pipeline run.\n## Summary\nNetwork timeout caused the push to fail — fix connectivity and retry."),
        )

    settings = _make_settings(mcp_enabled=True, mcp_url="http://mcp.test:8888")
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert response.status_code == 200
    assert response.json()["answer"] != ""
    assert any("tools" in p for p in ai_payloads)


def test_analyze_agentic_path_returns_502_on_ai_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("ok")
        return httpx.Response(503)

    settings = _make_settings(mcp_enabled=True, mcp_url="http://mcp.test:8888")
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert response.status_code == 502
    assert response.json()["code"] == "ai_backend_error"


def test_analyze_agentic_path_sends_mcp_token() -> None:
    """When mcp_token is set, the MCP server receives an Authorization header."""
    mcp_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        if "mcp.test" in request.url.host:
            mcp_auth.append(request.headers.get("Authorization", ""))
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("ok")
        return httpx.Response(200, json=_ai_stop_response("## Problem\nThe build failed due to a network error connecting to the Docker registry.\n## Solution\n1. Check the agent firewall rules and retry the pipeline run.\n## Summary\nNetwork timeout caused the push to fail — fix connectivity and retry."))

    settings = _make_settings(mcp_enabled=True, mcp_url="http://mcp.test:8888", mcp_token="mcp-secret")
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert any("Bearer mcp-secret" in h for h in mcp_auth)


def test_analyze_agentic_path_no_auth_header_when_no_token() -> None:
    mcp_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        if "mcp.test" in request.url.host:
            mcp_auth.append(request.headers.get("Authorization", ""))
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("ok")
        return httpx.Response(200, json=_ai_stop_response("## Problem\nThe build failed due to a network error connecting to the Docker registry.\n## Solution\n1. Check the agent firewall rules and retry the pipeline run.\n## Summary\nNetwork timeout caused the push to fail — fix connectivity and retry."))

    settings = _make_settings(mcp_enabled=True, mcp_url="http://mcp.test:8888", mcp_token=None)
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert all(h == "" for h in mcp_auth)


def test_analyze_agentic_path_does_not_send_logs_to_ai() -> None:
    """When MCP is enabled, the initial user message must not contain the fetched
    log text — the AI retrieves logs itself via MCP tools."""
    ai_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        if "mcp.test" in request.url.host:
            body = json.loads(request.content)
            if body.get("method") == "tools/list":
                return _mcp_rpc_response(_TOOLS_RESPONSE)
            return _mcp_tool_response("yaml content here")
        ai_payloads.append(json.loads(request.content))
        return httpx.Response(200, json=_ai_stop_response("## Problem\nThe build failed due to a network error connecting to the Docker registry.\n## Solution\n1. Check the agent firewall rules and retry the pipeline run.\n## Summary\nNetwork timeout caused the push to fail — fix connectivity and retry."))

    settings = _make_settings(mcp_enabled=True, mcp_url="http://mcp.test:8888")
    with TestClient(create_app(settings, http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert response.status_code == 200
    user_messages = [m for m in ai_payloads[0]["messages"] if m.get("role") == "user"]
    assert user_messages, "expected at least one user message"
    user_content = user_messages[0].get("content", "")
    assert "MCP:" in user_content
    assert "## Failed Task Logs" not in user_content
    assert _LOG_TEXT not in user_content
