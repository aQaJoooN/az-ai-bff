"""MCP client and agentic tool-use loop for the Azure DevOps MCP server.

When ``mcp_enabled = true`` the analyze route delegates to
``run_agentic_analysis`` instead of calling the AI directly.  That function:

1. Builds a tool catalogue from the MCP server's ``tools/list`` response.
2. Sends the error logs, the system prompt, and the full tool catalogue to
   the AI backend in a single OpenAI-format chat-completions request.
3. If the model replies with ``finish_reason: tool_calls``:
   - Executes every requested tool against the MCP server.
   - Appends both the assistant turn (with tool_calls) and the tool result
     turns to the conversation.
   - Sends the updated conversation back to the AI.
4. Repeats until ``finish_reason: stop`` or the loop guard is reached.
5. Returns the final answer text.

The function never raises for MCP failures — a tool that errors returns a
plain error string as its result so the AI can reason about it and still
produce an answer.

Authentication is optional.  When ``mcp_token`` is set it is forwarded as a
``Bearer`` token on every request.  When it is absent, requests are sent
without an ``Authorization`` header.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger("az_ai_bff.mcp")

_MCP_PATH = "/mcp"
_ACCEPT = "application/json, text/event-stream"

# Maximum tool-call / AI-response rounds before giving up.
# Prevents an infinite loop if the model keeps calling tools without stopping.
_MAX_ITERATIONS = 10

# Hard ceiling on the characters of a single MCP tool result that are sent to
# the AI.  Keeps individual pipeline data responses from flooding the context
# window.  Only the tool result text is truncated — log compaction (compact_log
# in analyze.py) is intentionally NOT applied here because MCP responses may be
# structured JSON rather than log text.
_MCP_TOOL_RESULT_CHAR_LIMIT = 50_000

# Hard ceiling applied to tools in _MCP_NO_TRUNCATE_TOOLS.  These tools bypass
# the normal 50k limit but are still capped here to prevent runaway context growth.
_MCP_TOOL_RESULT_CHAR_LIMIT_EXTENDED = 100_000

# Tools whose results are exempt from the normal 50k limit and use the extended
# 100k ceiling instead.  Use for tools that produce dense, structured data where
# truncation at 50k has been observed to cut off information the AI needs.
_MCP_NO_TRUNCATE_TOOLS: frozenset[str] = frozenset({
    "get_pipeline_run_yaml",
    "get_repository_file",
    "pipeline_timeline",
    "list_environments",
    "list_libraries",
    "list_service_connections",
})

# Minimum number of digits an integer argument must have before the truncation
# heuristic considers it a candidate for a declared ID.  Small values like
# logId=7 or top=10 must never be treated as truncated versions of a 7-digit ID.
_MIN_HEURISTIC_DIGITS = 3

# Regex to extract the declared MCP IDs from the metadata header injected by
# _build_metadata_block.  Example header line:
#   MCP:{"projectId":"abc","runId":"1238384","pipelineId":"7426"}
# The IDs are always quoted strings in the prompt (to prevent LLM truncation),
# but the MCP tool schemas declare runId / pipelineId as integers, so we
# extract them as strings and coerce to int when correcting tool arguments.
#
# pipelineId is optional in the match: when _build_metadata_block cannot
# resolve the definition ID it falls back to "unknown" (non-numeric), which
# must not prevent runId correction from working.
_MCP_HEADER_RE = re.compile(
    r'MCP:\{"projectId":"(?P<projectId>[^"]+)"'
    r',"runId":"(?P<runId>\d+)"'
    r'(?:,"pipelineId":"(?P<pipelineId>\d+)")?\}',
)


def _extract_declared_ids(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the {projectId, runId, pipelineId} declared in the first user message.

    Returns an empty dict if the header is absent (e.g. in tests that don't
    inject the metadata block).  pipelineId is omitted from the result when
    the build metadata block could not resolve a numeric definition ID.
    """
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content") or ""
            m = _MCP_HEADER_RE.search(str(content))
            if m:
                result: dict[str, Any] = {
                    "projectId": m.group("projectId"),
                    "runId": int(m.group("runId")),
                }
                if m.group("pipelineId") is not None:
                    result["pipelineId"] = int(m.group("pipelineId"))
                return result
            break
    return {}


def _correction_message(key: str, llm_value: int, correct_value: int) -> str:
    return (
        f"[BFF correction: you used {key}={llm_value!r} but the correct value is"
        f" {key}={correct_value!r} — use {correct_value!r} for all subsequent {key} arguments]"
    )


def _fix_tool_args(
    tool_name: str,
    tool_args: dict[str, Any],
    declared: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Replace any truncated or wrong ID fields in *tool_args*.

    Returns a ``(fixed_args, corrections)`` tuple.  ``corrections`` is a list
    of human-readable correction strings (one per corrected field) that the
    caller prepends to the tool result message so the AI sees its mistake and
    uses the right IDs in all subsequent tool calls.

    Two complementary layers guard against LLM ID truncation:

    **Layer 1 — named aliases.**  An explicit map from every known tool
    argument name to the declared ID it must equal.  This covers all
    parameter names we have already observed in the wild and produces the
    most precise correction messages.

    Known aliases
    ~~~~~~~~~~~~~
    - ``runId`` / ``buildId``  → declared ``runId``
      (Azure DevOps exposes the same build number under both names depending
      on the tool: pipeline tools use ``runId``, build tools use ``buildId``.)
    - ``pipelineId`` / ``definitionId``  → declared ``pipelineId``
      (Pipeline-run tools use ``pipelineId``; ``get_pipeline_definition``
      and similar use ``definitionId``.)

    **Layer 2 — prefix heuristic.**  For every integer argument not already
    handled by Layer 1, the heuristic checks whether the LLM's value looks
    like a truncated prefix of any declared ID:
    ``str(declared_id).startswith(str(llm_value))``.
    If it does, the argument is replaced with the full declared value and a
    correction message is emitted.  The heuristic is intentionally
    conservative: it only fires when the LLM value has at least
    ``_MIN_HEURISTIC_DIGITS`` digits, so small values such as ``logId=7``
    or ``top=10`` are never mistakenly promoted to a 7-digit ID.

    Both layers are no-ops when *declared* is empty (no metadata header
    present, e.g. in tests that do not inject the block).
    """
    if not declared:
        return tool_args, []

    fixed = dict(tool_args)
    corrections: list[str] = []

    # --- Layer 1: named aliases -------------------------------------------

    # Map argument name → (declared value, human label used in the correction).
    # Using a plain dict keeps the order deterministic and avoids the O(n²)
    # scan that a list of tuples would require.
    named_map: dict[str, int | None] = {
        "runId":        declared.get("runId"),
        "buildId":      declared.get("runId"),       # same value, build-API name
        "pipelineId":   declared.get("pipelineId"),
        "definitionId": declared.get("pipelineId"),  # same value, definition-API name
    }

    handled_keys: set[str] = set()

    for key, expected in named_map.items():
        if key not in fixed or expected is None:
            continue
        handled_keys.add(key)
        llm_value = fixed[key]
        if llm_value != expected:
            logger.warning(
                "mcp_id_corrected",
                extra={"tool": tool_name, "field": key, "llm_value": llm_value, "correct_value": expected},
            )
            corrections.append(_correction_message(key, llm_value, expected))
            fixed[key] = expected

    # --- Layer 2: prefix heuristic ----------------------------------------

    # Collect the declared integer IDs we can match against.
    declared_int_ids: list[tuple[str, int]] = [
        (label, value)
        for label, value in (
            ("runId",      declared.get("runId")),
            ("pipelineId", declared.get("pipelineId")),
        )
        if value is not None
    ]

    for key, value in fixed.items():
        if key in handled_keys:
            continue
        if not isinstance(value, int):
            continue
        value_str = str(value)
        if len(value_str) < _MIN_HEURISTIC_DIGITS:
            continue
        for label, declared_id in declared_int_ids:
            declared_str = str(declared_id)
            if declared_str.startswith(value_str) and value != declared_id:
                logger.warning(
                    "mcp_id_corrected",
                    extra={"tool": tool_name, "field": key, "llm_value": value, "correct_value": declared_id},
                )
                corrections.append(_correction_message(key, value, declared_id))
                fixed[key] = declared_id
                break  # one match per argument is enough

    return fixed, corrections


class MCPClient:
    """JSON-RPC client for the Azure DevOps MCP server.

    Parameters
    ----------
    http_client:
        Shared ``httpx.AsyncClient`` from ``app.state.http_client``.
    base_url:
        Root URL of the MCP server, e.g. ``http://fa-cicd-auto:8888``.
    token:
        Optional bearer token.  ``None`` means unauthenticated requests.
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        base_url: str,
        token: str | None = None,
    ) -> None:
        self._client = http_client
        self._url = base_url.rstrip("/") + _MCP_PATH
        self._headers: dict[str, str] = {
            "Accept": _ACCEPT,
            "Content-Type": "application/json",
        }
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    # ------------------------------------------------------------------
    # Tool catalogue
    # ------------------------------------------------------------------

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the tool catalogue in OpenAI ``tools`` array format.

        Each entry looks like::

            {
                "type": "function",
                "function": {
                    "name": "get_pipeline_run_yaml",
                    "description": "...",
                    "parameters": { ... }   # JSON Schema
                }
            }

        Returns an empty list if the MCP server is unreachable or returns
        an error so the caller can decide how to proceed.
        """
        result = await self._rpc("tools/list", {})
        if result is None:
            return []
        tools_raw: list[dict] = result.get("tools", [])
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
                },
            }
            for t in tools_raw
        ]

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute one MCP tool and return its result as a plain string.

        Never raises — errors are returned as a descriptive string so the
        AI can reason about the failure and still produce an answer.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        try:
            response = await self._client.post(self._url, json=payload, headers=self._headers)
            response.raise_for_status()
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("mcp_tool_call_failed", extra={"tool": name, "error": str(exc)})
            return f"[tool error: could not reach MCP server — {exc}]"

        try:
            body = response.json()
        except Exception as exc:
            logger.warning("mcp_tool_response_parse_failed", extra={"tool": name, "error": str(exc)})
            return "[tool error: MCP server returned non-JSON response]"

        # JSON-RPC protocol-level error
        if "error" in body:
            err = body["error"]
            logger.warning("mcp_protocol_error", extra={"tool": name, "error": err})
            return f"[tool error: {err.get('message', str(err))}]"

        mcp_result = body.get("result", {})

        # MCP application-level error (isError=true)
        if mcp_result.get("isError"):
            content = mcp_result.get("content", [{}])
            msg = content[0].get("text", "unknown error") if content else "unknown error"
            logger.warning("mcp_tool_error", extra={"tool": name, "mcp_message": msg})
            return f"[tool error: {msg}]"

        # Success — return the text content
        content = mcp_result.get("content", [])
        if not content:
            return "[tool returned no content]"
        return content[0].get("text", "[tool returned empty text]")

    # ------------------------------------------------------------------
    # Internal JSON-RPC helper
    # ------------------------------------------------------------------

    async def _rpc(self, method: str, params: dict) -> Any | None:
        """Send one raw JSON-RPC request; return the ``result`` field or ``None``."""
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        try:
            response = await self._client.post(self._url, json=payload, headers=self._headers)
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            logger.warning("mcp_rpc_failed", extra={"method": method, "error": str(exc)})
            return None
        if "error" in body:
            logger.warning("mcp_rpc_error", extra={"method": method, "error": body["error"]})
            return None
        return body.get("result")


# ---------------------------------------------------------------------------
# Agentic loop
# ---------------------------------------------------------------------------

async def run_agentic_analysis(
    *,
    error_logs: str,
    mcp_client: MCPClient,
    ai_base_url: str,
    ai_model: str,
    ai_credential: str,
    http_client: httpx.AsyncClient,
    system_prompt: str,
    max_tokens: int | None = None,
) -> str:
    """Run the full agentic tool-use loop and return the final answer text.

    Flow
    ----
    1. Fetch the MCP tool catalogue.
    2. Send system prompt + error logs + tool catalogue to the AI.
    3. If the AI calls tools, execute them via MCP and loop.
    4. Return the final answer when ``finish_reason`` is ``stop`` or the
       iteration cap is reached.

    Raises ``AgenticLoopError`` only for unrecoverable AI backend failures
    (network errors, bad responses).  MCP tool failures are silently
    embedded in the conversation as error strings so the AI can reason about
    them and still produce an answer.
    """
    tools = await mcp_client.list_tools()
    if not tools:
        logger.warning("mcp_no_tools_available")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": error_logs},
    ]

    # Extract the declared MCP IDs once so we can correct any truncated values
    # the model passes to tool calls throughout the loop.
    declared_ids = _extract_declared_ids(messages)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if ai_credential:
        headers["Authorization"] = f"Bearer {ai_credential}"

    for iteration in range(_MAX_ITERATIONS):
        payload: dict[str, Any] = {"model": ai_model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        logger.info(
            "mcp_agentic_iteration",
            extra={"iteration": iteration, "messages": len(messages)},
        )
        logger.debug(
            "mcp_agentic_request",
            extra={
                "iteration": iteration,
                "ai_base_url": ai_base_url,
                "model": ai_model,
                "message_count": len(messages),
                "total_chars": sum(len(str(m.get("content") or "")) for m in messages),
                "messages": [
                    {
                        "role": m.get("role"),
                        "content_chars": len(str(m.get("content") or "")),
                        "content_preview": str(m.get("content") or "")[:500],
                        "tool_calls": m.get("tool_calls"),
                        "tool_call_id": m.get("tool_call_id"),
                    }
                    for m in messages
                ],
            },
        )

        try:
            response = await http_client.post(ai_base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise AgenticLoopError("AI backend timed out during agentic loop") from exc
        except httpx.RequestError as exc:
            raise AgenticLoopError(f"AI backend unreachable: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise AgenticLoopError(f"AI backend returned {exc.response.status_code}") from exc

        choices = data.get("choices", [])
        if not choices:
            raise AgenticLoopError("AI backend returned no choices")

        choice = choices[0]
        finish_reason = choice.get("finish_reason", "stop")
        assistant_message = choice.get("message", {})

        # Append the full assistant message (including tool_calls if any)
        messages.append(assistant_message)

        if finish_reason == "stop":
            content = assistant_message.get("content") or ""
            if not content.strip():
                content = assistant_message.get("reasoning_content") or ""
            if not content.strip():
                raise AgenticLoopError("AI returned stop but with empty content")
            logger.info(
                "mcp_agentic_complete",
                extra={"iterations": iteration + 1, "answer_chars": len(content)},
            )
            return content.strip()

        if finish_reason == "tool_calls":
            tool_calls = assistant_message.get("tool_calls", [])
            if not tool_calls:
                raise AgenticLoopError("finish_reason was tool_calls but no tool_calls in message")

            for tc in tool_calls:
                tool_id = tc.get("id", "unknown")
                fn = tc.get("function", {})
                tool_name = fn.get("name", "")
                try:
                    tool_args = json.loads(fn.get("arguments", "{}"))
                except json.JSONDecodeError:
                    tool_args = {}

                logger.info(
                    "mcp_tool_call",
                    extra={"tool": tool_name, "tool_args": str(tool_args)[:200]},
                )

                tool_args, corrections = _fix_tool_args(tool_name, tool_args, declared_ids)
                tool_result = await mcp_client.call_tool(tool_name, tool_args)

                # Prepend correction notices so the AI sees its mistakes in the
                # conversation history and self-corrects for subsequent calls.
                if corrections:
                    tool_result = "\n".join(corrections) + "\n" + tool_result

                original_chars = len(tool_result)
                char_limit = (
                    _MCP_TOOL_RESULT_CHAR_LIMIT_EXTENDED
                    if tool_name in _MCP_NO_TRUNCATE_TOOLS
                    else _MCP_TOOL_RESULT_CHAR_LIMIT
                )
                if original_chars > char_limit:
                    truncated_chars = original_chars - char_limit
                    tool_result = (
                        tool_result[:char_limit]
                        + f"\n[... {truncated_chars} characters truncated"
                        " — full pipeline data was truncated to fit context window]"
                    )
                    logger.info(
                        "mcp_tool_result_truncated",
                        extra={
                            "tool": tool_name,
                            "original_chars": original_chars,
                            "limit": char_limit,
                            "truncated_chars": truncated_chars,
                        },
                    )

                logger.debug(
                    "mcp_tool_result",
                    extra={
                        "tool": tool_name,
                        "result_chars": len(tool_result),
                        "result_preview": tool_result[:500],
                    },
                )

                messages.append({"role": "tool", "tool_call_id": tool_id, "content": tool_result})

            continue  # loop back to AI with updated messages

        # Unexpected finish_reason — use whatever content is present as the answer
        content = assistant_message.get("content") or assistant_message.get("reasoning_content") or ""
        if content.strip():
            logger.warning(
                "mcp_agentic_unexpected_finish",
                extra={"finish_reason": finish_reason, "iteration": iteration},
            )
            return content.strip()

        raise AgenticLoopError(f"Unexpected finish_reason '{finish_reason}' with no content")

    # Iteration cap reached — use whatever the last message said
    last = messages[-1]
    fallback = last.get("content") or last.get("reasoning_content") or ""
    if fallback.strip():
        logger.warning("mcp_agentic_iteration_cap_reached", extra={"max": _MAX_ITERATIONS})
        return fallback.strip()

    raise AgenticLoopError(f"Agentic loop reached {_MAX_ITERATIONS} iterations without a final answer")


class AgenticLoopError(Exception):
    """Raised when the agentic loop cannot produce an answer."""
