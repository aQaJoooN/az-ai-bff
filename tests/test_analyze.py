import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from az_ai_bff.analyze import (
    AzureAuthError,
    AzureDevOpsLogFetcher,
    BuildURLParseError,
    compact_log,
    parse_build_url,
)
from az_ai_bff.app import create_app
from az_ai_bff.config import Settings


AUTH = {"Authorization": "Bearer extension-secret"}

BUILD_URL = "https://stageazure.asax.ir/tfs/AsaProjects/967834e8-8a18-4a43-88aa-02bd7f158589/_build/results?buildId=1116401"

# Mirrors what parse_build_url produces for BUILD_URL
_API_BASE = "https://stageazure.asax.ir/tfs/AsaProjects/967834e8-8a18-4a43-88aa-02bd7f158589/_apis"

BUILD_DETAIL = {
    "_links": {
        "timeline": {"href": f"{_API_BASE}/build/builds/1116401/timeline"}
    },
    "status": "completed",
}

TIMELINE = {
    "records": [
        {
            "type": "Task",
            "result": "failed",
            "name": "Compile",
            "log": {"id": 42, "url": f"{_API_BASE}/build/builds/1116401/logs/42"},
        },
        {
            "type": "Task",
            "result": "succeeded",
            "name": "Test",
            "log": {"id": 43, "url": f"{_API_BASE}/build/builds/1116401/logs/43"},
        },
    ]
}

LOG_TEXT = "\n".join(
    ["step 1 ok", "step 2 ok", "step 3 error: build failed", "step 4 failed", "step 5 ok"]
)


def _azure_handler(request: httpx.Request) -> httpx.Response:
    """Mock all Azure DevOps API calls for the test build."""
    path = request.url.path
    if path.endswith(f"/builds/1116401") and "timeline" not in path and "logs" not in path:
        return httpx.Response(200, json=BUILD_DETAIL)
    if "timeline" in path:
        return httpx.Response(200, json=TIMELINE)
    if path.endswith("/logs/42"):
        return httpx.Response(200, text=LOG_TEXT)
    return httpx.Response(404)


# ---------------------------------------------------------------------------
# parse_build_url
# ---------------------------------------------------------------------------

def test_parse_build_url_extracts_components() -> None:
    parsed = parse_build_url(BUILD_URL)
    assert parsed.build_id == "1116401"
    assert parsed.project == "967834e8-8a18-4a43-88aa-02bd7f158589"
    assert parsed.base_url == "https://stageazure.asax.ir/tfs/AsaProjects"


def test_parse_build_url_accepts_api_url_format() -> None:
    api_url = "https://stageazure.asax.ir/tfs/AsaProjects/967834e8-8a18-4a43-88aa-02bd7f158589/_apis/build/builds/1116401"
    parsed = parse_build_url(api_url)
    assert parsed.build_id == "1116401"
    assert parsed.project == "967834e8-8a18-4a43-88aa-02bd7f158589"
    assert parsed.base_url == "https://stageazure.asax.ir/tfs/AsaProjects"


def test_parse_build_url_rejects_invalid_urls() -> None:
    with pytest.raises(BuildURLParseError):
        parse_build_url("https://example.com/not-a-build-url")

    with pytest.raises(BuildURLParseError):
        parse_build_url("https://example.com/project/_build/results")  # missing buildId


# ---------------------------------------------------------------------------
# compact_log
# ---------------------------------------------------------------------------

def test_compact_log_keeps_error_lines_and_context() -> None:
    lines = [f"line {i}" for i in range(20)]
    lines[10] = "line 10 ERROR happened"
    log = "\n".join(lines)

    result = compact_log(log, context_lines=2)
    result_lines = result.splitlines()

    assert "line 10 ERROR happened" in result_lines
    assert "line 8" in result_lines    # 2 before
    assert "line 12" in result_lines   # 2 after
    assert "line 0" not in result_lines  # outside context


def test_compact_log_returns_cleaned_log_when_no_signal() -> None:
    log = "all good\nnothing wrong here"
    result = compact_log(log)
    assert "all good" in result
    assert "nothing wrong here" in result


def test_compact_log_strips_boilerplate() -> None:
    log = "##[section]Starting: Build\nactual error here\n##[endgroup]"
    result = compact_log(log)
    assert "##[section]" not in result
    assert "##[endgroup]" not in result
    assert "actual error here" in result


def test_compact_log_collapses_duplicate_lines() -> None:
    log = "warning: retrying\nwarning: retrying\nwarning: retrying\ndone"
    result = compact_log(log)
    assert "[×3]" in result
    assert result.count("warning: retrying") == 1


def test_compact_log_truncates_to_budget() -> None:
    log = "\n".join(f"error line {i}" for i in range(1000))
    result = compact_log(log, char_budget=200)
    assert len(result) <= 260  # budget + truncation note (up to ~60 chars)
    assert "truncated" in result


# ---------------------------------------------------------------------------
# AzureDevOpsLogFetcher (mocked HTTP, using asyncio.run like test_backend.py)
# ---------------------------------------------------------------------------

def test_fetcher_returns_grepped_error_log() -> None:
    async def exercise() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_azure_handler)) as client:
            fetcher = AzureDevOpsLogFetcher(client, "my-pat")
            return await fetcher.fetch_error_logs(BUILD_URL)

    result = asyncio.run(exercise())
    assert "error: build failed" in result
    assert "Compile" in result


def test_fetcher_raises_auth_error_on_401() -> None:
    def auth_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    async def exercise() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(auth_fail)) as client:
            fetcher = AzureDevOpsLogFetcher(client, "bad-token")
            with pytest.raises(AzureAuthError):
                await fetcher.fetch_error_logs(BUILD_URL)

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# /api/v1/analyze route (integration via TestClient)
# ---------------------------------------------------------------------------

def _make_settings(azure_token: str = "valid-pat") -> Settings:
    return Settings(
        trusted_proxy_addresses=["127.0.0.1"],
        access_credential="extension-secret",
        backend_url="https://ai.example.test/v1/chat",
        backend_model="example-model",
        backend_credential="backend-secret",
        response_timeout_seconds=30,
        azure_token=azure_token,
        require_client_signature=False,
    )


def _combined_handler(ai_response: dict | None = None, azure_status: int = 200):
    """Returns a handler that routes Azure calls vs AI backend calls."""
    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            if azure_status != 200:
                return httpx.Response(azure_status)
            return _azure_handler(request)
        # AI backend
        return httpx.Response(200, json=ai_response or {"answer": "The root cause is a missing dependency in the build configuration. Install the required packages and retry the pipeline run."})
    return handler


def test_analyze_returns_pipeline_not_done_when_build_in_progress() -> None:
    """When the build status is not 'completed', return 409 pipeline_not_done."""
    in_progress_build = {
        "_links": {"timeline": {"href": f"{_API_BASE}/build/builds/1116401/timeline"}},
        "status": "inProgress",
        "definition": {"id": 42},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            path = request.url.path
            if path.endswith("/builds/1116401") and "timeline" not in path and "logs" not in path and "tags" not in path:
                return httpx.Response(200, json=in_progress_build)
            return httpx.Response(404)
        return httpx.Response(200, json={"answer": "should not reach AI"})

    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )
    assert response.status_code == 409
    assert response.json()["code"] == "pipeline_not_done"
    assert "request_id" in response.json()


def test_analyze_proceeds_when_build_completed() -> None:
    """When status is 'completed', analysis runs normally."""
    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(_combined_handler()))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )
    assert response.status_code == 200
    assert response.json()["answer"] != "pipeline_not_done"
    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(_combined_handler()))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "super"},
            headers=AUTH,
        )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported"


def test_analyze_returns_unsupported_for_improvement_message() -> None:
    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(_combined_handler()))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline improvement", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )
    assert response.status_code == 400
    assert response.json()["code"] == "unsupported"


def test_analyze_fetches_logs_and_returns_ai_answer() -> None:
    ai_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "stageazure" in request.url.host:
            return _azure_handler(request)
        ai_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"answer": "root cause: missing dependency — install the required NuGet packages and retry the build"})

    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(handler))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )

    assert response.status_code == 200
    body = response.json()
    # The elapsed-time banner is prepended to the answer so it renders at the
    # top of the analyze page; the underlying AI analysis follows unchanged.
    assert body["answer"].startswith("**Elapsed:**")
    assert body["answer"].endswith("root cause: missing dependency — install the required NuGet packages and retry the build")
    assert isinstance(body["elapsed_seconds"], float)
    assert "request_id" in body
    # Error log content was sent to the AI backend
    assert ai_payloads
    payload_str = json.dumps(ai_payloads[0])
    assert "error" in payload_str.lower()


def test_analyze_returns_502_when_azure_token_invalid() -> None:
    with TestClient(create_app(_make_settings("bad-token"), http_transport=httpx.MockTransport(_combined_handler(azure_status=401)))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
            headers=AUTH,
        )
    assert response.status_code == 502
    assert response.json()["code"] == "azure_auth_error"


def test_settings_raises_when_azure_token_missing() -> None:
    """azure_token is required — Settings raises ValidationError at startup if missing."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            trusted_proxy_addresses=["127.0.0.1"],
            access_credential="extension-secret",
            backend_url="https://ai.example.test/v1/chat",
            backend_model="example-model",
            backend_credential="backend-secret",
            response_timeout_seconds=30,
            # azure_token intentionally omitted
        )
    invalid_fields = {item["loc"][0] for item in exc_info.value.errors()}
    assert "azure_token" in invalid_fields


def test_analyze_requires_auth_when_credential_configured() -> None:
    with TestClient(create_app(_make_settings(), http_transport=httpx.MockTransport(_combined_handler()))) as client:
        response = client.post(
            "/api/v1/analyze",
            json={"message": "azure build pipeline error", "data": BUILD_URL, "role": "user", "type": "normal"},
        )
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"
