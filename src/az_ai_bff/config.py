from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def _validate_secret(value: SecretStr | None) -> SecretStr | None:
    """Treat blank strings the same as a missing secret — return None."""
    if value is None:
        return None
    if not value.get_secret_value().strip():
        return None
    return value


RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
OptionalSecret = Annotated[SecretStr | None, AfterValidator(_validate_secret)]


class AIBackendSettings(BaseModel):
    """Configuration for a single additional AI backend in multi-AI mode."""

    model_config = ConfigDict(extra="forbid")

    backend_url: AnyHttpUrl
    backend_model: RequiredText
    backend_credential: OptionalSecret = None
    backend_id: RequiredText
    backend_format: Literal["simple", "openai"] = "simple"
    backend_reasoning_mode: bool = False
    enabled: bool = True


class Settings(BaseSettings):
    """Validated runtime configuration loaded from ``AZ_AI_BFF_*`` env vars."""

    model_config = SettingsConfigDict(
        env_prefix="AZ_AI_BFF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server binding
    internal_host: RequiredText = "127.0.0.1"
    internal_port: int = Field(default=8000, ge=1, le=65535)

    # Proxy trust and CORS
    trusted_proxy_addresses: list[RequiredText]
    allowed_extension_origins: list[AnyHttpUrl] = Field(default_factory=list)

    # API access credential (optional — leave empty to disable auth)
    access_credential: OptionalSecret = None

    # Primary AI backend
    backend_url: AnyHttpUrl
    backend_model: RequiredText
    backend_credential: OptionalSecret = None
    backend_id: RequiredText = "primary"
    backend_format: Literal["simple", "openai"] = "simple"
    backend_reasoning_mode: bool = False  # set True for models that answer in reasoning_content

    # Multi-AI fan-out (optional)
    multi_ai_enabled: bool = False
    additional_backends: list[AIBackendSettings] = Field(default_factory=list)

    # Token budget (optional)
    token_budget_enabled: bool = False
    input_token_budget: int = Field(default=4096, ge=1)
    output_token_limit: int = Field(default=1024, ge=1)
    token_characters_per_token: float = Field(default=4.0, gt=0)

    # Global max_tokens cap — if set, appended to every AI request
    max_tokens: int | None = Field(default=None, ge=1)

    # Azure DevOps PAT for fetching build logs (required)
    azure_token: SecretStr

    # MCP agentic tool-use (optional)
    # mcp_enabled=True  — the AI drives MCP tool calls itself in an agentic
    #                     loop for every /api/v1/analyze request.
    #                     mcp_url is required when mcp_enabled is true.
    # mcp_enabled=False — no MCP involvement; requests handled exactly as
    #                     before with no behaviour change.
    # mcp_token         — if set, sent as a Bearer token to the MCP server.
    #                     Leave blank when the MCP server needs no auth.
    mcp_enabled: bool = False
    mcp_url: AnyHttpUrl | None = None
    mcp_token: OptionalSecret = None

    # HTTP timeouts
    connect_timeout_seconds: float = Field(default=5.0, gt=0, le=300)
    response_timeout_seconds: float = Field(gt=0, le=600)

    # Maximum simultaneous AI backend calls across all endpoints; 0 = unlimited
    max_concurrent_ai_requests: int = Field(default=5, ge=0)

    # When True, every /api/v1/analyze request must include a valid client_signature
    # (MD5 of "host|project_id|run_id"). Set False only during development.
    require_client_signature: bool = True

    # Controls behaviour when the build already has the "ai-analyzed" tag:
    #   True  — block with 409 "build_already_analyzed"
    #   False — run the analysis and return already_analyzed=true as a warning
    enforce_analyzed_tag: bool = False

    # How many times the BFF will re-call the AI when the answer fails the
    # validity check (looks like raw JSON / log dump instead of an analysis).
    # 0 = no retries (accept whatever the AI returns).
    # The first attempt is not counted as a retry, so the AI is called at most
    # analyze_max_retries + 1 times before the BFF gives up with a 502.
    analyze_max_retries: int = Field(default=2, ge=0, le=5)

    # Logging level.  Set to DEBUG to see the full AI backend request payload
    # and MCP tool results on every agentic loop iteration.
    # Valid values: DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # System prompt used when mcp_enabled = true (agentic path).
    # The AI receives the tool catalogue and must follow the three-phase
    # investigation flow defined here.
    # Override via AZ_AI_BFF_ANALYZE_SYSTEM_PROMPT to customise without
    # changing code.
    #
    #   Phase 1 (always)    — get_pipeline_run_yaml → get_failed_tasks → get_failed_task_logs_compact
    #   Phase 2 (selective) — repo tools only when phase 1 points to a code/config issue
    #   Phase 3 (rarely)    — deep tools (timeline, comparison, agent, infra) only when
    #                         phases 1–2 are still not conclusive
    analyze_system_prompt: str = (
        "You are a senior Azure DevOps CI/CD engineer investigating a failed pipeline run.\n"
        "The build metadata above contains the exact projectId, runId, and pipelineId — "
        "copy every digit exactly as shown when calling any MCP tool.\n"
        "\n"
        "Follow this investigation flow in strict order. Do not skip phases. "
        "Do not call any tool not listed here.\n"
        "\n"
        "## Phase 1 — Always run all three, in this order\n"
        "1. get_pipeline_run_yaml        — read what the pipeline actually executed\n"
        "2. get_failed_tasks             — identify which tasks failed\n"
        "3. get_failed_task_logs_compact — read error-focused log excerpts for every failed task\n"
        "After phase 1, form a hypothesis. "
        "If the root cause is clear and actionable, stop here and write your report.\n"
        "\n"
        "## Phase 2 — Only if phase 1 is not conclusive\n"
        "Use these when the failure points to a code, config, or repo issue:\n"
        "- get_pipeline_run_sources — which repos and commits this run used\n"
        "- get_repository_tree      — browse the file structure of a relevant repo\n"
        "- get_repository_file      — read a specific file from the repo\n"
        "Call only the tools you actually need. Do not call all three by default.\n"
        "\n"
        "## Phase 3 — Only when phases 1 and 2 are still not conclusive\n"
        "Use these for deep investigation. Pick only what the hypothesis demands:\n"
        "- pipeline_timeline, get_failed_task_logs, compare_builds, get_build_changes\n"
        "- search_failed_builds, get_last_successful_build, compare_failed_successful_builds\n"
        "- get_agent_details, get_agent_capabilities, get_agent_job_history\n"
        "- get_agent_pool_status, get_agent_image_version, get_agent_environment_summary\n"
        "- list_environments, list_libraries, list_service_connections\n"
        "\n"
        "## Prohibited\n"
        "Do not call any tool not listed in phases 1–3.\n"
        "Do not call get_pipeline_yaml — use get_pipeline_run_yaml instead.\n"
        "Do not call write tools (create_*, update_*, trigger_*) unless explicitly asked.\n"
        "\n"
        "## Report format\n"
        "Reply in exactly three sections — no preamble, no tool call summary:\n"
        "## Problem\n"
        "Root cause. Quote the exact error line(s) from the logs.\n"
        "## Solution\n"
        "Numbered steps with exact commands, file paths, or YAML snippets.\n"
        "## Summary\n"
        "One sentence: what broke and how to fix it."
    )

    # System prompt used when mcp_enabled = false (standard path).
    # The AI receives the compacted error logs directly — no tools are
    # available, so the prompt focuses purely on analysis of the provided text.
    # Override via AZ_AI_BFF_ANALYZE_SYSTEM_PROMPT_STANDARD to customise
    # without changing code.
    analyze_system_prompt_standard: str = (
        "You are a senior Azure DevOps CI/CD engineer investigating a failed pipeline run.\n"
        "The failed task logs are provided below. Analyse them and reply in exactly "
        "three sections — no preamble:\n"
        "## Problem\n"
        "Root cause. Quote the exact error line(s) from the logs.\n"
        "## Solution\n"
        "Numbered steps with exact commands, file paths, or YAML snippets.\n"
        "## Summary\n"
        "One sentence: what broke and how to fix it."
    )

    @field_validator("trusted_proxy_addresses")
    @classmethod
    def require_trusted_proxy(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one trusted proxy address is required")
        return value

    @model_validator(mode="after")
    def validate_backends(self) -> "Settings":
        """Ensure backend IDs are unique, multi-AI mode has an enabled backend,
        and MCP mode has a URL when enabled."""
        backend_ids = [self.backend_id, *(backend.backend_id for backend in self.additional_backends)]
        if len(backend_ids) != len(set(backend_ids)):
            raise ValueError("backend identifiers must be unique")
        if self.multi_ai_enabled and not any(backend.enabled for backend in self.additional_backends):
            raise ValueError("multi-AI mode requires an enabled additional backend")
        if self.mcp_enabled and not self.mcp_url:
            raise ValueError("mcp_url is required when mcp_enabled is true")
        return self
