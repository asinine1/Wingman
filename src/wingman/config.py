"""Configuration and $WINGMAN_HOME path management."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


def default_wingman_home() -> Path:
    """Return $WINGMAN_HOME or ~/Library/Application Support/Wingman."""
    env_home = os.environ.get("WINGMAN_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / "Library" / "Application Support" / "Wingman").resolve()


@dataclass(slots=True)
class SessionConfig:
    idle_unload_seconds: int = 600
    unload_on_goodbye: bool = True
    compact_on_unload: bool = True
    keep_task_supervisor_alive: bool = True


@dataclass(slots=True)
class InferenceConfig:
    model_path: str = "LiquidAI/LFM3-1.7B"
    router_model: str = "convaiinnovations/laya"
    keep_model_resident: bool = True
    keep_cache_resident: bool = True
    generate_when_idle: bool = False
    max_context_tokens: int = 32768
    compaction_trigger_tokens: int = 28000
    compaction_target_tokens: int = 5000
    warmup_batch_sizes: list[int] = field(default_factory=lambda: [1, 16, 64])
    injection_strategy: Literal["strategy_a", "strategy_b"] = "strategy_a"
    temperature: float = 0.2
    max_generation_tokens: int = 1024


@dataclass(slots=True)
class RouterConfig:
    enabled: bool = True
    confidence_threshold: float = 0.0
    deterministic_fast_path: bool = True


@dataclass(slots=True)
class AudioConfig:
    listen_during_session: bool = True
    listen_during_dormancy: bool = False
    prebuffer_seconds: float = 1.0
    speech_rate: float = 1.0
    sample_rate: int = 16000
    stt_model: str = "mlx-community/parakeet-tdt-0.6b-v2"
    tts_model: str = "mlx-community/Kokoro-82M-bf16"
    tts_voice: str = "af_heart"
    vad_model: str = "mlx-community/silero-vad"
    barge_in_min_speech_ms: int = 120
    actionable_pause_ms: int = 260


@dataclass(slots=True)
class QuietHoursConfig:
    enabled: bool = False
    start: str = "22:30"
    end: str = "07:30"


@dataclass(slots=True)
class IpcConfig:
    socket_name: str = "wingman.sock"


@dataclass(slots=True)
class McpServerConfig:
    name: str
    enabled: bool = True
    transport: Literal["stdio", "http"] = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 30.0


@dataclass(slots=True)
class WingmanPaths:
    home: Path
    config_file: Path
    run_dir: Path
    socket_path: Path
    cache_dir: Path
    memory_dir: Path
    tasks_dir: Path
    autopilot_dir: Path
    blackbox_dir: Path
    skills_dir: Path

    @classmethod
    def from_home(cls, home: Path, socket_name: str = "wingman.sock") -> WingmanPaths:
        return cls(
            home=home,
            config_file=home / "config.toml",
            run_dir=home / "run",
            socket_path=home / "run" / socket_name,
            cache_dir=home / "cache",
            memory_dir=home / "memory",
            tasks_dir=home / "tasks",
            autopilot_dir=home / "autopilot",
            blackbox_dir=home / "blackbox",
            skills_dir=home / "skills",
        )

    def ensure_directories(self) -> None:
        for directory in (
            self.home,
            self.run_dir,
            self.cache_dir,
            self.memory_dir,
            self.memory_dir / "projects",
            self.tasks_dir,
            self.autopilot_dir,
            self.blackbox_dir,
            self.skills_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class WingmanConfig:
    session: SessionConfig = field(default_factory=SessionConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    quiet_hours: QuietHoursConfig = field(default_factory=QuietHoursConfig)
    ipc: IpcConfig = field(default_factory=IpcConfig)
    mcp: dict[str, McpServerConfig] = field(default_factory=dict)
    accounts: dict[str, list[str]] = field(default_factory=dict)
    paths: WingmanPaths = field(init=False)

    def __post_init__(self) -> None:
        self.paths = WingmanPaths.from_home(
            default_wingman_home(),
            socket_name=self.ipc.socket_name,
        )

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        home: Path | None = None,
    ) -> WingmanConfig:
        resolved_home = (home or default_wingman_home()).expanduser().resolve()
        target_config = config_path or (resolved_home / "config.toml")
        raw: dict = {}
        if target_config.exists():
            with target_config.open("rb") as f:
                raw = tomllib.load(f)

        mcp_servers: dict[str, McpServerConfig] = {}
        for name, server_raw in raw.get("mcp", {}).items():
            if isinstance(server_raw, dict):
                mcp_servers[name] = McpServerConfig(name=name, **server_raw)

        cfg = cls(
            session=SessionConfig(**raw.get("session", {})),
            inference=InferenceConfig(**raw.get("inference", {})),
            router=RouterConfig(**raw.get("router", {})),
            audio=AudioConfig(**raw.get("audio", {})),
            quiet_hours=QuietHoursConfig(**raw.get("quiet_hours", {})),
            ipc=IpcConfig(**raw.get("ipc", {})),
            mcp=mcp_servers,
            accounts={str(k): list(v) for k, v in raw.get("accounts", {}).items()},
        )
        cfg.paths = WingmanPaths.from_home(
            resolved_home,
            socket_name=cfg.ipc.socket_name,
        )
        return cfg

    def save(self, config_path: Path | None = None) -> Path:
        """Persist user-editable Flight Deck, Fleet MCP, and Account settings to TOML."""
        target = config_path or self.paths.config_file
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "[session]",
            f"idle_unload_seconds = {self.session.idle_unload_seconds}",
            f"unload_on_goodbye = {str(self.session.unload_on_goodbye).lower()}",
            f"compact_on_unload = {str(self.session.compact_on_unload).lower()}",
            f"keep_task_supervisor_alive = {str(self.session.keep_task_supervisor_alive).lower()}",
            "",
            "[inference]",
            f'model_path = "{_toml_escape(self.inference.model_path)}"',
            f'router_model = "{_toml_escape(self.inference.router_model)}"',
            f"max_context_tokens = {self.inference.max_context_tokens}",
            f'injection_strategy = "{_toml_escape(self.inference.injection_strategy)}"',
            "",
            "[router]",
            f"enabled = {str(self.router.enabled).lower()}",
            "",
            "[quiet_hours]",
            f"enabled = {str(self.quiet_hours.enabled).lower()}",
            f'start = "{_toml_escape(self.quiet_hours.start)}"',
            f'end = "{_toml_escape(self.quiet_hours.end)}"',
        ]
        if self.accounts:
            lines.append("")
            lines.append("[accounts]")
            for provider, labels in sorted(self.accounts.items()):
                quoted = ", ".join(f'"{_toml_escape(x)}"' for x in labels)
                lines.append(f"{provider} = [{quoted}]")

        for name, srv in sorted(self.mcp.items()):
            lines.append("")
            lines.append(f"[mcp.{name}]")
            lines.append(f"enabled = {str(srv.enabled).lower()}")
            lines.append(f'transport = "{_toml_escape(srv.transport)}"')
            if srv.command:
                lines.append(f'command = "{_toml_escape(srv.command)}"')
            if srv.args:
                quoted_args = ", ".join(f'"{_toml_escape(a)}"' for a in srv.args)
                lines.append(f"args = [{quoted_args}]")
            if srv.url:
                lines.append(f'url = "{_toml_escape(srv.url)}"')

        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target


def _toml_escape(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"')
