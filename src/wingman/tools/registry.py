"""Hangar skill registry and dynamic tool/SKILL.md loader."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .base import Tool

TrustLevel = Literal["builtin", "verified", "untrusted"]


@dataclass(slots=True)
class SkillManifest:
    name: str
    description: str
    version: str = "0.1.0"
    activation_hints: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    entrypoint: str = "skill.py"
    trust_level: TrustLevel = "builtin"
    enabled: bool = True
    source_dir: Path | None = None


@dataclass(slots=True)
class LoadedSkill:
    manifest: SkillManifest
    skill_md: str
    tool_names: list[str] = field(default_factory=list)
    activated: bool = False


class HangarRegistry:
    """Discovers skills, maintains the compact Hangar index, and activates tools lazily."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._skills: dict[str, LoadedSkill] = {}

    def register_tool(self, tool: Tool) -> None:
        self._tools[tool.name] = tool
        if tool.skill_name in self._skills:
            skill = self._skills[tool.skill_name]
            if tool.name not in skill.tool_names:
                skill.tool_names.append(tool.name)

    def get_tool(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def core_tool_schemas(self) -> list[dict[str, Any]]:
        """Return schemas for always-loaded core tools + already-activated skill tools."""
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            skill = self._skills.get(tool.skill_name)
            if not tool.defer_loading or (skill is not None and skill.activated):
                schemas.append(tool.to_schema())
        return schemas

    def all_tool_schemas(self) -> list[dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def list_skills(self) -> list[LoadedSkill]:
        return list(self._skills.values())

    def get_skill(self, name: str) -> LoadedSkill | None:
        return self._skills.get(name)

    def discover_directory(self, root: Path, *, trust_level: TrustLevel = "builtin") -> list[str]:
        """Discover and register skills from `<root>/<skill_name>/manifest.json`."""
        discovered: list[str] = []
        if not root.exists():
            return discovered

        for manifest_path in sorted(root.glob("*/manifest.json")):
            skill_dir = manifest_path.parent
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = SkillManifest(
                name=raw["name"],
                description=raw.get("description", ""),
                version=raw.get("version", "0.1.0"),
                activation_hints=list(raw.get("activation_hints", [])),
                permissions=list(raw.get("permissions", [])),
                dependencies=list(raw.get("dependencies", [])),
                entrypoint=raw.get("entrypoint", "skill.py"),
                trust_level=trust_level,
                enabled=bool(raw.get("enabled", True)),
                source_dir=skill_dir,
            )
            skill_md_path = skill_dir / "SKILL.md"
            skill_md = skill_md_path.read_text(encoding="utf-8") if skill_md_path.exists() else ""
            self._skills[manifest.name] = LoadedSkill(manifest=manifest, skill_md=skill_md)

            if manifest.enabled and trust_level != "untrusted":
                entry_path = skill_dir / manifest.entrypoint
                if entry_path.exists():
                    self._load_entrypoint(manifest.name, entry_path)
            discovered.append(manifest.name)

        return discovered

    def register_programmatic_skill(
        self,
        manifest: SkillManifest,
        *,
        skill_md: str = "",
        tools: list[Tool] | None = None,
    ) -> LoadedSkill:
        loaded = LoadedSkill(manifest=manifest, skill_md=skill_md)
        self._skills[manifest.name] = loaded
        for tool in tools or []:
            self.register_tool(tool)
        return loaded

    def activate_skill(self, name: str) -> tuple[LoadedSkill, list[dict[str, Any]]]:
        """Mark a skill active and return `(LoadedSkill, additional_tool_schemas)` for LFM3."""
        skill = self._skills.get(name)
        if skill is None:
            raise KeyError(f"Unknown skill: {name!r}")
        if not skill.manifest.enabled:
            raise PermissionError(f"Skill {name!r} is disabled in Hangar.")
        if skill.manifest.trust_level == "untrusted" and not skill.tool_names:
            raise PermissionError(
                f"Third-party untrusted skill {name!r} requires explicit sandbox enablement."
            )

        skill.activated = True
        additional = []
        for tool_name in skill.tool_names:
            tool = self._tools.get(tool_name)
            if tool is not None:
                schema = tool.to_schema()
                schema["function"].pop("defer_loading", None)
                additional.append(schema)
        return skill, additional

    def deactivate_all(self) -> None:
        for skill in self._skills.values():
            skill.activated = False

    def format_hangar_index(self) -> str:
        """Compact skill index placed in the base_system prompt."""
        if not self._skills:
            return "No optional Hangar skills installed."
        lines = []
        for skill in sorted(self._skills.values(), key=lambda s: s.manifest.name):
            status = "enabled" if skill.manifest.enabled else "disabled"
            hints = ", ".join(skill.manifest.activation_hints[:4])
            hint_str = f" (hints: {hints})" if hints else ""
            lines.append(f"- {skill.manifest.name} [{status}]: {skill.manifest.description}{hint_str}")
        return "\n".join(lines)

    def _load_entrypoint(self, skill_name: str, entry_path: Path) -> None:
        if (entry_path.parent / "__init__.py").exists() and entry_path.parent.parent.name == "skills":
            module = __import__(
                f"wingman.skills.{skill_name}.{entry_path.stem}",
                fromlist=["register"],
            )
            if hasattr(module, "register"):
                module.register(self)
            return

        mod_name = f"wingman_skill_{skill_name}_{abs(hash(entry_path))}"
        spec = importlib.util.spec_from_file_location(mod_name, entry_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load skill entrypoint {entry_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        if hasattr(module, "register"):
            module.register(self)
