"""Capability-based permission policy evaluated by ActionExecutor."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .base import Tool

CONSEQUENTIAL_PERMISSIONS: frozenset[str] = frozenset(
    {
        "email.send",
        "message.send",
        "file.delete",
        "shell.exec",
        "form.submit",
        "purchase.execute",
        "security.modify",
    }
)


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(slots=True)
class PermissionPolicy:
    """Per-tool, per-skill, and per-capability permission rules."""

    tool_rules: dict[str, PermissionDecision] = field(default_factory=dict)
    skill_rules: dict[str, PermissionDecision] = field(default_factory=dict)
    capability_rules: dict[str, PermissionDecision] = field(default_factory=dict)

    def evaluate(self, tool: Tool) -> PermissionDecision:
        if tool.name in self.tool_rules:
            return self.tool_rules[tool.name]
        if tool.skill_name in self.skill_rules:
            return self.skill_rules[tool.skill_name]

        decision = PermissionDecision.ALLOW
        for cap in tool.required_permissions:
            rule = self.capability_rules.get(cap)
            if rule == PermissionDecision.DENY:
                return PermissionDecision.DENY
            if rule == PermissionDecision.ASK or cap in CONSEQUENTIAL_PERMISSIONS:
                decision = PermissionDecision.ASK

        if tool.requires_confirmation and decision == PermissionDecision.ALLOW:
            return PermissionDecision.ASK
        return decision

    def set_tool_rule(self, tool_name: str, decision: PermissionDecision) -> None:
        self.tool_rules[tool_name] = decision

    def set_skill_rule(self, skill_name: str, decision: PermissionDecision) -> None:
        self.skill_rules[skill_name] = decision
