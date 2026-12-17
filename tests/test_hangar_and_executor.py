import asyncio
from pathlib import Path

import pytest

from wingman.config import WingmanPaths
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.memory.store import MemoryStore
from wingman.runtime.session import Session
from wingman.tools.base import AccountRegistry, ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.executor import ActionExecutor, ContinuousActionController
from wingman.tools.permissions import PermissionDecision, PermissionPolicy
from wingman.tools.registry import HangarRegistry
from wingman.tools.router import ToolRouter


def _make_ctx(tmp_path: Path, *, confirm=None, accounts=None) -> tuple[ExecutionContext, BlackBoxLogger]:
    paths = WingmanPaths.from_home(tmp_path)
    paths.ensure_directories()
    bb = BlackBoxLogger.from_paths(paths)
    ctx = ExecutionContext(
        session=Session(),
        paths=paths,
        memory=MemoryStore(paths),
        blackbox=bb,
        keychain=KeychainStore(backend=InMemorySecretBackend()),
        accounts=accounts or AccountRegistry(),
        confirm_callback=confirm,
    )
    ctx.session.activate()
    return ctx, bb


@pytest.mark.asyncio
async def test_executor_enforces_epoch_schema_permissions_accounts_and_rev(tmp_path: Path) -> None:
    registry = HangarRegistry()

    async def _send_mail(args, _ctx):
        return ToolResult(ok=True, summary=f"Sent via {args['account_id']} to {args['to']}")

    registry.register_tool(
        FunctionTool(
            name="send_email",
            description="Send an email",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "account_id": {"type": "string"},
                    "expected_rev": {"type": "integer"},
                },
                "required": ["to"],
            },
            handler=_send_mail,
            required_permissions=frozenset({"email.send"}),
            account_provider="gmail",
        )
    )

    accounts = AccountRegistry({"gmail": ["personal", "school"]})
    approvals: list[str] = []

    async def _approve(_cid: str, _name: str, preview: str) -> bool:
        approvals.append(preview)
        return True

    ctx, bb = _make_ctx(tmp_path, confirm=_approve, accounts=accounts)
    executor = ActionExecutor(registry)

    try:
        # 1. Stale epoch rejected
        stale = await executor.execute("send_email", {"to": "a@b.com"}, ctx, call_epoch=999)
        assert not stale.ok and "STALE_EPOCH" in stale.warnings

        # 2. Invalid schema rejected
        bad_schema = await executor.execute("send_email", {}, ctx, call_epoch=ctx.session.generation_epoch)
        assert not bad_schema.ok and "Missing required argument" in bad_schema.summary

        # 3. Ambiguous multi-account rejected before confirmation
        ambig = await executor.execute("send_email", {"to": "a@b.com"}, ctx, call_epoch=ctx.session.generation_epoch)
        assert not ambig.ok and "ACCOUNT_DISAMBIGUATION_REQUIRED" in ambig.warnings
        assert approvals == []

        # 4. Stale state_rev rejected
        ctx.env_rev = 5
        stale_rev = await executor.execute(
            "send_email",
            {"to": "a@b.com", "account_id": "school", "expected_rev": 4},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert not stale_rev.ok and "STALE_TARGET" in stale_rev.warnings

        # 5. Valid call triggers confirmation and succeeds
        ok_res = await executor.execute(
            "send_email",
            {"to": "prof@school.edu", "account_id": "school", "expected_rev": 5},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert ok_res.ok and "Sent via school" in ok_res.summary
        assert len(approvals) == 1

        # 6. Policy DENY blocks execution
        policy = PermissionPolicy()
        policy.set_tool_rule("send_email", PermissionDecision.DENY)
        denied = await ActionExecutor(registry, policy=policy).execute(
            "send_email",
            {"to": "prof@school.edu", "account_id": "school"},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert not denied.ok and "Permission denied" in denied.summary
    finally:
        bb.close()


@pytest.mark.asyncio
async def test_continuous_action_controller_stops_immediately() -> None:
    ctrl = ContinuousActionController()
    ticks = 0

    async def _tick() -> None:
        nonlocal ticks
        ticks += 1

    await ctrl.start("scroll", _tick, interval_seconds=0.01)
    await asyncio.sleep(0.035)
    assert ctrl.is_running("scroll")
    assert ticks >= 2
    assert await ctrl.stop_all() == 1
    assert not ctrl.is_running("scroll")


def test_hangar_discovery_activation_and_tool_router() -> None:
    registry = HangarRegistry()
    builtin_dir = Path(__file__).resolve().parents[1] / "src" / "wingman" / "skills"
    found = registry.discover_directory(builtin_dir, trust_level="builtin")
    assert "system" in found and "memory" in found

    # System tools start deferred until activated
    assert registry.core_tool_schemas() == []
    skill, additional = registry.activate_skill("system")
    assert skill.activated is True
    names = {t["function"]["name"] for t in additional}
    assert {"open_app", "open_url", "get_current_time", "run_shell"} <= names

    # ToolRouter selects lowest ActionTier unless preferred tier given
    registry.register_tool(
        FunctionTool(
            name="read_mail_browser",
            description="browser",
            parameters={"type": "object", "properties": {}},
            handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
            tier=ActionTier.BROWSER,
        )
    )
    registry.register_tool(
        FunctionTool(
            name="read_mail_api",
            description="api",
            parameters={"type": "object", "properties": {}},
            handler=lambda a, c: None,  # type: ignore[arg-type,return-value]
            tier=ActionTier.API,
        )
    )
    router = ToolRouter(registry)
    assert router.resolve(["read_mail_browser", "read_mail_api"]).name == "read_mail_api"
    assert router.resolve(["read_mail_browser", "read_mail_api"], prefer_tier=ActionTier.BROWSER).name == "read_mail_browser"
