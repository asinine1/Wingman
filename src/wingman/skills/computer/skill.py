"""Built-in native macOS Computer skill (AX -> Vision OCR -> On-Demand VLM + CoreGraphics)."""

from __future__ import annotations

from typing import Any

from wingman.perception.macos import DefaultMacOSPlatformProvider
from wingman.perception.platform import MacOSPlatformProvider
from wingman.perception.state import EnvironmentalState, ScreenRegion
from wingman.perception.vision import OnDemandVlm
from wingman.tools.base import ActionTier, ExecutionContext, FunctionTool, ToolResult
from wingman.tools.registry import HangarRegistry

_PLATFORM: MacOSPlatformProvider | None = None
_ENV_STATE = EnvironmentalState()
_VLM: OnDemandVlm | None = None


def set_computer_backends(
    *,
    platform: MacOSPlatformProvider | None = None,
    vlm: OnDemandVlm | None = None,
    env_state: EnvironmentalState | None = None,
) -> None:
    global _PLATFORM, _VLM, _ENV_STATE
    if platform is not None:
        _PLATFORM = platform
    if vlm is not None:
        _VLM = vlm
    if env_state is not None:
        _ENV_STATE = env_state


def get_platform() -> MacOSPlatformProvider:
    global _PLATFORM
    if _PLATFORM is None:
        _PLATFORM = DefaultMacOSPlatformProvider()
    return _PLATFORM


def get_vlm() -> OnDemandVlm:
    global _VLM
    if _VLM is None:
        _VLM = OnDemandVlm()
    return _VLM


def _parse_region(args: dict[str, Any]) -> ScreenRegion | None:
    if all(k in args for k in ("x", "y", "width", "height")):
        return ScreenRegion(
            x=int(args["x"]),
            y=int(args["y"]),
            width=int(args["width"]),
            height=int(args["height"]),
        )
    return None


async def _computer_observe(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    max_el = int(args.get("max_elements", 40))
    snap = await get_platform().observe_ax(max_elements=max_el)
    diff = _ENV_STATE.update(snap)
    ctx.env_rev = _ENV_STATE.rev
    return ToolResult(
        ok=True,
        summary=snap.to_compact_text(max_elements=max_el),
        tainted=True,
        state_changes={
            "app": snap.app_name,
            "window": snap.window_title,
            "state_rev": snap.state_rev,
            "diff_empty": diff.is_empty,
        },
    )


async def _computer_ax_click(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    ref_id = int(args["element_id"])
    platform = get_platform()
    if await platform.ax_press(ref_id):
        snap = await platform.observe_ax()
        _ENV_STATE.update(snap)
        ctx.env_rev = _ENV_STATE.rev
        return ToolResult(ok=True, summary=f"Pressed AX element [{ref_id}].", tainted=True)

    current = _ENV_STATE.current
    el = current.find(ref_id) if current else None
    if el is not None and (el.width > 0 or el.height > 0 or el.x > 0 or el.y > 0):
        cx, cy = el.center
        await platform.click_at(cx, cy)
        return ToolResult(ok=True, summary=f"Clicked center of element [{ref_id}] at ({cx:.0f}, {cy:.0f}).")

    return ToolResult(ok=False, summary=f"Could not resolve AX element [{ref_id}]. Re-run computer_observe.")


async def _computer_click_at(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    x = float(args["x"])
    y = float(args["y"])
    button = str(args.get("button", "left"))
    double = bool(args.get("double", False))
    await get_platform().click_at(x, y, button=button, double=double)  # type: ignore[arg-type]
    return ToolResult(ok=True, summary=f"Clicked ({x:.0f}, {y:.0f}) [{button}].")


async def _computer_type(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    text = str(args["text"])
    await get_platform().type_text(text)
    return ToolResult(ok=True, summary=f"Typed {len(text)} characters.")


async def _computer_keypress(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    keys = str(args["keys"])
    await get_platform().keypress(keys)
    return ToolResult(ok=True, summary=f"Pressed {keys}.")


async def _computer_scroll(args: dict[str, Any], _ctx: ExecutionContext) -> ToolResult:
    direction = str(args.get("direction", "down"))
    amount = int(args.get("amount", 5))
    await get_platform().scroll(direction, amount=amount)  # type: ignore[arg-type]
    return ToolResult(ok=True, summary=f"Scrolled {direction} ({amount}).")


async def _start_scroll(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    direction = str(args.get("direction", "down"))
    speed = str(args.get("speed", "medium")).lower()
    interval = {"slow": 0.30, "medium": 0.14, "fast": 0.06}.get(speed, 0.14)
    if ctx.continuous is None:
        return ToolResult(ok=False, summary="ContinuousActionController is not attached.")
    platform = get_platform()
    await ctx.continuous.start(
        "scroll",
        lambda: platform.scroll(direction, amount=4),  # type: ignore[arg-type]
        interval_seconds=interval,
    )
    return ToolResult(ok=True, summary=f"Started continuous {direction} scroll ({speed}).")


async def _stop_scroll(_args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    if ctx.continuous is None:
        return ToolResult(ok=False, summary="ContinuousActionController is not attached.")
    stopped = await ctx.continuous.stop("scroll")
    return ToolResult(ok=True, summary="Stopped scrolling." if stopped else "No active scroll to stop.")


async def _computer_ocr(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    region = _parse_region(args)
    img_path = ctx.paths.cache_dir / "screen_ocr.png"
    platform = get_platform()
    await platform.capture_screen(img_path, region=region)
    spans = await platform.ocr_image(img_path)
    if not spans:
        return ToolResult(ok=True, summary="OCR found no readable text.", tainted=True)
    lines = [
        f'"{s.text}" @ ({s.x:.0f},{s.y:.0f},{s.width:.0f}x{s.height:.0f}) conf={s.confidence:.2f}'
        for s in spans[:35]
    ]
    return ToolResult(ok=True, summary="\n".join(lines), tainted=True)


async def _computer_vision_query(args: dict[str, Any], ctx: ExecutionContext) -> ToolResult:
    prompt = str(args["prompt"]).strip()
    region = _parse_region(args)
    img_path = ctx.paths.cache_dir / "screen_vlm.png"
    await get_platform().capture_screen(img_path, region=region)
    answer = await get_vlm().inspect(img_path, prompt)
    return ToolResult(ok=True, summary=answer, tainted=True)


def register(registry: HangarRegistry) -> None:
    registry.register_tool(
        FunctionTool(
            name="computer_observe",
            description="Inspect the focused macOS app/window Accessibility elements and state_rev.",
            parameters={"type": "object", "properties": {"max_elements": {"type": "integer"}}},
            handler=_computer_observe,
            tier=ActionTier.AX,
            skill_name="computer",
            required_permissions=frozenset({"computer.observe"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_ax_click",
            description="Activate a macOS Accessibility element by numeric ref ID (requires expected_rev).",
            parameters={
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer"},
                    "expected_rev": {"type": "integer"},
                },
                "required": ["element_id"],
            },
            handler=_computer_ax_click,
            tier=ActionTier.AX,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
            resource_locks=("ui:pointer_keyboard",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_click_at",
            description="Click screen coordinates (x, y) via CoreGraphics.",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "button": {"type": "string"},
                    "double": {"type": "boolean"},
                },
                "required": ["x", "y"],
            },
            handler=_computer_click_at,
            tier=ActionTier.VLM,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
            resource_locks=("ui:pointer_keyboard",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_type",
            description="Type text into the focused macOS control.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=_computer_type,
            tier=ActionTier.AX,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
            resource_locks=("ui:pointer_keyboard",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_keypress",
            description="Send a key or shortcut (e.g. 'return', 'cmd+c').",
            parameters={
                "type": "object",
                "properties": {"keys": {"type": "string"}},
                "required": ["keys"],
            },
            handler=_computer_keypress,
            tier=ActionTier.AX,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
            resource_locks=("ui:pointer_keyboard",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_scroll",
            description="Scroll once in the active macOS window.",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {"type": "string"},
                    "amount": {"type": "integer"},
                },
                "required": ["direction"],
            },
            handler=_computer_scroll,
            tier=ActionTier.AX,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
            resource_locks=("ui:pointer_keyboard",),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="start_scroll",
            description="Begin continuous scrolling until stopped.",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {"type": "string"},
                    "speed": {"type": "string"},
                },
                "required": ["direction"],
            },
            handler=_start_scroll,
            tier=ActionTier.DETERMINISTIC,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="stop_scroll",
            description="Stop continuous scrolling immediately.",
            parameters={"type": "object", "properties": {}},
            handler=_stop_scroll,
            tier=ActionTier.DETERMINISTIC,
            skill_name="computer",
            required_permissions=frozenset({"computer.act"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_ocr",
            description="Capture screen (or cropped region) and recognize text + boxes via Apple Vision OCR.",
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                },
            },
            handler=_computer_ocr,
            tier=ActionTier.OCR,
            skill_name="computer",
            required_permissions=frozenset({"computer.screen"}),
        )
    )
    registry.register_tool(
        FunctionTool(
            name="computer_vision_query",
            description="Capture screen (prefer cropped x,y,width,height) and query on-demand VLM.",
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                },
                "required": ["prompt"],
            },
            handler=_computer_vision_query,
            tier=ActionTier.VLM,
            skill_name="computer",
            required_permissions=frozenset({"computer.screen"}),
        )
    )
