import asyncio
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from wingman.config import WingmanPaths
from wingman.memory.blackbox import BlackBoxLogger
from wingman.memory.keychain import InMemorySecretBackend, KeychainStore
from wingman.memory.store import MemoryStore
from wingman.perception.ocr import recognize_text_apple_vision
from wingman.perception.state import AccessibilitySnapshot, EnvironmentalState, OcrSpan, ScreenRegion, UiElement
from wingman.perception.vision import OnDemandVlm
from wingman.runtime.session import Session
from wingman.skills.computer.skill import set_computer_backends
from wingman.tools.base import AccountRegistry, ExecutionContext
from wingman.tools.executor import ActionExecutor
from wingman.tools.registry import HangarRegistry


def test_environmental_state_computes_minimal_diffs() -> None:
    env = EnvironmentalState()
    s1 = AccessibilitySnapshot(
        app_name="Google Chrome",
        window_title="Classroom / To-do",
        state_rev=1,
        elements=[
            UiElement(ref_id=18, role="AXStaticText", label="loading indicator"),
            UiElement(ref_id=21, role="AXButton", label="To-do"),
        ],
    )
    d1 = env.update(s1)
    assert d1.app_changed and d1.window_changed and len(d1.added) == 2

    s2 = AccessibilitySnapshot(
        app_name="Google Chrome",
        window_title="Classroom / To-do",
        state_rev=2,
        elements=[
            UiElement(ref_id=21, role="AXButton", label="To-do"),
            UiElement(ref_id=42, role="AXButton", label="Calculus III Problem Set"),
        ],
    )
    d2 = env.update(s2)
    assert not d2.app_changed and not d2.window_changed
    assert [e.label for e in d2.added] == ["Calculus III Problem Set"]
    assert [e.label for e in d2.removed] == ["loading indicator"]
    compact = d2.to_compact_text(s2.app_name, s2.window_title)
    assert "ADDED:" in compact and "REMOVED:" in compact


class _FakePlatform:
    def __init__(self) -> None:
        self.pressed: list[int] = []
        self.clicked: list[tuple[float, float]] = []
        self.scrolls: list[tuple[str, int]] = []
        self.regions_captured: list[ScreenRegion | None] = []

    async def observe_ax(self, *, max_elements: int = 40) -> AccessibilitySnapshot:
        return AccessibilitySnapshot(
            app_name="Notes",
            window_title="Math Notes",
            state_rev=1,
            elements=[
                UiElement(ref_id=1, role="AXButton", label="New Note", x=100, y=50, width=80, height=24),
            ],
        )

    async def ax_press(self, ref_id: int) -> bool:
        self.pressed.append(ref_id)
        return True

    async def ax_set_value(self, ref_id: int, value: str) -> bool:
        return True

    async def capture_screen(self, output_path: Path, *, region: ScreenRegion | None = None) -> Path:
        self.regions_captured.append(region)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake-png")
        return output_path

    async def ocr_image(self, image_path: Path) -> list[OcrSpan]:
        return [OcrSpan(text="Calculus III", x=20, y=30, width=100, height=20, confidence=0.98)]

    async def click_at(self, x: float, y: float, *, button="left", double=False) -> None:
        self.clicked.append((x, y))

    async def type_text(self, text: str) -> None:
        return None

    async def keypress(self, keys: str) -> None:
        return None

    async def scroll(self, direction: str, amount: int = 5) -> None:
        self.scrolls.append((direction, amount))


class _FakeVlmBackend:
    def __init__(self) -> None:
        self.loaded = False

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def query(self, image_path: Path, prompt: str, *, max_tokens: int = 256) -> str:
        self.loaded = True
        return f"Visual answer for {prompt}"

    def unload(self) -> None:
        self.loaded = False


@pytest.mark.asyncio
async def test_computer_skill_ax_ocr_ondemand_vlm_and_continuous_scroll(tmp_path: Path) -> None:
    paths = WingmanPaths.from_home(tmp_path)
    paths.ensure_directories()
    bb = BlackBoxLogger.from_paths(paths)
    registry = HangarRegistry()
    registry.discover_directory(Path(__file__).resolve().parents[1] / "src" / "wingman" / "skills")
    registry.activate_skill("computer")

    platform = _FakePlatform()
    vlm_backend = _FakeVlmBackend()
    vlm = OnDemandVlm(vlm_backend, unload_after_query=True)
    set_computer_backends(platform=platform, vlm=vlm, env_state=EnvironmentalState())

    ctx = ExecutionContext(
        session=Session(),
        paths=paths,
        memory=MemoryStore(paths),
        blackbox=bb,
        keychain=KeychainStore(backend=InMemorySecretBackend()),
        accounts=AccountRegistry(),
    )
    ctx.session.activate()
    executor = ActionExecutor(registry)

    try:
        obs = await executor.execute("computer_observe", {}, ctx, call_epoch=ctx.session.generation_epoch)
        assert obs.ok and '[1] AXButton "New Note"' in obs.summary

        # Semantic AXPress preferred over physical click
        clk = await executor.execute(
            "computer_ax_click",
            {"element_id": 1, "expected_rev": ctx.env_rev},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert clk.ok and platform.pressed == [1] and platform.clicked == []

        # Cropped OCR works and taints context
        ocr = await executor.execute(
            "computer_ocr",
            {"x": 10, "y": 20, "width": 300, "height": 150},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert ocr.ok and ocr.tainted and "Calculus III" in ocr.summary
        assert platform.regions_captured[-1] == ScreenRegion(10, 20, 300, 150)

        # On-demand VLM unloads immediately after query (0 GB idle)
        vq = await executor.execute(
            "computer_vision_query",
            {"prompt": "Describe the icon", "x": 0, "y": 0, "width": 200, "height": 200},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert vq.ok and "Visual answer" in vq.summary
        assert vlm.is_loaded is False

        # Continuous scroll runs and halts on P0
        st = await executor.execute(
            "start_scroll",
            {"direction": "down", "speed": "fast"},
            ctx,
            call_epoch=ctx.session.generation_epoch,
        )
        assert st.ok
        await asyncio.sleep(0.1)
        assert len(platform.scrolls) >= 1
        stopped = await executor.handle_p0_halt()
        assert stopped == 1
    finally:
        await executor.handle_p0_halt()
        bb.close()


@pytest.mark.asyncio
async def test_apple_vision_ocr_reads_synthetic_image(tmp_path: Path) -> None:
    img_path = tmp_path / "ocr_sample.png"
    img = Image.new("RGB", (500, 140), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=42)
    draw.text((24, 40), "WINGMAN 2026", fill=(0, 0, 0), font=font)
    img.save(img_path)

    spans = await recognize_text_apple_vision(img_path)
    joined = " ".join(s.text for s in spans).upper()
    assert "WINGMAN" in joined
