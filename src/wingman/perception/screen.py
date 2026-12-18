"""macOS screen capture supporting window/region crops."""

from __future__ import annotations

import asyncio
from pathlib import Path

from .state import ScreenRegion


async def capture_screen_image(output_path: Path, *, region: ScreenRegion | None = None) -> Path:
    """Capture the screen or a cropped region using macOS `screencapture -x`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["screencapture", "-x"]
    if region is not None:
        cmd.extend(["-R", f"{region.x},{region.y},{region.width},{region.height}"])
    cmd.append(str(output_path))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace").strip() or "screencapture failed")
    return output_path
