"""Apple Vision OCR (VNRecognizeTextRequest via PyObjC or Swift CLI fallback)."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path

from .state import OcrSpan

_SWIFT_OCR_SCRIPT = r"""
import Foundation
import ImageIO
import Vision

let args = CommandLine.arguments
guard args.count > 1 else { exit(1) }
let url = URL(fileURLWithPath: args[1])
guard let imgSource = CGImageSourceCreateWithURL(url as CFURL, nil),
      let cgImg = CGImageSourceCreateImageAtIndex(imgSource, 0, nil) else {
    exit(2)
}
let width = Double(cgImg.width)
let height = Double(cgImg.height)
var items: [[String: Any]] = []
let req = VNRecognizeTextRequest { request, _ in
    guard let results = request.results as? [VNRecognizedTextObservation] else { return }
    for obs in results {
        guard let cand = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        items.append([
            "text": cand.string,
            "x": box.origin.x * width,
            "y": (1.0 - box.origin.y - box.size.height) * height,
            "width": box.size.width * width,
            "height": box.size.height * height,
            "confidence": cand.confidence,
        ])
    }
}
req.recognitionLevel = .accurate
let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
try handler.perform([req])
let jsonData = try JSONSerialization.data(withJSONObject: items, options: [])
print(String(data: jsonData, encoding: .utf8) ?? "[]")
"""

_COMPILED_OCR_BIN: Path | None = None


async def _ensure_ocr_binary() -> Path:
    global _COMPILED_OCR_BIN
    if _COMPILED_OCR_BIN is not None and _COMPILED_OCR_BIN.exists():
        return _COMPILED_OCR_BIN

    cache_dir = Path(os.environ.get("WINGMAN_HOME") or tempfile.gettempdir()) / "wingman_bin_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "wingman-vision-ocr"
    if bin_path.exists():
        _COMPILED_OCR_BIN = bin_path
        return bin_path

    src_path = cache_dir / "wingman-vision-ocr.swift"
    src_path.write_text(_SWIFT_OCR_SCRIPT, encoding="utf-8")
    proc = await asyncio.create_subprocess_exec(
        "swiftc",
        "-O",
        str(src_path),
        "-o",
        str(bin_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace").strip() or "swiftc failed")
    _COMPILED_OCR_BIN = bin_path
    return bin_path


def _has_pyobjc_vision() -> bool:
    try:
        import Quartz  # type: ignore[import-not-found]  # noqa: F401
        import Vision  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


async def recognize_text_apple_vision(image_path: Path) -> list[OcrSpan]:
    """Run Apple Vision text recognition returning text, pixel boxes, and confidence."""
    if not image_path.exists():
        raise FileNotFoundError(f"OCR image not found: {image_path}")

    if _has_pyobjc_vision():
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: _ocr_pyobjc(image_path))

    bin_path = await _ensure_ocr_binary()
    proc = await asyncio.create_subprocess_exec(
        str(bin_path),
        str(image_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace").strip() or "Apple Vision OCR failed")
    raw = stdout.decode("utf-8", errors="replace").strip()
    data = json.loads(raw) if raw else []
    return [
        OcrSpan(
            text=str(item["text"]),
            x=float(item["x"]),
            y=float(item["y"]),
            width=float(item["width"]),
            height=float(item["height"]),
            confidence=float(item["confidence"]),
        )
        for item in data
    ]


def _ocr_pyobjc(image_path: Path) -> list[OcrSpan]:
    import Quartz  # type: ignore[import-not-found]
    import Vision  # type: ignore[import-not-found]
    from Foundation import NSURL  # type: ignore[import-not-found]

    url = NSURL.fileURLWithPath_(str(image_path))
    source = Quartz.CGImageSourceCreateWithURL(url, None)
    cg_img = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
    width = float(Quartz.CGImageGetWidth(cg_img))
    height = float(Quartz.CGImageGetHeight(cg_img))

    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_img, None)
    handler.performRequests_error_([req], None)

    spans: list[OcrSpan] = []
    for obs in req.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        cand = cands[0]
        box = obs.boundingBox()
        spans.append(
            OcrSpan(
                text=str(cand.string()),
                x=float(box.origin.x * width),
                y=float((1.0 - box.origin.y - box.size.height) * height),
                width=float(box.size.width * width),
                height=float(box.size.height * height),
                confidence=float(cand.confidence()),
            )
        )
    return spans
