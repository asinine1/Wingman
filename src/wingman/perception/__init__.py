"""External environmental state, Accessibility, ScreenCapture, Apple Vision OCR, and On-Demand VLM."""

from .ax import AccessibilityInspector
from .macos import DefaultMacOSPlatformProvider
from .ocr import recognize_text_apple_vision
from .platform import MacOSPlatformProvider, MouseButton, ScrollDir
from .screen import capture_screen_image
from .state import AccessibilitySnapshot, EnvironmentalState, OcrSpan, ScreenRegion, StateDiff, UiElement
from .vision import MlxVlmBackend, OnDemandVlm, VlmBackend

__all__ = [
    "AccessibilityInspector",
    "AccessibilitySnapshot",
    "DefaultMacOSPlatformProvider",
    "EnvironmentalState",
    "MacOSPlatformProvider",
    "MlxVlmBackend",
    "MouseButton",
    "OcrSpan",
    "OnDemandVlm",
    "ScreenRegion",
    "ScrollDir",
    "StateDiff",
    "UiElement",
    "VlmBackend",
    "capture_screen_image",
    "recognize_text_apple_vision",
]
