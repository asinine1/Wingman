# Native macOS Computer Control Skill

Follow the semantic-first hierarchy:
1. Call `computer_observe` first to inspect Accessibility elements (`[1] AXButton "Save"`) and `state_rev`.
2. Prefer `computer_ax_click` with `expected_rev` over raw coordinate clicking.
3. Fall back to `computer_ocr` when Accessibility lacks labels, and `computer_vision_query` only when OCR cannot resolve visual content.
4. Use `start_scroll` for continuous scrolling and `stop_scroll` to halt immediately.
