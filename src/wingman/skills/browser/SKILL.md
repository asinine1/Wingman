# Browser Skill

Always call `browser_observe` first to get numeric element references (`[21] button "To-do"`) and `state_rev`.
Pass `expected_rev` to `browser_click` or `browser_type` so stale element references fail safely instead of clicking the wrong target.
Prefer `browser_scroll` / `browser_navigate` over visual clicking when URLs or semantic refs are known.
