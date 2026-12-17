# Interface Skill (Fleet Agent Orchestration)

Use `delegate_task` to submit asynchronous tasks to an external agent (`claude`, `codex`, `antigravity`).
When the user gives a follow-up instruction or constraint for an existing task (e.g., *"also tell it not to touch the database schema"*), call `steer_task` instead of creating a duplicate task.
Use `task_status` to check progress and `read_task_report` only when the user explicitly requests the full technical report.
Never claim an external agent completed work until its status is verified as `completed`.
