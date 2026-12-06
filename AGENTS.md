# Current research authorization

ALL LIVE MONITORING IS STOPPED at the user's explicit request pending a
discussion with Professor Wang. Do not start collectors, data pulls, forecasts,
scoring jobs, training, dashboard servers or schedules until Manoj explicitly
asks to resume. The two V2 tasks are disabled. Preserve existing data.
This instruction supersedes the earlier instruction to keep passive jobs running.

The user requires PASSIVE-ONLY operation until their professor approves any
attack simulation and the user explicitly authorizes resuming it.

- While stopped, only read saved evidence, inspect status, and check that
  execution is blocked. Public-feed pulls, forecasts and comparisons may resume
  only after explicit user authorization. Preserve all existing evidence.
- Do not run attack/fault injection, poisoning, withholding, rollback, biased-input
  or adversarial experiments, including local demonstrations and simulation tests.
- Do not re-enable simulation flags without professor approval reported by the
  user AND explicit user authorization. No environment-variable bypass.
- Do not run the entire legacy experimental test suite without first classifying
  it for this restriction. Reading old code/results does not authorize rerunning it.
- Preserve old experiments and outputs. Do not delete historical evidence.
- No actions against real utility/control systems. Approval for a local experiment
  never authorizes attacking third-party systems.
- Keep all monitoring and forecast/scoring schedules stopped until explicitly resumed.
- No pushes unless explicitly requested.
