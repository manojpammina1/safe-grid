# Current research authorization

The user requires PASSIVE-ONLY operation until their professor approves any
attack simulation and the user explicitly authorizes resuming it.

- Allowed: read public feeds through their normal APIs; preserve evidence;
  make ordinary unaltered-input forecasts; compare them with observed demand;
  inspect health, and run passive checks or checks proving simulations are blocked.
- Do not run attack/fault injection, poisoning, withholding, rollback, biased-input
  or adversarial experiments, including local demonstrations and simulation tests.
- Do not re-enable simulation flags without professor approval reported by the
  user AND explicit user authorization. No environment-variable bypass.
- Do not run the entire legacy experimental test suite without first classifying
  it for this restriction. Reading old code/results does not authorize rerunning it.
- Preserve old experiments and outputs. Do not delete historical evidence.
- No actions against real utility/control systems. Approval for a local experiment
  never authorizes attacking third-party systems.
- Keep the passive collector and ordinary forecast/scoring schedules working.
- No pushes unless explicitly requested.
