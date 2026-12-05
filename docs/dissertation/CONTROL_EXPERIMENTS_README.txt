SAFE-GRID pre-meeting controls
Author: Manoj Pammina
Initiated: 4 December 2026 (America/New_York)

Canonical checkout:
C:\Users\manoj\Desktop\Freevidya\SAFE-GRID

Original pilot, read only:
C:\Users\manoj\Desktop\PhD\gate_zero_pilot

These are exploratory experiments on already-exposed 2025/2026 dates. They are
not a new dissertation holdout. Existing results/ and configs/prereg_b.yaml are
protected. No private keys, cloud credentials or publisher full texts belong
in the evidence ZIP. No uploads or pushes are performed by these scripts.

Install the project with ml, weather, dissertation and dev optional dependencies.
The existing local venv was used; exact versions are in execution_notes.json.

Run from the canonical checkout with .venv\Scripts\python.exe -B:

scripts\dissertation_pre_meeting.py prepare --pilot-folder <original pilot folder>
scripts\dissertation_pre_meeting.py fetch --workers 12
scripts\dissertation_pre_meeting.py policies
scripts\dissertation_calibration_controls.py
scripts\dissertation_ood_controls.py
scripts\dissertation_selector_stability.py
scripts\dissertation_direct_quantiles.py
scripts\dissertation_simple_selector.py
scripts\dissertation_newer_run_control.py
scripts\dissertation_gpu_controls.py
scripts\dissertation_input_quality.py
scripts\dissertation_source_spot_checks.py
scripts\verify_dissertation_dataset.py
scripts\audit_dissertation_controls.py
scripts\dissertation_pre_meeting.py warmstart
scripts\dissertation_pre_meeting.py uc --workers 24
scripts\refine_dissertation_scheduling.py
 -m pytest -q --junitxml=outputs/dissertation_pre_meeting_v1/pytest_final.xml
scripts\score_dissertation_evidence.py --output <new verification JSON path>
scripts\dissertation_pre_meeting.py report
scripts\package_dissertation_evidence.py --revision 2
scripts\verify_dissertation_archive.py

Main new outputs:
outputs\dissertation_pre_meeting_v1

Review dossier:
reports\dissertation_pre_meeting_20261204

The prepare/policy/calibration/OOD/seed phases preserve their completed outputs.
Fetch and optimization resume individual cached fields/jobs. To run a changed
scientific design, select a new versioned destination rather than relabeling
these files. The reference UC model/case and license are pinned in
benchmark\pglib_uc_reference. The warm start uses only benchmark demand.

Offline score replay checks the saved forecast losses, exceedance counts,
public-key replay fixture and forecast-to-solver input hashes. It does not
independently optimize the unit-commitment problems or prove historical delivery.
Optimization uses a finite time budget; inspect all objective gaps before
interpreting small cost differences. Exact optimizer incumbents can vary with
execution timing even when mathematical inputs and random seeds are fixed.
The archive verifier checks every member hash and CRC, then relocates the minimal
score-replay inputs under outputs/ and reruns the scorer without the source pilot
folder. Its verification receipt is written beside the ZIP after creation.

The config date label was corrected from created_utc to initiated_local_date.
Original config bytes and their SHA-256 remain config_at_run_start.json; no
experimental setting changed. The actual UTC start is in input_manifest.json.

The draft prospective protocol is configs\dissertation_prospective_draft.json.
Its unresolved fields intentionally remain UNKNOWN. It starts no collection,
claims no independent timestamp anchor and permits no prospective scoring.
The exploratory runner projects date metadata first and rejects any date outside
the closed 2024 development and 2025/2026 sample calendars before opening targets.

Main scientific decision:
Do not pitch the tested coupled gate as an established novel defense. Read the
completed comparison, ablation, calibration and scheduling results first. The
advisor pitch should focus on the narrowed trust/evidence-to-decision question.
The strongest newer-source, directly cost-sensitive control has a positive mean
poisoning effect but a six-window bootstrap interval including zero. Do not call
this a statistically confirmed general threat, an equivalence result, or evidence
that the tested security gate works. The targeted review covers ten research
texts (nine study families), two standards and one partially accessible paper.

The scheduling screen originally left 1,118 of 3,811 jobs above the 2% gap target.
Refinement uses 120/360-second budgets and forecast-only benchmark warm starts.
Retained plans are selected by planning objective and valid lower bounds, never
by realized evaluation cost. All attempts are retained. Read the final precision
summary before interpreting effects; worker/solver hours are not elapsed time.

The GPU extension uses existing frozen local/centralized neural checkpoints.
It adds no training or future dates. Primary CUDA score replay verifies 163,296
records; neural arms add 11,940 daily records. Selected-date CPU/GPU inference
agrees within 0.03125 MW. A full-year validation lag of 9,971,121 MW exposed a
2 MW cancellation/roundoff case; a documented scale-aware numerical guard is
not a data-quality repair. GPU work is batched and short; HiGHS uses the CPU.

The source audit traces 18 extreme train/validation demand records to raw EIA
rows and different archived adjusted/imputed values. A source hash does not
establish physical truth. No selected pilot day directly triggers the diagnostic
screen, but frozen training and calibration inherit the history. A versioned
quality/as-of policy and affected reruns remain necessary. No current dataset,
model, old result or old preregistration is silently repaired. Explicitly named
superseded audit files are retained; the corrected audit applies end-hour minus
one hour, and all reported sensitivities cluster the six seasonal windows.
