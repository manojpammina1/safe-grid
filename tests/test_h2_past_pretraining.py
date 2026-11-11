import argparse
import hashlib
import json

import pytest

from scripts import pretrain_h2_from_completed_h1 as pretrain


def test_pretraining_excludes_cutoffs_that_could_need_any_h2_rows():
    zones = {
        "east": "America/New_York",
        "central": "America/Chicago",
        "mountain": "America/Denver",
        "west": "America/Los_Angeles",
    }
    assert pretrain.eligible_targets("2026-01-01", list(zones), zones) == ["east", "central"]


def test_pretraining_requires_overall_completed_h1_before_reading_inputs(tmp_path):
    prereg = tmp_path / "plan.yaml"
    prereg.write_text("study: toy\n")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(
        json.dumps(
            {
                "approved": True,
                "prereg_sha256": hashlib.sha256(prereg.read_bytes()).hexdigest(),
            }
        )
    )
    with pytest.raises(PermissionError, match="H1 is complete"):
        pretrain.main(
            argparse.Namespace(prereg=prereg, freeze=freeze, h1_receipt=tmp_path / "missing.json")
        )
