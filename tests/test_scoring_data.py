import argparse
import hashlib
import json

import pytest

from scripts.prepare_scoring_data import authorize


def test_scoring_preparation_requires_exact_author_approval(tmp_path):
    prereg = tmp_path / "prereg.yaml"
    prereg.write_text("bas: [A]\n")
    freeze = tmp_path / "freeze.json"
    args = argparse.Namespace(split="H1", prereg=prereg, freeze=freeze, h1_receipt=None)
    with pytest.raises(PermissionError, match="sealed"):
        authorize(args)
    freeze.write_text(json.dumps({"approved": True, "prereg_sha256": "wrong"}))
    with pytest.raises(PermissionError, match="hash"):
        authorize(args)
    digest = hashlib.sha256(prereg.read_bytes()).hexdigest()
    freeze.write_text(json.dumps({"approved": True, "prereg_sha256": digest}))
    assert authorize(args) == {"bas": ["A"]}
    args.split = "H2"
    with pytest.raises(PermissionError, match="H1 is complete"):
        authorize(args)
