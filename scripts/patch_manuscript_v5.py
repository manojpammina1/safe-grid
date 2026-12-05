"""Patch manuscript v5: remove unverified CGA claims (optional)."""

from __future__ import annotations

from pathlib import Path

REPLACEMENTS = [
    ("CNN-GRU-Attention", "FedResidualMLP (residual MLP)"),
    ("CNN–GRU–Attention", "FedResidualMLP (residual MLP)"),
    ("CGA architecture", "FedResidualMLP architecture"),
    ("proposed CNN", "residual MLP"),
]


def main() -> int:
    try:
        from docx import Document
    except ImportError:
        print("Install: pip install python-docx")
        return 1

    root = Path(__file__).resolve().parents[1]
    src = root / "legacy" / "manuscript" / "manuscript_v5_final.docx"
    dst = root / "legacy" / "manuscript" / "manuscript_v5_normalized.docx"
    if not src.exists():
        print(f"Missing {src}")
        return 1

    doc = Document(str(src))
    n = 0
    for p in doc.paragraphs:
        for old, new in REPLACEMENTS:
            if old in p.text:
                p.text = p.text.replace(old, new)
                n += 1
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for old, new in REPLACEMENTS:
                    if old in cell.text:
                        cell.text = cell.text.replace(old, new)
                        n += 1
    doc.save(str(dst))
    print(f"Wrote {dst} ({n} replacements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
