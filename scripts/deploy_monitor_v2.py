"""Non-destructive compatibility deployment; V1 evidence and database stay intact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safegrid.monitor.config import ROOT


def deploy():
    destination = Path(r"C:\Users\manoj\Desktop\PhD\safegrid_live_monitor")
    backup = ROOT / "outputs/live_monitor_v2_backup"
    previous = json.loads((backup / "source_manifest.json").read_text())
    code = [
        "config.py",
        "db.py",
        "rfc3161.py",
        "collector.py",
        "predict_nightly.py",
        "app.py",
        "setup_scheduler.ps1",
        "README.md",
    ]
    for name in code:
        path = destination / name
        if (
            name in previous
            and hashlib.sha256(path.read_bytes()).hexdigest() != previous[name]["sha256"]
        ):
            raise RuntimeError(
                f"V1 source changed since backup: {name}; preserve it before redeploying"
            )
    bootstrap = f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
    for name in ["config", "db", "rfc3161"]:
        (destination / (name + ".py")).write_text(
            '"""V2 compatibility import. Original V1 preserved in the canonical backup ZIP."""\n'
            + bootstrap
            + f"from safegrid.monitor.{name} import *  # noqa: F403\n",
            encoding="utf-8",
        )
    (destination / "app.py").write_text(
        bootstrap + "from safegrid.monitor.app import main\nmain()\n", encoding="utf-8"
    )
    for name, command in [("collector", "collect"), ("predict_nightly", "dispatch")]:
        (destination / (name + ".py")).write_text(
            bootstrap
            + "from safegrid.monitor.cli import main\n"
            + f"if __name__ == '__main__':\n    sys.argv = [sys.argv[0], {command!r}]\n"
            + "    main()\n",
            encoding="utf-8",
        )
    (destination / "setup_scheduler.ps1").write_text(
        f"& '{ROOT / 'scripts/setup_monitor_v2_scheduler.ps1'}' @args\n", encoding="utf-8"
    )
    config = destination / ".streamlit"
    config.mkdir(exist_ok=True)
    (config / "config.toml").write_text(
        '[server]\naddress="127.0.0.1"\nport=8502\nheadless=true\n[browser]\ngatherUsageStats=false\n',
        encoding="utf-8",
    )
    (destination / "START_SAFE_GRID_V2.cmd").write_text(
        '@echo off\r\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "'
        + str(ROOT / "scripts/monitor_v2.ps1")
        + '" -Action Dashboard\r\npause\r\n'
    )
    (destination / "README.md").write_text(
        "# SAFE-GRID Shadow Monitor V2\n\nDouble-click START_SAFE_GRID_V2.cmd, then open "
        "http://127.0.0.1:8502. The dashboard is local only.\n\n"
        f"Canonical source: {ROOT / 'safegrid/monitor'}\n\n"
        f"V2 state: {ROOT / 'outputs/live_monitor_v2'}\n\n"
        f"V1 backup: {backup / 'V1_original.zip'}\n\n"
        "The original live_monitor.db and raw_snapshots are preserved. "
        "V1 entry points now forward to V2. Nightly prediction calls the due-BA dispatcher. "
        "See docs/monitor_v2.rst and the advisor guide for limitations.\n",
        encoding="utf-8",
    )
    manifest = {
        str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in destination.rglob("*")
        if p.is_file() and (p.name in code or p.name in ["config.toml", "START_SAFE_GRID_V2.cmd"])
    }
    (backup / "deployment_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"deployed": str(destination), "files": list(manifest)}, indent=2))


if __name__ == "__main__":
    deploy()
