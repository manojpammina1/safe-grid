"""Validate API keys and lightweight connectivity checks for data pipelines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import requests

from safegrid.config.env import get_env, load_dotenv
from safegrid.config.logging_config import get_logger

logger = get_logger("config.connections")

CDO_API_ROOT = "https://www.ncei.noaa.gov/cdo-web/api/v2"
EIA_API_ROOT = "https://api.eia.gov/v2"
NCEI_DATA_URL = "https://www.ncei.noaa.gov/access/services/data/v1"


@dataclass
class ConnectionReport:
    eia_key_set: bool = False
    noaa_token_set: bool = False
    eia_ok: bool | None = None
    noaa_ok: bool | None = None
    lcd_ok: bool | None = None
    messages: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Default pipeline (bulk EIA + LCD weather): LCD must work; EIA key optional."""
        if self.lcd_ok is False:
            return False
        if self.eia_key_set and self.eia_ok is False:
            return False
        if self.noaa_token_set and self.noaa_ok is False:
            return False
        return self.lcd_ok is True or (self.noaa_token_set and self.noaa_ok is True)


def _eia_probe(api_key: str, timeout: int = 30) -> tuple[bool, str]:
    """Single lightweight EIA metadata request."""
    url = f"{EIA_API_ROOT}/electricity/rto/region-data/facet/respondent/"
    try:
        resp = requests.get(url, params={"api_key": api_key}, timeout=timeout)
        if resp.status_code == 200 and resp.text.strip():
            return True, "EIA API reachable"
        return False, f"EIA API HTTP {resp.status_code}"
    except requests.RequestException as exc:
        return False, f"EIA API error: {exc}"


def _cdo_token_probe(token: str, timeout: int = 30) -> tuple[bool, str]:
    """Verify CDO v2 token (header ``token`` per NOAA docs)."""
    try:
        resp = requests.get(
            f"{CDO_API_ROOT}/datasets",
            headers={"token": token},
            params={"limit": 1},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return True, "NOAA CDO v2 token accepted"
        return False, f"NOAA CDO v2 HTTP {resp.status_code} (check NOAA_API_TOKEN)"
    except requests.RequestException as exc:
        return False, f"NOAA CDO v2 error: {exc}"


def _lcd_probe(ghcn_id: str = "USW00094728", year: int = 2024, timeout: int = 60) -> tuple[bool, str]:
    """Probe LCD v2 CSV download (primary hourly weather source)."""
    from safegrid.data.noaa import LCD_TEMP_COL, LCD_V2_URL

    url = LCD_V2_URL.format(year=year, ghcn=ghcn_id)
    try:
        resp = requests.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
        chunk = resp.raw.read(4096) if hasattr(resp, "raw") else resp.content[:4096]
        text = chunk.decode("utf-8", errors="ignore")
        if "DATE" in text and LCD_TEMP_COL in text:
            return True, f"NOAA LCD v2 reachable ({ghcn_id} {year})"
        return False, f"NOAA LCD file missing expected columns ({url})"
    except requests.RequestException as exc:
        return False, f"NOAA LCD error: {exc}"


def _noaa_probe(token: str, timeout: int = 60) -> tuple[bool, str]:
    """Probe CDO token + LCD v2 file access."""
    ok_cdo, msg_cdo = _cdo_token_probe(token, timeout=timeout)
    ok_lcd, msg_lcd = _lcd_probe(timeout=timeout)
    if ok_cdo and ok_lcd:
        return True, f"{msg_cdo}; {msg_lcd}"
    if ok_lcd:
        return True, f"{msg_lcd} (CDO token issue: {msg_cdo})"
    return False, f"{msg_cdo}; {msg_lcd}"


def check_connections(
    *,
    probe_eia: bool = True,
    probe_noaa: bool = True,
    probe_lcd: bool = True,
    require_eia: bool = False,
    require_noaa: bool = False,
) -> ConnectionReport:
    """Load .env and probe endpoints for the default bulk + LCD pipeline."""
    load_dotenv()
    report = ConnectionReport()
    report.eia_key_set = bool(get_env("EIA_API_KEY"))
    report.noaa_token_set = bool(get_env("NOAA_API_TOKEN"))

    if require_eia and not report.eia_key_set:
        report.messages.append("Missing EIA_API_KEY in .env (https://www.eia.gov/opendata/register.php)")
    if require_noaa and not report.noaa_token_set:
        report.messages.append(
            "Missing NOAA_API_TOKEN in .env (https://www.ncdc.noaa.gov/cdo-web/token)"
        )

    if probe_lcd:
        time.sleep(0.2)
        ok, msg = _lcd_probe()
        report.lcd_ok = ok
        report.messages.append(msg)

    if probe_eia and report.eia_key_set:
        time.sleep(0.2)
        ok, msg = _eia_probe(get_env("EIA_API_KEY") or "")
        report.eia_ok = ok
        report.messages.append(msg)
    elif not report.eia_key_set:
        report.messages.append("EIA probe skipped (no key; bulk_csv build does not need it)")

    if probe_noaa and report.noaa_token_set:
        time.sleep(0.2)
        ok_cdo, msg_cdo = _cdo_token_probe(get_env("NOAA_API_TOKEN") or "")
        report.noaa_ok = ok_cdo
        report.messages.append(msg_cdo)
    elif probe_noaa and not report.noaa_token_set:
        report.messages.append(
            "NOAA CDO token probe skipped (no token; LCD CSV weather does not require it)"
        )

    return report


def validate_pipeline_keys(
    *,
    source: str = "bulk_csv",
    join_weather: bool = True,
    require_noaa: bool | None = None,
) -> ConnectionReport:
    """Validate keys for a build config without probing (fast) or with probes."""
    load_dotenv()
    require_noaa = False if require_noaa is None else require_noaa
    require_eia = source.lower() in ("api", "eia_api")

    report = ConnectionReport()
    report.eia_key_set = bool(get_env("EIA_API_KEY"))
    report.noaa_token_set = bool(get_env("NOAA_API_TOKEN"))

    if require_eia and not report.eia_key_set:
        raise EnvironmentError(
            "EIA_API_KEY required for source=api. Register at https://www.eia.gov/opendata/register.php"
        )
    if require_noaa and not report.noaa_token_set:
        raise EnvironmentError(
            "NOAA_API_TOKEN required for this config. Register at "
            "https://www.ncdc.noaa.gov/cdo-web/token"
        )

    if not report.eia_key_set and source.lower() == "bulk_csv":
        logger.info("EIA_API_KEY not set — OK for bulk_csv (Zenodo download)")
    if join_weather and not report.noaa_token_set:
        logger.info(
            "NOAA_API_TOKEN not set — OK for LCD v2 CSV weather (public download, no token)"
        )
    if report.noaa_token_set:
        logger.info("NOAA_API_TOKEN loaded from .env (CDO v2; optional for LCD path)")
    if report.eia_key_set:
        logger.info("EIA_API_KEY loaded from .env")

    return report
