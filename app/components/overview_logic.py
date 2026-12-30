"""Pure data-to-display logic for the Exchanger Overview page (no Streamlit calls)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from app.components.banners import forbidden_word_check
from app.components.client import DataSource
from app.components.display import (
    assert_display_contract,
    assumption_text,
    format_interval,
    format_value,
    mode_badge,
)

_MAX_CHART_ROWS = 5000
_PAGE_LIMIT = 2000


def fetch_steady_pages(
    source: DataSource,
    exchanger_id: str,
    max_rows: int = _MAX_CHART_ROWS,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Fetch paginated steady results up to ``max_rows`` and report truncation."""
    items: list[dict[str, Any]] = []
    offset = 0
    total = 0

    while len(items) < max_rows:
        limit = min(_PAGE_LIMIT, max_rows - len(items))
        page = source.steady_results(exchanger_id, offset=offset, limit=limit)
        batch = list(page.get("items", []))
        total = int(page.get("total", len(batch)))
        if not batch:
            break
        items.extend(batch)
        offset += len(batch)
        if offset >= total:
            break

    truncated = total > max_rows
    return items[:max_rows], total, truncated


def build_overview_view_model(
    exchanger_id: str,
    payload: Mapping[str, Any],
    steady_items: Sequence[Mapping[str, Any]],
    total_steady_items: int,
    register: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate display contracts and prepare KPIs, chart DataFrame, and diagnosis rows."""
    dw = dict(payload.get("data_window", {}))
    window_str = f"{dw.get('start', '')}..{dw.get('end', '')}"
    mode = str(payload.get("mode", "relative"))

    kappa_block = dict(payload.get("kappa", {}))
    kappa_vm = dict(kappa_block["kappa"])
    n_win_vm = dict(kappa_block["n_windows"])

    rf_series = dict(payload.get("rf_series", {}))
    latest_rf_vm = dict(rf_series["latest_rf"])
    latest_u_vm = dict(rf_series["latest_u_act"])

    # Compute steady balance pass rate (calculated from measured flow/temperature inputs)
    steady_only = [row for row in steady_items if bool(row.get("steady"))]
    if steady_only:
        pass_count = sum(
            1 for row in steady_only if "balance" not in str(row.get("flags", "")).lower()
        )
        pass_rate_pct = 100.0 * float(pass_count) / float(len(steady_only))
    else:
        pass_rate_pct = 0.0
    balance_vm: dict[str, Any] = {
        "value": pass_rate_pct,
        "unit": "%",
        "classification": "calculated",
        "data_window": window_str,
        "assumption_ids": ["ENERGY-01"],
    }

    for vm in (kappa_vm, n_win_vm, latest_rf_vm, latest_u_vm, balance_vm):
        assert_display_contract(vm)

    kappa_text = format_value(kappa_vm)
    kappa_caption = (
        f"Windows: {n_win_vm.get('value', 0)} {n_win_vm.get('unit', 'windows')} "
        f"[{n_win_vm.get('classification', 'diagnosed')}] | {format_interval(kappa_vm)}"
    )
    rf_text = format_value(latest_rf_vm)
    rf_caption = format_interval(latest_rf_vm)
    u_text = format_value(latest_u_vm)
    balance_text = format_value(balance_vm, decimals=1)

    header = f"Exchanger {exchanger_id} — Overview"
    window_caption = f"Data window (UTC): {dw.get('start', '')} to {dw.get('end', '')}"
    badge = mode_badge(mode, n_windows=n_win_vm.get("value", "n"))

    # Combine assumption IDs referenced across KPIs/chart
    seen_assumptions: list[str] = []
    for aid in [*kappa_vm.get("assumption_ids", []), "HT-01", "HT-02", "ENERGY-01"]:
        if aid not in seen_assumptions:
            seen_assumptions.append(str(aid))
    assump_caption = assumption_text({"assumption_ids": seen_assumptions}, register)

    # Build steady DataFrame for charting (attaching P5/P95 from dashboard series if aligned)
    steady_df = pd.DataFrame(list(steady_items))
    if not steady_df.empty:
        steady_df["timestamp"] = pd.to_datetime(steady_df["timestamp"], utc=True)
        p5_seq = rf_series.get("rf_p5", {}).get("values", [])
        p95_seq = rf_series.get("rf_p95", {}).get("values", [])
        if len(p5_seq) >= len(steady_df) and len(p95_seq) >= len(steady_df):
            steady_df["rf_p5"] = p5_seq[: len(steady_df)]
            steady_df["rf_p95"] = p95_seq[: len(steady_df)]

    flags_summary = dict(payload.get("flags_summary", {}))
    raw_counts = dict(flags_summary.get("diagnosis_counts", {}))
    diagnosis_rows: list[dict[str, Any]] = []
    for cls_name, entry in sorted(raw_counts.items()):
        entry_map = dict(entry)
        assert_display_contract(entry_map)
        diagnosis_rows.append(
            {
                "diagnosis_class": str(cls_name),
                "count": format_value(entry_map, decimals=0),
            }
        )
    diag_caption = "diagnosed: row-level rules, see Diagnosis page (later)"

    for txt in (
        header,
        window_caption,
        badge,
        kappa_text,
        kappa_caption,
        rf_text,
        rf_caption,
        u_text,
        balance_text,
        assump_caption,
        diag_caption,
    ):
        forbidden_word_check(txt)

    return {
        "header": header,
        "window_caption": window_caption,
        "mode": mode,
        "mode_badge": badge,
        "kpis": {
            "kappa": {
                "label": "Calibration factor κ",
                "value": kappa_text,
                "caption": kappa_caption,
            },
            "latest_rf": {"label": "Latest R_f", "value": rf_text, "caption": rf_caption},
            "latest_u": {"label": "Latest U_act", "value": u_text, "caption": ""},
            "balance_pass": {
                "label": "Steady balance pass rate",
                "value": balance_text,
                "caption": "",
            },
        },
        "steady_df": steady_df,
        "truncated": total_steady_items > _MAX_CHART_ROWS,
        "assumptions_caption": assump_caption,
        "diagnosis_rows": diagnosis_rows,
        "diagnosis_caption": diag_caption,
    }
