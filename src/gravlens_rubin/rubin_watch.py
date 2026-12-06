"""Incremental Vera C. Rubin Observatory (Fink LSST) monitoring and digest module.

Polls Fink LSST across the 35-target master watchlist (22 blind published lenses + 13 follow-up
dossiers), compares epoch counts and latest MJDs against persisted watch state, triggers selective
12-year Gaia + Rubin GP re-fits only on targets with newly arrived epochs, and renders a concise
Markdown digest (optionally enriched via model_router's low-tier `routine_summary` route).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gravlens_rubin.model_router import ModelRouter, ResolvedRoute


@dataclass(frozen=True)
class WatchTargetStatus:
    """Per-target incremental status from a single watch-rubin poll."""

    lens_source_id: int
    name: str
    label: str
    category: str
    priority: int
    n_dia_sources: int
    n_fp_rows: int
    delta_dia_sources: int
    delta_fp_rows: int
    max_mjd: float | None
    bands: str
    baseline_delta_bic: float | None
    baseline_delay_ab_days: float | None
    updated_delta_bic: float | None
    updated_delay_ab_days: float | None
    updated_model: str | None
    has_new_data: bool
    status_flag: str


def load_watch_state(state_path: Path) -> dict[str, dict[str, Any]]:
    """Load persisted per-lens Rubin watch counts from JSON."""
    if not state_path.exists():
        return {}
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "targets" in raw and isinstance(raw["targets"], dict):
        return raw["targets"]
    return raw if isinstance(raw, dict) else {}


def save_watch_state(
    state_path: Path,
    statuses: list[WatchTargetStatus],
    *,
    polled_utc: str,
) -> None:
    """Persist per-lens Rubin watch counts and latest GP metrics to JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_polled_utc": polled_utc,
        "n_targets": len(statuses),
        "targets": {
            str(s.lens_source_id): {
                "name": s.name,
                "label": s.label,
                "n_dia_sources": s.n_dia_sources,
                "n_fp_rows": s.n_fp_rows,
                "max_mjd": s.max_mjd,
                "last_delta_bic": s.updated_delta_bic if s.updated_delta_bic is not None else s.baseline_delta_bic,
                "last_delay_ab_days": (
                    s.updated_delay_ab_days if s.updated_delay_ab_days is not None else s.baseline_delay_ab_days
                ),
            }
            for s in statuses
        },
    }
    state_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def seed_state_from_cached_parquets(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Bootstrap baseline Rubin counts from existing data/raw/rubin*_sources.parquet & *_fp.parquet."""
    seeded: dict[str, dict[str, Any]] = {}
    src_files = sorted(raw_dir.glob("rubin*_sources.parquet"))
    fp_files = sorted(raw_dir.glob("rubin*_fp.parquet"))

    if src_files:
        frames = [pd.read_parquet(p) for p in src_files if p.stat().st_size > 0]
        frames = [f for f in frames if not f.empty and "lens_source_id" in f.columns]
        if frames:
            all_src = pd.concat(frames, ignore_index=True)
            dedup_col = "diaSourceId" if "diaSourceId" in all_src.columns else None
            if dedup_col:
                all_src = all_src.drop_duplicates(subset=["lens_source_id", dedup_col])
            for lid, grp in all_src.groupby("lens_source_id"):
                key = str(int(lid))
                mjd_col = "midpointMjdTai" if "midpointMjdTai" in grp.columns else None
                max_mjd = float(grp[mjd_col].max()) if mjd_col and grp[mjd_col].notna().any() else None
                seeded[key] = {"n_dia_sources": int(len(grp)), "n_fp_rows": 0, "max_mjd": max_mjd}

    if fp_files:
        frames = [pd.read_parquet(p) for p in fp_files if p.stat().st_size > 0]
        frames = [f for f in frames if not f.empty and "lens_source_id" in f.columns]
        if frames:
            all_fp = pd.concat(frames, ignore_index=True)
            dedup_col = "forcedSourceOnDiaObjectId" if "forcedSourceOnDiaObjectId" in all_fp.columns else None
            if dedup_col:
                all_fp = all_fp.drop_duplicates(subset=["lens_source_id", dedup_col])
            for lid, grp in all_fp.groupby("lens_source_id"):
                key = str(int(lid))
                rec = seeded.setdefault(key, {"n_dia_sources": 0, "n_fp_rows": 0, "max_mjd": None})
                rec["n_fp_rows"] = int(len(grp))
                mjd_col = "midpointMjdTai" if "midpointMjdTai" in grp.columns else None
                if mjd_col and grp[mjd_col].notna().any():
                    fp_max = float(grp[mjd_col].max())
                    if rec["max_mjd"] is None or fp_max > float(rec["max_mjd"]):
                        rec["max_mjd"] = fp_max
    return seeded


def compute_watch_statuses(
    watchlist_df: pd.DataFrame,
    sources_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    prev_state: dict[str, dict[str, Any]],
    refit_by_id: dict[int, dict[str, Any]] | None = None,
) -> list[WatchTargetStatus]:
    """Compare freshly polled Fink LSST tables against prior state and optional GP re-fits."""
    refits = refit_by_id or {}

    src_groups = (
        {int(k): v for k, v in sources_df.groupby("lens_source_id")}
        if not sources_df.empty and "lens_source_id" in sources_df.columns
        else {}
    )
    fp_groups = (
        {int(k): v for k, v in fp_df.groupby("lens_source_id")}
        if not fp_df.empty and "lens_source_id" in fp_df.columns
        else {}
    )

    statuses: list[WatchTargetStatus] = []
    for row in watchlist_df.itertuples(index=False):
        lid = int(row.lens_source_id)
        prev = prev_state.get(str(lid), {})
        prev_dia = int(prev.get("n_dia_sources", 0) or 0)
        prev_fp = int(prev.get("n_fp_rows", 0) or 0)

        s_grp = src_groups.get(lid, pd.DataFrame())
        f_grp = fp_groups.get(lid, pd.DataFrame())
        n_dia = int(len(s_grp))
        n_fp = int(len(f_grp))
        d_dia = n_dia - prev_dia
        d_fp = n_fp - prev_fp

        mjd_vals: list[float] = []
        band_set: set[str] = set()
        for df_part in (s_grp, f_grp):
            if not df_part.empty:
                if "midpointMjdTai" in df_part.columns and df_part["midpointMjdTai"].notna().any():
                    mjd_vals.append(float(df_part["midpointMjdTai"].max()))
                if "band" in df_part.columns:
                    band_set.update(str(b) for b in df_part["band"].dropna().unique().tolist())

        max_mjd = max(mjd_vals) if mjd_vals else (float(prev["max_mjd"]) if prev.get("max_mjd") is not None else None)
        has_new = (d_dia > 0) or (d_fp > 0)

        base_bic = float(row.baseline_delta_bic) if pd.notna(getattr(row, "baseline_delta_bic", np.nan)) else None
        base_dt = float(row.baseline_delay_ab_days) if pd.notna(getattr(row, "baseline_delay_ab_days", np.nan)) else None

        rf = refits.get(lid)
        upd_bic = float(rf["best_delta_bic"]) if rf and pd.notna(rf.get("best_delta_bic")) else None
        upd_dt = float(rf["best_delay_ab_days"]) if rf and pd.notna(rf.get("best_delay_ab_days")) else None
        upd_mod = str(rf["best_model"]) if rf and rf.get("best_model") else None

        if has_new and upd_bic is not None and base_bic is not None and (upd_bic - base_bic) >= 3.0:
            flag = "NEW_EPOCHS_BIC_GAIN"
        elif has_new:
            flag = "NEW_RUBIN_EPOCHS"
        elif n_dia > 0 or n_fp > 0:
            flag = "RUBIN_ACTIVE_UNCHANGED"
        else:
            flag = "AWAITING_FIRST_RUBIN_ALERT"

        statuses.append(
            WatchTargetStatus(
                lens_source_id=lid,
                name=str(row.name),
                label=str(row.label),
                category=str(row.category),
                priority=int(row.priority),
                n_dia_sources=n_dia,
                n_fp_rows=n_fp,
                delta_dia_sources=d_dia,
                delta_fp_rows=d_fp,
                max_mjd=max_mjd,
                bands=",".join(sorted(band_set)),
                baseline_delta_bic=base_bic,
                baseline_delay_ab_days=base_dt,
                updated_delta_bic=upd_bic,
                updated_delay_ab_days=upd_dt,
                updated_model=upd_mod,
                has_new_data=has_new,
                status_flag=flag,
            )
        )
    return statuses


def synthesize_routine_brief(
    statuses: list[WatchTargetStatus],
    *,
    router: ModelRouter | None = None,
    live_gemini: bool = False,
) -> tuple[str, ResolvedRoute]:
    """Produce a concise 3-bullet routine astronomer summary via model_router's low tier."""
    active_router = router or ModelRouter()
    route = active_router.resolve("routine_summary")
    active = [s for s in statuses if s.n_dia_sources > 0 or s.n_fp_rows > 0]
    updated = [s for s in statuses if s.has_new_data]

    api_key = os.getenv("GEMINI_API_KEY")
    if not live_gemini or not api_key:
        top_names = ", ".join(f"`{s.label}` (+{s.delta_dia_sources} dia / +{s.delta_fp_rows} fp)" for s in updated[:4])
        if not top_names:
            top_names = "none (all active targets unchanged since previous poll)"
        brief = (
            f"- **Poll Coverage:** Monitored **{len(statuses)}** master watchlist targets "
            f"(**{len(active)}** Rubin-active, **{len(updated)}** with newly arrived epochs).\n"
            f"- **New 2026 Rubin Activity:** {top_names}.\n"
            f"- **Model Routing:** Routine digest bound to tier `{route.tier}` (`{route.model}`, "
            f"thinking=`{route.thinking_level or 'none'}`; deterministic offline summary used)."
        )
        return brief, route

    from google import genai

    compact_rows = [
        {
            "label": s.label,
            "category": s.category,
            "n_dia": s.n_dia_sources,
            "delta_dia": s.delta_dia_sources,
            "n_fp": s.n_fp_rows,
            "delta_fp": s.delta_fp_rows,
            "max_mjd": round(s.max_mjd, 2) if s.max_mjd is not None else None,
            "bands": s.bands,
            "flag": s.status_flag,
            "base_bic": s.baseline_delta_bic,
            "upd_bic": s.updated_delta_bic,
            "upd_dt": s.updated_delay_ab_days,
        }
        for s in active
    ]
    prompt = (
        "Write exactly 3 concise bullet points (<=110 words total) summarizing this Vera C. Rubin "
        "Observatory Fink LSST strong-lens watchlist poll for an astrophysicist. Highlight any "
        "targets with newly arrived epochs, newly refitted delays, or active DDF/WFD cadence.\n\n"
        f"Summary counts: total={len(statuses)}, active={len(active)}, updated={len(updated)}.\n"
        f"Active targets JSON:\n{json.dumps(compact_rows, sort_keys=True)}"
    )
    client = genai.Client(http_options={"timeout": 20_000})
    gen_cfg = {"thinking_level": route.thinking_level} if route.thinking_level else None
    for model_name in route.fallback_models:
        try:
            inter = client.interactions.create(
                model=model_name,
                input=prompt,
                generation_config=gen_cfg,
                store=False,
                timeout=20.0,
            )
            return str(inter.output_text or "").strip(), route
        except Exception as exc:
            msg = str(exc).lower()
            if "not allowed by policy" in msg or "permissiondenied" in type(exc).__name__.lower():
                raise
            continue
    return (
        f"- Monitored {len(statuses)} targets ({len(active)} active, {len(updated)} updated); "
        f"Gemini `{route.model}` unavailable, fell back to deterministic table.",
        route,
    )


def render_watch_digest_markdown(
    statuses: list[WatchTargetStatus],
    *,
    brief_md: str,
    route: ResolvedRoute,
    polled_utc: str | None = None,
) -> str:
    """Render a clean, human-readable Markdown monitoring digest for outputs/rubin_watch/."""
    ts = polled_utc or datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    active = sorted(
        [s for s in statuses if s.n_dia_sources > 0 or s.n_fp_rows > 0],
        key=lambda s: (not s.has_new_data, -(s.delta_fp_rows + s.delta_dia_sources), -s.n_fp_rows, -s.n_dia_sources),
    )
    updated = [s for s in active if s.has_new_data]

    lines = [
        f"# Vera C. Rubin Observatory Live Watchlist Digest ({ts})",
        "",
        f"- **Master Watchlist:** `{len(statuses)}` targets (`{len(active)}` Rubin-active, `{len(updated)}` with new epochs)",
        f"- **Router Policy:** stage `routine_summary` → tier `{route.tier}` (`{route.model}`, fallbacks: `{' -> '.join(route.fallback_models)}`)",
        "",
        "## Executive Brief",
        brief_md,
        "",
        "## Rubin-Active Strong Lenses & Follow-Up Dossiers",
        "",
        "| Target (`lens_source_id`) | Category | `diaSrc` (`Δ`) | `FP` (`Δ`) | Latest MJD | Bands | Baseline $\\Delta\\mathrm{BIC}$ / $\\Delta t$ | Updated GP Fit | Status |",
        "|---|---|---:|---:|---:|---|---|---|---|",
    ]
    if not active:
        lines.append("| *(No Rubin LSST detections yet on this poll)* | — | 0 | 0 | — | — | — | — | `AWAITING_FIRST_RUBIN_ALERT` |")
    else:
        for s in active:
            mjd_str = f"{s.max_mjd:.2f}" if s.max_mjd is not None else "—"
            base_str = (
                f"{s.baseline_delta_bic:+.1f} / {s.baseline_delay_ab_days:+.1f} d"
                if (s.baseline_delta_bic is not None and s.baseline_delay_ab_days is not None)
                else "—"
            )
            upd_str = (
                f"{s.updated_delta_bic:+.1f} / {s.updated_delay_ab_days:+.1f} d (`{s.updated_model}`)"
                if (s.updated_delta_bic is not None and s.updated_delay_ab_days is not None)
                else "—"
            )
            lines.append(
                f"| **{s.label}** (`{s.lens_source_id}`) | `{s.category}` | "
                f"`{s.n_dia_sources}` (`{s.delta_dia_sources:+d}`) | "
                f"`{s.n_fp_rows}` (`{s.delta_fp_rows:+d}`) | `{mjd_str}` | `{s.bands or '—'}` | "
                f"{base_str} | {upd_str} | `{s.status_flag}` |"
            )

    awaiting = [s for s in statuses if s.n_dia_sources == 0 and s.n_fp_rows == 0]
    lines.extend(
        [
            "",
            f"## Awaiting First Rubin LSST Alert (`{len(awaiting)}` Targets)",
            "",
            ", ".join(f"`{s.label}`" for s in awaiting) if awaiting else "_None — all targets active._",
            "",
        ]
    )
    return "\n".join(lines)
