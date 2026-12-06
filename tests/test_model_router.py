"""Unit tests for stage-aware Gemini model_router configuration and quota guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from gravlens_rubin.config import GeminiConfig, load_config
from gravlens_rubin.gemini_triage import (
    CandidateDossierSynthesizer,
    StampDecisionTriager,
    StampEmbedder,
)
from gravlens_rubin.model_router import ModelRouter, ModelRouterConfig


def test_pipeline_yaml_routes_each_stage_to_expected_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRAVLENS_MAX_MODEL_TIER", raising=False)
    monkeypatch.delenv("GRAVLENS_MODEL_TIER_CANDIDATE_DOSSIER", raising=False)

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"
    cfg = load_config(cfg_path, load_env=False)
    router = ModelRouter(cfg.model_router)

    emb = router.resolve("stamp_embedding")
    dec = router.resolve("stamp_triage")
    routine = router.resolve("candidate_dossier")
    esc = router.resolve("escalation_dossier")
    cosmo = router.resolve("cosmology_synthesis")

    assert emb.tier == "embedding" and emb.model == "gemini-embedding-2"
    assert dec.tier == "decision" and dec.model == "gemini-decision-1"
    assert routine.tier == "low" and routine.model == "gemini-3.5-flash-lite"
    assert routine.thinking_level == "minimal"
    # Routine low-tier step must never silently upgrade to medium/high on fallback
    assert routine.fallback_models == ("gemini-3.5-flash-lite",)
    assert esc.tier == "medium" and esc.model == "gemini-4-neon"
    assert cosmo.tier == "high" and cosmo.model == "gemini-4-carbon"


def test_max_tier_cap_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAVLENS_MAX_MODEL_TIER", "low")
    router = ModelRouter(ModelRouterConfig())

    cosmo = router.resolve("cosmology_synthesis")
    assert cosmo.tier == "low"
    assert cosmo.model == "gemini-3.5-flash-lite"
    assert cosmo.was_capped is True
    assert cosmo.fallback_models == ("gemini-3.5-flash-lite",)

    # Specialized non-generative tiers remain untouched by generative max_tier cap
    assert router.resolve("stamp_embedding").model == "gemini-embedding-2"
    assert router.resolve("stamp_triage").model == "gemini-decision-1"

    # Per-stage env override still obeys max_tier ceiling, and opens up when cap is raised
    monkeypatch.setenv("GRAVLENS_MAX_MODEL_TIER", "medium")
    monkeypatch.setenv("GRAVLENS_MODEL_TIER_CANDIDATE_DOSSIER", "high")
    capped = router.resolve("candidate_dossier")
    assert capped.tier == "medium"
    assert capped.model == "gemini-4-neon"
    assert capped.was_capped is True


def test_escalation_and_gemini_triage_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GRAVLENS_MAX_MODEL_TIER", raising=False)
    router = ModelRouter(ModelRouterConfig(allow_fallback_upgrade=True))

    promoted = router.resolve("candidate_dossier", escalate=True)
    assert promoted.tier == "medium"
    assert promoted.model == "gemini-4-neon"
    assert promoted.fallback_models == ("gemini-4-neon", "gemini-3.5-flash-lite", "gemini-4-carbon")

    gcfg = GeminiConfig()
    embedder = StampEmbedder(gcfg, router=router, dry_run=True)
    triager = StampDecisionTriager(gcfg, router=router, dry_run=True)
    synth = CandidateDossierSynthesizer(gcfg, router=router, dry_run=True)

    assert embedder.route.model == "gemini-embedding-2"
    assert triager.route.model == "gemini-decision-1"
    out = synth.generate_dossier({"name": "TEST_LENS"}, stage="candidate_dossier")
    assert "gemini-3.5-flash-lite" in out
    assert "tier=`low`" in out

    out_esc = synth.generate_dossier({"name": "TEST_LENS"}, stage="escalation_dossier")
    assert "gemini-4-neon" in out_esc
    assert "tier=`medium`" in out_esc
