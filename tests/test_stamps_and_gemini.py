"""Tests for 30x30 FITS stamp processing and Gemini embedding/decision triage."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gravlens_rubin.config import GeminiConfig
from gravlens_rubin.gemini_triage import (
    STAMP_TRIAGE_QUESTIONS,
    CandidateDossierSynthesizer,
    StampDecisionTriager,
    StampEmbedder,
    cosine_similarity,
)
from gravlens_rubin.stamps import (
    compute_stamp_metrics,
    load_stamp_triplet,
    render_stamp_triplet_png,
    synthesize_stamp_triplet_fits,
)


def test_stamp_metrics_distinguish_off_center_flicker_from_dipole(tmp_path: Path) -> None:
    offsets = {"A": (0.0, 0.0), "B": (0.8, 1.0)}
    lens_paths = synthesize_stamp_triplet_fits(
        tmp_path / "lens",
        component_offsets_arcsec=offsets,
        flickering_component="B",
        inject_dipole_artifact=False,
        seed=11,
    )
    art_paths = synthesize_stamp_triplet_fits(
        tmp_path / "art",
        component_offsets_arcsec=offsets,
        inject_dipole_artifact=True,
        seed=12,
    )

    lens_triplet = load_stamp_triplet(lens_paths["science"], lens_paths["template"], lens_paths["difference"])
    art_triplet = load_stamp_triplet(art_paths["science"], art_paths["template"], art_paths["difference"])

    lens_m = compute_stamp_metrics(lens_triplet, component_offsets_arcsec=offsets)
    art_m = compute_stamp_metrics(art_triplet, component_offsets_arcsec=offsets)

    assert lens_m.peak_nearest_component == "B"
    assert lens_m.peak_offset_from_component_arcsec < 0.35
    assert lens_m.dipole_asymmetry > 0.75
    assert art_m.dipole_asymmetry < 0.35

    png_bytes = render_stamp_triplet_png(
        lens_triplet,
        component_offsets_arcsec=offsets,
        out_path=tmp_path / "triplet.png",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "triplet.png").exists()


def test_gemini_dry_run_embedder_and_decision_triager(tmp_path: Path) -> None:
    offsets = {"A": (0.0, 0.0), "B": (0.8, 1.0)}
    lens_paths = synthesize_stamp_triplet_fits(tmp_path, component_offsets_arcsec=offsets, seed=5)
    triplet = load_stamp_triplet(lens_paths["science"], lens_paths["template"], lens_paths["difference"])
    png_bytes = render_stamp_triplet_png(triplet, component_offsets_arcsec=offsets)

    cfg = GeminiConfig()
    embedder = StampEmbedder(cfg, dry_run=True)
    vec1 = embedder.embed_png(png_bytes)
    vec2 = embedder.embed_png(png_bytes)
    assert vec1.shape == (cfg.embedding_dimensions,)
    assert np.isclose(np.linalg.norm(vec1), 1.0, atol=1e-5)
    assert cosine_similarity(vec1, vec2) > 0.9999

    triager = StampDecisionTriager(cfg, dry_run=True)
    req_input = triager.build_request_input(png_bytes, {"peak_snr": 25.0})
    assert req_input[0]["type"] == "text"
    assert req_input[1]["type"] == "image"
    assert req_input[1]["mime_type"] == "image/png"
    assert {"is_subtraction_artifact", "flicker_aligned_with_gaia_component", "stamp_morphology_class", "lens_confirmation_priority"} == set(STAMP_TRIAGE_QUESTIONS.keys())

    res_lens = triager.triage_stamp(
        "lens_B",
        png_bytes,
        {"dipole_asymmetry": 0.95, "peak_offset_from_component_arcsec": 0.08, "peak_nearest_component": "B"},
    )
    assert res_lens.disposition == "ACCEPT_HIGH_PRIORITY"
    assert res_lens.morphology_class == "off_center_lensed_flicker"

    res_art = triager.triage_stamp(
        "dipole_A",
        png_bytes,
        {"dipole_asymmetry": 0.12, "peak_offset_from_component_arcsec": 0.15, "peak_nearest_component": "A"},
    )
    assert res_art.disposition == "REJECT_ARTIFACT"
    assert res_art.morphology_class == "dipole_astrometric_residual"

    synth = CandidateDossierSynthesizer(cfg, dry_run=True)
    dossier = synth.generate_dossier(
        {"lens_source_id": 6808927760200769792, "name": "DR4Gaia210231.676-211944.60"},
        stamp_png_bytes=png_bytes,
    )
    assert "DR4Gaia210231.676-211944.60" in dossier
    assert "stamp_attached=True" in dossier
