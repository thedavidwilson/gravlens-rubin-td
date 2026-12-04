"""Google Gemini multimodal stamp embedding and calibrated triage integration.

Uses current google-genai SDK (>=3.5.0) surfaces:
- gemini-embedding-2 via client.models.embed_content (auto-normalized 768-d image embeddings)
- gemini-decision-1 via v1beta client.decisions.create (calibrated noul/choice/score, 0 output tokens)
- gemini-4-argon via client.interactions.create (optional human-readable candidate dossiers)
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from gravlens_rubin.config import GeminiConfig

STAMP_TRIAGE_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_subtraction_artifact": {
        "type": "noul",
        "instructions": (
            "Does the Difference panel (right) show a subtraction artifact—such as a balanced "
            "positive/negative astrometric dipole, ring-like host-galaxy oversubtraction, bad "
            "pixel column, cosmic ray streak, or edge/template failure—rather than a clean "
            "point-source flux change?"
        ),
    },
    "flicker_aligned_with_gaia_component": {
        "type": "noul",
        "instructions": (
            "Is the dominant positive or negative point-source residual in the Difference panel "
            "spatially centered on one of the overlaid Gaia DR4 GravLens component crosshairs "
            "(A, B, C, ...), especially an off-center secondary component?"
        ),
    },
    "stamp_morphology_class": {
        "type": "choice",
        "instructions": (
            "Classify the physical or instrumental morphology seen across the Science, Template, "
            "and Difference panels together with the provided astrometric/dipole telemetry."
        ),
        "criteria": {
            "off_center_lensed_flicker": (
                "Clean monopolar PSF-like residual in Difference centered on a secondary Gaia "
                "component (B/C/D) or clearly displaced along the Gaia multiplet axis."
            ),
            "nuclear_agn_single": (
                "Clean monopolar PSF-like residual centered strictly on primary component A with "
                "no evidence of secondary image variability."
            ),
            "dipole_astrometric_residual": (
                "Adjacent positive and negative lobes of comparable amplitude indicating PSF "
                "matching, registration, or strong DCR dipole error."
            ),
            "host_galaxy_subtraction_artifact": (
                "Extended ring, diffuse arc, or broad host-galaxy core residual rather than a "
                "compact point source."
            ),
            "cosmic_ray_or_bad_pixel": (
                "Sharp single-pixel spike, linear track, or masked detector defect not matching "
                "the optical PSF."
            ),
            "ambiguous_low_snr": (
                "Noise-dominated Difference panel where no clear point source or artifact stands out."
            ),
        },
    },
    "lens_confirmation_priority": {
        "type": "score",
        "instructions": (
            "Rate the follow-up priority of this Rubin alert stamp for confirming a strongly "
            "lensed quasar candidate from Gaia DR4 GravLens."
        ),
        "criteria": [
            "Reject: obvious subtraction artifact, dipole, cosmic ray, or noise-only stamp.",
            "Low: plausible astrophysical variability but centered on primary only or ambiguous blend.",
            "Medium: clean compact residual partially consistent with a Gaia component.",
            "High: crisp monopolar point-source flickering cleanly aligned with an off-center Gaia GravLens component.",
        ],
    },
}


class StampTriageResult(BaseModel):
    target_id: str
    mode: Literal["live", "dry_run"]
    p_subtraction_artifact: float
    c_subtraction_artifact: float
    p_aligned_with_gaia_component: float
    c_aligned_with_gaia_component: float
    morphology_class: str
    morphology_probabilities: dict[str, float] = Field(default_factory=dict)
    morphology_confidence: float
    priority_score: float
    priority_confidence: float
    disposition: Literal["ACCEPT_HIGH_PRIORITY", "REJECT_ARTIFACT", "ESCALATE_HUMAN_REVIEW"]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D embedding vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def _deterministic_mock_embedding(png_bytes: bytes, dimensions: int) -> np.ndarray:
    """Deterministic unit-norm vector for offline dry-run verification without an API key."""
    seed = int.from_bytes(hashlib.sha256(png_bytes).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=dimensions).astype(np.float32)
    return vec / np.linalg.norm(vec)


class StampEmbedder:
    """Embeds Rubin 30x30 composite stamp PNGs with gemini-embedding-2."""

    def __init__(self, cfg: GeminiConfig, *, dry_run: bool | None = None) -> None:
        self.cfg = cfg
        api_key = os.getenv("GEMINI_API_KEY")
        self.dry_run = (not bool(api_key)) if dry_run is None else dry_run
        self._client: Any = None
        if not self.dry_run:
            from google import genai

            self._client = genai.Client()

    def embed_png(self, png_bytes: bytes) -> np.ndarray:
        """Return an L2-normalized embedding vector for a composite stamp PNG."""
        if self.dry_run:
            return _deterministic_mock_embedding(png_bytes, self.cfg.embedding_dimensions)

        from google.genai import types

        response = self._client.models.embed_content(
            model=self.cfg.embedding_model,
            contents=[
                types.Part.from_bytes(
                    data=png_bytes,
                    mime_type="image/png",
                )
            ],
            config=types.EmbedContentConfig(
                output_dimensionality=self.cfg.embedding_dimensions,
            ),
        )
        values = np.asarray(response.embeddings[0].values, dtype=np.float32)
        norm = float(np.linalg.norm(values))
        return values / norm if norm > 0 else values


class StampDecisionTriager:
    """Runs calibrated multimodal stamp triage with gemini-decision-1 (v1beta Decisions API)."""

    def __init__(self, cfg: GeminiConfig, *, dry_run: bool | None = None) -> None:
        self.cfg = cfg
        api_key = os.getenv("GEMINI_API_KEY")
        self.dry_run = (not bool(api_key)) if dry_run is None else dry_run
        self._client: Any = None
        if not self.dry_run:
            from google import genai

            # Decisions API requires v1beta
            self._client = genai.Client(http_options={"api_version": "v1beta"})

    def _compute_disposition(
        self,
        p_artifact: float,
        c_artifact: float,
        p_aligned: float,
        c_aligned: float,
    ) -> Literal["ACCEPT_HIGH_PRIORITY", "REJECT_ARTIFACT", "ESCALATE_HUMAN_REVIEW"]:
        if (
            p_artifact >= self.cfg.artifact_reject_threshold
            and c_artifact >= self.cfg.min_decision_confidence
        ):
            return "REJECT_ARTIFACT"
        if (
            p_artifact <= (1.0 - self.cfg.artifact_reject_threshold)
            and p_aligned >= self.cfg.aligned_flicker_accept_threshold
            and c_aligned >= self.cfg.min_decision_confidence
        ):
            return "ACCEPT_HIGH_PRIORITY"
        return "ESCALATE_HUMAN_REVIEW"

    def _dry_run_triage(self, target_id: str, metadata: dict[str, Any]) -> StampTriageResult:
        """Physics-heuristic fallback for offline testing when GEMINI_API_KEY is unset."""
        dipole_asym = float(metadata.get("dipole_asymmetry", 0.5))
        peak_offset = float(metadata.get("peak_offset_from_component_arcsec", 0.5))
        nearest_comp = str(metadata.get("peak_nearest_component", "NONE"))

        p_artifact = float(np.clip(1.0 - dipole_asym, 0.05, 0.95))
        p_aligned = float(np.clip(0.92 - peak_offset, 0.05, 0.95)) if nearest_comp != "NONE" else 0.15
        if p_artifact > 0.65:
            morph = "dipole_astrometric_residual"
            score = 0.4
        elif nearest_comp not in ("A", "NONE") and p_aligned > 0.6:
            morph = "off_center_lensed_flicker"
            score = 2.7
        else:
            morph = "nuclear_agn_single"
            score = 1.3

        disp = self._compute_disposition(p_artifact, 0.85, p_aligned, 0.85)
        return StampTriageResult(
            target_id=target_id,
            mode="dry_run",
            p_subtraction_artifact=p_artifact,
            c_subtraction_artifact=0.85,
            p_aligned_with_gaia_component=p_aligned,
            c_aligned_with_gaia_component=0.85,
            morphology_class=morph,
            morphology_probabilities={morph: 0.82},
            morphology_confidence=0.82,
            priority_score=score,
            priority_confidence=0.85,
            disposition=disp,
        )

    def build_request_input(self, png_bytes: bytes, metadata: dict[str, Any]) -> list[dict[str, Any]]:
        """Build the multimodal DecisionInputContent payload (text JSON context + base64 PNG)."""
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        context_text = (
            "Rubin LSST 30x30 cutout triplet (Science, Template, Difference) overlaid with "
            "Gaia DR4 GravLens component crosshairs.\n"
            f"Telemetry JSON: {json.dumps(metadata, sort_keys=True)}"
        )
        return [
            {"type": "text", "text": context_text},
            {"type": "image", "data": b64_png, "mime_type": "image/png"},
        ]

    def triage_stamp(
        self,
        target_id: str,
        png_bytes: bytes,
        metadata: dict[str, Any],
    ) -> StampTriageResult:
        """Evaluate all calibrated stamp-triage questions in a single Decisions API pass."""
        if self.dry_run:
            return self._dry_run_triage(target_id, metadata)

        payload_input = self.build_request_input(png_bytes, metadata)
        result = self._client.decisions.create(
            model=self.cfg.decision_model,
            input=payload_input,
            questions=STAMP_TRIAGE_QUESTIONS,
        )
        answers = result.answers
        art = answers["is_subtraction_artifact"]
        aligned = answers["flicker_aligned_with_gaia_component"]
        morph = answers["stamp_morphology_class"]
        prio = answers["lens_confirmation_priority"]

        p_art = float(art.noul)
        c_art = float(art.confidence)
        p_al = float(aligned.noul)
        c_al = float(aligned.confidence)

        return StampTriageResult(
            target_id=target_id,
            mode="live",
            p_subtraction_artifact=p_art,
            c_subtraction_artifact=c_art,
            p_aligned_with_gaia_component=p_al,
            c_aligned_with_gaia_component=c_al,
            morphology_class=str(morph.choice),
            morphology_probabilities={str(k): float(v) for k, v in (morph.probabilities or {}).items()},
            morphology_confidence=float(morph.confidence),
            priority_score=float(prio.score),
            priority_confidence=float(prio.confidence),
            disposition=self._compute_disposition(p_art, c_art, p_al, c_al),
        )


class CandidateDossierSynthesizer:
    """Synthesizes concise Markdown candidate dossiers using gemini-4-argon (Interactions API)."""

    def __init__(self, cfg: GeminiConfig, *, dry_run: bool | None = None) -> None:
        self.cfg = cfg
        api_key = os.getenv("GEMINI_API_KEY")
        self.dry_run = (not bool(api_key)) if dry_run is None else dry_run
        self._client: Any = None
        if not self.dry_run:
            from google import genai

            self._client = genai.Client()

    def generate_dossier(self, candidate_summary: dict[str, Any]) -> str:
        """Draft a scientific vetting summary for a high-priority lensed quasar candidate."""
        if self.dry_run:
            return (
                f"# Candidate Dossier (Dry Run): {candidate_summary.get('lens_source_id', 'unknown')}\n\n"
                f"Set `GEMINI_API_KEY` in `.env` to generate a full `{self.cfg.dossier_model}` synthesis.\n\n"
                f"```json\n{json.dumps(candidate_summary, indent=2, sort_keys=True)}\n```\n"
            )

        prompt = (
            "You are an extragalactic strong-lensing astrophysicist. Write a concise, rigorous "
            "Markdown vetting dossier (<=300 words) for this Gaia DR4 GravLens + Rubin LSST "
            "lensed quasar candidate. Highlight: (1) Gaia multiplet geometry, (2) Rubin centroid "
            "alignment & DCR hygiene, (3) JAX tinygp DRW time-delay evidence vs. null hypothesis, "
            "(4) Gemini stamp-triage disposition, and (5) recommended follow-up.\n\n"
            f"Candidate JSON:\n{json.dumps(candidate_summary, indent=2, sort_keys=True)}"
        )
        interaction = self._client.interactions.create(
            model=self.cfg.dossier_model,
            input=prompt,
        )
        return str(interaction.output_text or "")
