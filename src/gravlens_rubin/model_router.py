"""Stage-aware Gemini model tier router to avoid burning high-tier quota on routine steps."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

ModelTier = Literal["embedding", "decision", "low", "medium", "high"]
GenerativeTier = Literal["low", "medium", "high"]

_GENERATIVE_RANK: dict[str, int] = {"low": 0, "medium": 1, "high": 2}
_RANK_TO_GENERATIVE: tuple[GenerativeTier, ...] = ("low", "medium", "high")


class TierSpec(BaseModel):
    """Concrete Gemini model and thinking configuration for a single tier."""

    model: str
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None


class ModelRouterConfig(BaseModel):
    """Declarative stage-to-tier routing policy loaded from configs/pipeline.yaml."""

    enabled: bool = True
    max_tier: GenerativeTier = "high"
    allow_fallback_upgrade: bool = False
    tiers: dict[str, TierSpec] = Field(
        default_factory=lambda: {
            "embedding": TierSpec(model="gemini-embedding-2", thinking_level=None),
            "decision": TierSpec(model="gemini-decision-1", thinking_level=None),
            "low": TierSpec(model="gemini-3.5-flash-lite", thinking_level="minimal"),
            "medium": TierSpec(model="gemini-4-neon", thinking_level="low"),
            "high": TierSpec(model="gemini-4-carbon", thinking_level="medium"),
        }
    )
    fallback_order: list[GenerativeTier] = Field(default_factory=lambda: ["low", "medium", "high"])
    stage_routes: dict[str, str] = Field(
        default_factory=lambda: {
            "stamp_embedding": "embedding",
            "stamp_triage": "decision",
            "routine_summary": "low",
            "candidate_dossier": "low",
            "escalation_dossier": "medium",
            "cosmology_synthesis": "high",
        }
    )


@dataclass(frozen=True)
class ResolvedRoute:
    """Resolved model routing decision for a specific pipeline stage."""

    stage: str
    tier: str
    model: str
    thinking_level: str | None
    fallback_models: tuple[str, ...]
    was_capped: bool = False


class ModelRouter:
    """Routes pipeline stages to the lowest appropriate Gemini model tier."""

    def __init__(self, cfg: ModelRouterConfig | None = None) -> None:
        self.cfg = cfg or ModelRouterConfig()

    def _effective_max_tier(self) -> GenerativeTier:
        env_cap = (os.getenv("GRAVLENS_MAX_MODEL_TIER") or "").strip().lower()
        if env_cap in _GENERATIVE_RANK:
            # Take the stricter cap between config and environment
            if _GENERATIVE_RANK[env_cap] < _GENERATIVE_RANK[self.cfg.max_tier]:
                return env_cap  # type: ignore[return-value]
            return env_cap  # type: ignore[return-value]
        return self.cfg.max_tier

    def _cap_tier(self, tier: str, max_tier: GenerativeTier) -> tuple[str, bool]:
        if tier not in _GENERATIVE_RANK:
            return tier, False
        if _GENERATIVE_RANK[tier] > _GENERATIVE_RANK[max_tier]:
            return max_tier, True
        return tier, False

    def _escalate_tier(self, tier: str) -> str:
        if tier not in _GENERATIVE_RANK:
            return tier
        next_rank = min(_GENERATIVE_RANK[tier] + 1, len(_RANK_TO_GENERATIVE) - 1)
        return _RANK_TO_GENERATIVE[next_rank]

    def resolve(
        self,
        stage: str,
        *,
        tier_override: str | None = None,
        escalate: bool = False,
    ) -> ResolvedRoute:
        """Resolve a pipeline stage to its concrete model, thinking level, and safe fallback chain."""
        env_key = f"GRAVLENS_MODEL_TIER_{stage.upper()}"
        env_override = (os.getenv(env_key) or "").strip().lower()

        if tier_override is not None:
            requested_tier = tier_override.strip().lower()
        elif env_override:
            requested_tier = env_override
        elif self.cfg.enabled:
            requested_tier = self.cfg.stage_routes.get(stage, "low").strip().lower()
        else:
            requested_tier = "low"

        if escalate:
            requested_tier = self._escalate_tier(requested_tier)

        max_tier = self._effective_max_tier()
        final_tier, was_capped = self._cap_tier(requested_tier, max_tier)

        if final_tier not in self.cfg.tiers:
            raise ValueError(
                f"Unknown model tier '{final_tier}' for stage '{stage}'. "
                f"Configured tiers: {sorted(self.cfg.tiers.keys())}"
            )

        spec = self.cfg.tiers[final_tier]
        fallbacks: list[str] = [spec.model]

        # Build safe fallback chain for generative tiers: degrade gracefully (closest lower tier first),
        # and only allow upward fallback when allow_fallback_upgrade is explicitly enabled.
        if final_tier in _GENERATIVE_RANK:
            cur_rank = _GENERATIVE_RANK[final_tier]
            cap_rank = _GENERATIVE_RANK[max_tier]
            lower_tiers = sorted(
                (t for t in self.cfg.fallback_order if t in self.cfg.tiers and _GENERATIVE_RANK[t] < cur_rank),
                key=lambda t: _GENERATIVE_RANK[t],
                reverse=True,
            )
            higher_tiers = (
                sorted(
                    (
                        t
                        for t in self.cfg.fallback_order
                        if t in self.cfg.tiers and cur_rank < _GENERATIVE_RANK[t] <= cap_rank
                    ),
                    key=lambda t: _GENERATIVE_RANK[t],
                )
                if self.cfg.allow_fallback_upgrade
                else []
            )
            for cand_tier in (*lower_tiers, *higher_tiers):
                cand_model = self.cfg.tiers[cand_tier].model
                if cand_model not in fallbacks:
                    fallbacks.append(cand_model)

        return ResolvedRoute(
            stage=stage,
            tier=final_tier,
            model=spec.model,
            thinking_level=spec.thinking_level,
            fallback_models=tuple(fallbacks),
            was_capped=was_capped,
        )

    def describe_routes(self) -> list[dict[str, str]]:
        """Return a summary table of all configured stage routes for CLI inspection."""
        rows: list[dict[str, str]] = []
        for stage in self.cfg.stage_routes:
            r = self.resolve(stage)
            rows.append(
                {
                    "stage": r.stage,
                    "tier": f"{r.tier} (capped)" if r.was_capped else r.tier,
                    "model": r.model,
                    "thinking_level": r.thinking_level or "—",
                    "fallbacks": " -> ".join(r.fallback_models),
                }
            )
        return rows
