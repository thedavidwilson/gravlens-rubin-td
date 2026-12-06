"""Configuration models and loader for the GravLens DR4 + Rubin pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from gravlens_rubin.model_router import ModelRouterConfig


class ProjectConfig(BaseModel):
    name: str = "gravlens-rubin-td"
    max_local_footprint_mb: int = 150
    random_seed: int = 42


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    stamps_dir: Path = Path("data/stamps")
    outputs_dir: Path = Path("outputs")


class GaiaConfig(BaseModel):
    tap_sync_url: str = "https://gea.esac.esa.int/tap-server/tap/sync"
    dec_max_deg: float = 15.0
    dec_min_deg: float = -90.0
    min_components: int = 2
    max_components: int = 6
    min_separation_arcsec: float = 0.25
    max_separation_arcsec: float = 6.0
    g_mag_min: float = 14.0
    g_mag_max: float = 21.8
    min_n_obs: int = 5
    query_limit: int = 5000
    timeout_seconds: float = 60.0


class RubinConfig(BaseModel):
    fink_base_url: str = "https://api.lsst.fink-portal.org"
    conesearch_radius_arcsec: float = 4.5
    max_alerts_per_object: int = 500
    request_delay_seconds: float = 0.25
    timeout_seconds: float = 30.0
    bands: list[str] = Field(default_factory=lambda: ["u", "g", "r", "i", "z", "y"])
    pitt_google_table: str = "pitt-alert-broker.lsst.alerts_v11_1"
    site_lat_deg: float = -30.244633
    site_lon_deg: float = -70.749417
    site_elevation_m: float = 2663.0


class AstrometryConfig(BaseModel):
    component_match_radius_arcsec: float = 0.45
    min_epochs_for_alignment: int = 6
    dcr_airmass_warn: float = 1.4


class DRWModelConfig(BaseModel):
    delay_min_days: float = -200.0
    delay_max_days: float = 200.0
    delay_grid_steps: int = 401
    tau_min_days: float = 10.0
    tau_max_days: float = 2000.0
    min_total_epochs: int = 12
    min_component_span_days: float = 30.0
    microlensing_poly_order: int = 1
    delta_bic_threshold: float = 10.0
    enable_x64: bool = True


class StampsConfig(BaseModel):
    pixel_scale_arcsec: float = 0.2
    stretch_percentile_low: float = 1.0
    stretch_percentile_high: float = 99.5
    render_dpi: int = 150
    max_stamps_per_target: int = 3


class GeminiConfig(BaseModel):
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768
    decision_model: str = "gemini-decision-1"
    dossier_model: str = "gemini-3.5-flash-lite"
    artifact_reject_threshold: float = 0.70
    aligned_flicker_accept_threshold: float = 0.65
    min_decision_confidence: float = 0.60


class PipelineConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    gaia: GaiaConfig = Field(default_factory=GaiaConfig)
    rubin: RubinConfig = Field(default_factory=RubinConfig)
    astrometry: AstrometryConfig = Field(default_factory=AstrometryConfig)
    drw_model: DRWModelConfig = Field(default_factory=DRWModelConfig)
    stamps: StampsConfig = Field(default_factory=StampsConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    model_router: ModelRouterConfig = Field(default_factory=ModelRouterConfig)
    root_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    def resolve_path(self, rel_or_abs: Path) -> Path:
        if rel_or_abs.is_absolute():
            return rel_or_abs
        return (self.root_dir / rel_or_abs).resolve()

    def ensure_directories(self) -> None:
        for attr in ("raw_dir", "processed_dir", "stamps_dir", "outputs_dir"):
            self.resolve_path(getattr(self.paths, attr)).mkdir(parents=True, exist_ok=True)


def load_config(
    config_path: Path | str | None = None,
    *,
    load_env: bool = True,
) -> PipelineConfig:
    """Load YAML pipeline config and apply environment overrides."""
    if config_path is None:
        root_dir = Path.cwd()
        candidate = root_dir / "configs" / "pipeline.yaml"
    else:
        candidate = Path(config_path).resolve()
        root_dir = candidate.parent.parent if candidate.parent.name == "configs" else candidate.parent

    if load_env:
        # Load project .env first, then ~/.env if accessible without overriding non-empty values
        load_dotenv(root_dir / ".env", override=False)
        if not os.getenv("GEMINI_API_KEY"):
            os.environ.pop("GEMINI_API_KEY", None)
        try:
            load_dotenv(Path.home() / ".env", override=False)
        except OSError:
            pass

    data: dict = {}
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

    cfg = PipelineConfig.model_validate(data)
    cfg.root_dir = root_dir

    if gaia_url := os.getenv("GAIA_TAP_URL"):
        cfg.gaia.tap_sync_url = gaia_url
    if fink_url := os.getenv("FINK_LSST_API_URL"):
        cfg.rubin.fink_base_url = fink_url.rstrip("/")
    if max_tier := (os.getenv("GRAVLENS_MAX_MODEL_TIER") or "").strip().lower():
        if max_tier in ("low", "medium", "high"):
            cfg.model_router.max_tier = max_tier  # type: ignore[assignment]

    return cfg
