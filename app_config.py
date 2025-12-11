from __future__ import annotations

"""
Centralised configuration helpers for the vibration diagnosis app.

All file-system paths now live here so new environments can override them via
environment variables without touching the main UI module.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import os


@dataclass(frozen=True)
class ModelAssets:
    severity_model: Path
    severity_keys: Path
    pattern_model: Path
    pattern_keys: Path


@dataclass(frozen=True)
class AppConfig:
    version: str
    base_dir: Path
    data_dir: Path
    ml_outputs_dir: Path
    ia_dir: Path
    iso_thresholds: Tuple[float, float, float]
    analysis_window_seconds: float
    gravity_ms2: float
    filter_note_text: str
    assets: ModelAssets


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if value:
        return Path(value).expanduser().resolve()
    return default.resolve()


def _latest_model_file(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    candidates = []
    for entry in root.iterdir():
        if entry.is_dir():
            candidate = entry / filename
            if candidate.is_file():
                candidates.append(candidate)
    if not candidates:
        return None
    candidates.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return candidates[0]


def build_app_config() -> AppConfig:
    base_dir = Path(os.getenv("APP_BASE_DIR", Path(__file__).resolve().parent)).resolve()
    ml_outputs_dir = _env_path("ML_OUTPUTS_DIR", base_dir / "ml_outputs")
    ia_dir = _env_path("IA_DIR", base_dir / "IA")
    data_dir = _env_path("APP_DATA_DIR", base_dir / "data")

    severity_model = _env_path("PATH_SEV_MODEL", ia_dir / "model_aligned" / "model.pkl")
    severity_keys = _env_path("PATH_SEV_KEYS", ia_dir / "model_aligned" / "feature_keys.json")

    default_pattern_model = _latest_model_file(ml_outputs_dir, "pattern_model.pkl")
    if default_pattern_model is None:
        default_pattern_model = ml_outputs_dir / "20251020_153733" / "pattern_model.pkl"
    pattern_model = _env_path("PATH_PAT_MODEL", default_pattern_model)

    pattern_keys = _env_path(
        "PATH_PAT_KEYS",
        ia_dir / "model_patterns" / "feature_keys.json",
    )

    filter_note = os.getenv(
        "FILTER_NOTE_TEXT",
        "Señal filtrada 1X (Butterworth); uso visual, diagnóstico basado en señal cruda.",
    )

    assets = ModelAssets(
        severity_model=severity_model,
        severity_keys=severity_keys,
        pattern_model=pattern_model,
        pattern_keys=pattern_keys,
    )

    return AppConfig(
        version=os.getenv("APP_VERSION", "v1.0.0"),
        base_dir=base_dir,
        data_dir=data_dir,
        ml_outputs_dir=ml_outputs_dir,
        ia_dir=ia_dir,
        iso_thresholds=tuple(
            float(os.getenv(key, default))
            for key, default in zip(
                ("ISO_A_THRESHOLD", "ISO_B_THRESHOLD", "ISO_C_THRESHOLD"),
                (2.8, 4.5, 7.1),
            )
        ),
        analysis_window_seconds=float(os.getenv("ANALYSIS_WINDOW_SECONDS", "3.0")),
        gravity_ms2=float(os.getenv("GRAVITY_M_S2", "9.80665")),
        filter_note_text=filter_note,
        assets=assets,
    )


APP_CONFIG = build_app_config()


def ensure_data_dir() -> Path:
    """
    Guarantees the upload directory exists and returns it.

    The UI uses this path for Flet's upload_dir argument so we centralise the
    logic here for easier testing and reuse.
    """

    APP_CONFIG.data_dir.mkdir(parents=True, exist_ok=True)
    return APP_CONFIG.data_dir
