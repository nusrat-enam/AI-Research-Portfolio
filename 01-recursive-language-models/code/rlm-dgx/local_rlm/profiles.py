from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RLM_ROOT = REPO_ROOT / "local_rlm"
COMPOSE_ROOT = LOCAL_RLM_ROOT / "compose"
CONFIG_ROOT = LOCAL_RLM_ROOT / "configs"
OUTPUT_ROOT = LOCAL_RLM_ROOT / "outputs"

DEFAULT_PROFILE_NAME = "single_gpu"
DEFAULT_CONTAINER_NAME = "applied-ai-lab-vllm"


@dataclass(frozen=True)
class LocalHardwareProfile:
    name: str
    description: str
    compose_files: tuple[Path, ...]
    compose_env_file: Path
    output_root: Path
    default_model: str
    default_base_url: str
    default_host_health_url: str
    default_max_context_len: int
    default_gpu_memory_utilization: float
    direct_sweep_models_file: Path
    logged_sweep_candidates_file: Path
    metadata: dict[str, Any]
    vllm_container_name: str = DEFAULT_CONTAINER_NAME


PROFILES: dict[str, LocalHardwareProfile] = {
    "single_gpu": LocalHardwareProfile(
        name="single_gpu",
        description="Current workstation-friendly single consumer GPU profile.",
        compose_files=(COMPOSE_ROOT / "base.yml", COMPOSE_ROOT / "single_gpu.yml"),
        compose_env_file=CONFIG_ROOT / "profiles" / "single_gpu.env",
        output_root=OUTPUT_ROOT / "single_gpu",
        default_model="Qwen/Qwen2.5-3B-Instruct",
        default_base_url="http://vllm:8000/v1",
        default_host_health_url="http://localhost:8000/health",
        default_max_context_len=32_768,
        default_gpu_memory_utilization=0.92,
        direct_sweep_models_file=CONFIG_ROOT / "models" / "single_gpu_direct_sweep.json",
        logged_sweep_candidates_file=CONFIG_ROOT / "models" / "single_gpu_logged_sweep.json",
        metadata={
            "host_class": "single_gpu",
            "gpu_count": 1,
            "intended_machine": "consumer_gpu_workstation",
            "notes": "Preserves the original local setup tuned for a single 16 GB class GPU.",
        },
    ),
    "dgx": LocalHardwareProfile(
        name="dgx",
        description="Scale-up DGX profile tuned for 4 x Tesla V100-DGXS-32GB hardware.",
        compose_files=(COMPOSE_ROOT / "base.yml", COMPOSE_ROOT / "dgx.yml"),
        compose_env_file=CONFIG_ROOT / "profiles" / "dgx.env",
        output_root=OUTPUT_ROOT / "dgx",
        default_model="Qwen/Qwen2.5-14B-Instruct",
        default_base_url="http://vllm:8000/v1",
        default_host_health_url="http://localhost:8000/health",
        default_max_context_len=131_072,
        default_gpu_memory_utilization=0.90,
        direct_sweep_models_file=CONFIG_ROOT / "models" / "dgx_direct_sweep.json",
        logged_sweep_candidates_file=CONFIG_ROOT / "models" / "dgx_logged_sweep.json",
        metadata={
            "host_class": "dgx",
            "gpu_count": 4,
            "gpu_model": "Tesla V100-DGXS-32GB",
            "gpu_arch": "Volta",
            "gpu_memory_gb_each": 32,
            "intended_machine": "nvidia_dgx_station",
            "notes": (
                "Scale-up profile for a 4 x 32 GB V100 DGX station. "
                "Uses Volta-safe defaults such as float16 and realistic dense/quantized model targets."
            ),
        },
    ),
}


def available_profile_names() -> tuple[str, ...]:
    return tuple(PROFILES.keys())


def get_default_profile_name() -> str:
    return DEFAULT_PROFILE_NAME


def get_profile(name: str | None) -> LocalHardwareProfile:
    profile_name = name or DEFAULT_PROFILE_NAME
    if profile_name not in PROFILES:
        raise ValueError(
            f"Unknown local_rlm profile: {profile_name}. Supported profiles: {sorted(PROFILES)}"
        )
    return PROFILES[profile_name]


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid env line in {path}: {raw_line}")
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def build_compose_env(
    profile: LocalHardwareProfile,
    *,
    overrides: dict[str, Any] | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(base_env or os.environ)
    env.update(load_env_file(profile.compose_env_file))
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            env[key] = str(value)
    return env


def compose_file_args(profile: LocalHardwareProfile) -> list[str]:
    args: list[str] = []
    for path in profile.compose_files:
        args.extend(["-f", str(path)])
    return args


def default_runs_output_dir(profile: LocalHardwareProfile) -> Path:
    return profile.output_root / "runs"


def default_local_runs_output_dir(profile: LocalHardwareProfile) -> Path:
    return profile.output_root / "local_runs"


def normalize_serving_overrides(raw_overrides: Any) -> dict[str, str]:
    if raw_overrides is None:
        return {}
    if not isinstance(raw_overrides, dict):
        raise ValueError(f"Invalid serving overrides payload: {raw_overrides!r}")
    return {str(key): str(value) for key, value in raw_overrides.items()}


def _parse_max_model_len(raw_value: Any) -> int | None:
    if raw_value is None:
        return None
    value = str(raw_value).strip()
    if not value or value.lower() == "auto":
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid max model length value: {raw_value!r}") from exc
    if parsed <= 0:
        return None
    return parsed


def effective_max_model_len(
    serving_overrides: dict[str, Any] | None,
    requested_max_context_len: int | None,
) -> int | None:
    """Resolve the server-side max length without raising model-specific safety caps."""
    overrides = serving_overrides or {}
    model_cap = _parse_max_model_len(overrides.get("LAB_VLLM_MAX_MODEL_LEN"))
    if model_cap is None and "LAB_VLLM_MAX_MODEL_LEN" not in overrides:
        model_cap = _parse_max_model_len(overrides.get("VLLM_MAX_MODEL_LEN"))
    if model_cap is None:
        return requested_max_context_len
    if requested_max_context_len is None:
        return model_cap
    return min(model_cap, requested_max_context_len)


def load_direct_sweep_models(profile: LocalHardwareProfile) -> list[dict[str, Any]]:
    payload = json.loads(profile.direct_sweep_models_file.read_text(encoding="utf-8"))
    raw_models = payload.get("models", [])
    if not isinstance(raw_models, list):
        raise ValueError(f"Invalid direct sweep model config in {profile.direct_sweep_models_file}")

    models: list[dict[str, Any]] = []
    for item in raw_models:
        if isinstance(item, str):
            models.append({"model": item, "serving_overrides": {}})
            continue
        if isinstance(item, dict) and isinstance(item.get("model"), str):
            models.append(
                {
                    "model": str(item["model"]),
                    "serving_overrides": normalize_serving_overrides(item.get("serving_overrides")),
                }
            )
            continue
        raise ValueError(f"Invalid direct sweep model entry in {profile.direct_sweep_models_file}: {item!r}")
    return models


def load_logged_sweep_candidates(profile: LocalHardwareProfile) -> list[dict[str, Any]]:
    payload = json.loads(profile.logged_sweep_candidates_file.read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValueError(
            f"Invalid logged sweep candidate config in {profile.logged_sweep_candidates_file}"
        )
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("slug"), str) or not isinstance(
            item.get("model"), str
        ):
            raise ValueError(
                f"Invalid logged sweep candidate entry in {profile.logged_sweep_candidates_file}: {item!r}"
            )
        normalize_serving_overrides(item.get("serving_overrides"))
    return candidates
