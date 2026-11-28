import pytest

from local_rlm.profiles import (
    compose_file_args,
    effective_max_model_len,
    get_profile,
    load_direct_sweep_models,
    load_logged_sweep_candidates,
)


def test_single_gpu_profile_uses_base_and_overlay_compose_files() -> None:
    profile = get_profile("single_gpu")

    args = compose_file_args(profile)

    assert args == [
        "-f",
        str(profile.compose_files[0]),
        "-f",
        str(profile.compose_files[1]),
    ]


def test_dgx_profile_has_multi_gpu_defaults() -> None:
    profile = get_profile("dgx")

    assert profile.metadata["host_class"] == "dgx"
    assert profile.metadata["gpu_count"] == 4
    assert profile.metadata["gpu_model"] == "Tesla V100-DGXS-32GB"
    assert profile.default_max_context_len >= 131_072


def test_profile_model_configs_are_non_empty() -> None:
    single_gpu = get_profile("single_gpu")
    dgx = get_profile("dgx")

    assert load_direct_sweep_models(single_gpu)
    assert load_direct_sweep_models(dgx)
    assert load_logged_sweep_candidates(single_gpu)
    assert load_logged_sweep_candidates(dgx)

    assert all("model" in item for item in load_direct_sweep_models(single_gpu))
    assert all("model" in item for item in load_direct_sweep_models(dgx))


def test_logged_sweep_candidates_include_required_fields() -> None:
    profile = get_profile("dgx")

    candidates = load_logged_sweep_candidates(profile)

    assert all("slug" in item and "model" in item for item in candidates)
    assert any(item["model"] == "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4" for item in candidates)
    assert any("serving_overrides" in item for item in candidates)


def test_effective_max_model_len_keeps_lower_model_specific_cap() -> None:
    serving_overrides = {"LAB_VLLM_MAX_MODEL_LEN": "65536"}

    assert effective_max_model_len(serving_overrides, 131_072) == 65_536


def test_effective_max_model_len_uses_global_cap_when_it_is_lower() -> None:
    serving_overrides = {"LAB_VLLM_MAX_MODEL_LEN": "131072"}

    assert effective_max_model_len(serving_overrides, 32_768) == 32_768


def test_dgx_70b_candidates_have_safe_server_context_caps() -> None:
    profile = get_profile("dgx")
    candidates = {
        item["slug"]: item for item in load_logged_sweep_candidates(profile)
    }

    for slug in ("llama33_70b", "deepseek_r1_distill_llama_70b"):
        overrides = candidates[slug].get("serving_overrides", {})
        assert effective_max_model_len(
            overrides,
            131_072,
        ) == 65_536
        assert overrides["LAB_VLLM_DISABLE_CUSTOM_ALL_REDUCE"] == "1"
        assert overrides["LAB_VLLM_ENABLE_CHUNKED_PREFILL"] == "0"


def test_local_vllm_backend_is_registered() -> None:
    pytest.importorskip("dotenv")

    from rlm.clients import get_client

    client = get_client(
        "local_vllm",
        {
            "model_name": "Qwen/Qwen2.5-3B-Instruct",
            "base_url": "http://localhost:8000/v1",
            "api_key": "EMPTY",
        },
    )

    assert client.__class__.__name__ == "LocalVLLMClient"
