#!/usr/bin/env python3
"""Day-3 preflight checker for legacy GPU and model compatibility.

The checker uses the Python standard library for its core logic. Optional
torch and triton imports are attempted only when runtime probing is needed, so
model configuration checks and simulated architecture checks remain available
on hosts where those packages are absent.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SM_CHOICES = (70, 75, 80, 86, 89, 90)


def positive_int(value: str) -> int:
    """Parse a positive integer for the tensor-parallel size."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive integer")
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def make_check(
    check_id: str,
    severity: str,
    message: str,
    recommendation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a serializable check record with a stable identifier."""
    result: Dict[str, Any] = {
        "id": check_id,
        "severity": severity,
        "message": message,
    }
    if recommendation:
        result["recommendation"] = recommendation
    if details:
        result["details"] = details
    return result


def status_for_checks(checks: Sequence[Dict[str, Any]]) -> str:
    """Return OK, WARN, or CRITICAL for a collection of checks."""
    highest = "OK"
    for check in checks:
        severity = check.get("severity", "INFO")
        if severity == "CRITICAL":
            return "CRITICAL"
        if severity == "WARN":
            highest = "WARN"
    return highest


def _as_int(value: Any) -> Optional[int]:
    """Convert an integer-like configuration value without accepting booleans."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _as_dict(value: Any) -> Dict[str, Any]:
    """Return value as a dictionary or an empty dictionary."""
    return value if isinstance(value, dict) else {}


def _collect_named_ints(
    config: Dict[str, Any],
    text_config: Dict[str, Any],
    key: str,
) -> Tuple[List[int], List[str]]:
    """Collect integer values for a key from top-level and text_config."""
    values: List[int] = []
    sources: List[str] = []
    for source, mapping in (("config", config), ("text_config", text_config)):
        if key not in mapping:
            continue
        parsed = _as_int(mapping.get(key))
        if parsed is not None:
            values.append(parsed)
            sources.append(source)
    return values, sources


def _collect_group_sizes(
    config: Dict[str, Any],
    text_config: Dict[str, Any],
) -> Tuple[List[int], List[str]]:
    """Collect quantization group_size values from supported config locations."""
    values: List[int] = []
    sources: List[str] = []
    for source, mapping in (("config", config), ("text_config", text_config)):
        quantization = mapping.get("quantization_config")
        if isinstance(quantization, dict) and "group_size" in quantization:
            parsed = _as_int(quantization.get("group_size"))
            if parsed is not None:
                values.append(parsed)
                sources.append(source + ".quantization_config")
        if "group_size" in mapping:
            parsed = _as_int(mapping.get("group_size"))
            if parsed is not None:
                values.append(parsed)
                sources.append(source + ".group_size")
    return values, sources


def _unique_in_order(values: Sequence[Any]) -> List[Any]:
    """Return unique values while preserving their first-seen order."""
    result: List[Any] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def load_model_config(model_dir: Optional[str]) -> Dict[str, Any]:
    """Load config.json from a model directory and return a load result."""
    result: Dict[str, Any] = {
        "provided": model_dir is not None,
        "model_dir": None,
        "config_path": None,
        "config": None,
        "status": "SKIP",
        "checks": [],
    }
    if not model_dir:
        result["checks"].append(
            make_check(
                "model_dir_not_provided",
                "INFO",
                "No model directory was provided; model compatibility checks were skipped.",
            )
        )
        return result

    model_path = Path(model_dir).expanduser()
    config_path = model_path / "config.json"
    result["model_dir"] = str(model_path)
    result["config_path"] = str(config_path)

    if not config_path.is_file():
        result["status"] = "WARN"
        result["checks"].append(
            make_check(
                "model_config_not_found",
                "WARN",
                "The model directory does not contain a readable config.json.",
                "Pass --model-dir pointing to a HuggingFace model directory with config.json.",
            )
        )
        return result

    try:
        loaded = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        result["status"] = "WARN"
        result["checks"].append(
            make_check(
                "model_config_load_error",
                "WARN",
                "config.json could not be parsed: " + type(exc).__name__ + ".",
                "Verify that config.json is valid UTF-8 JSON and readable by this user.",
            )
        )
        return result

    if not isinstance(loaded, dict):
        result["status"] = "WARN"
        result["checks"].append(
            make_check(
                "model_config_not_object",
                "WARN",
                "config.json must contain a JSON object at the top level.",
            )
        )
        return result

    result["config"] = loaded
    result["status"] = "OK"
    return result
def analyze_model_config(
    config: Dict[str, Any],
    model_dir: Optional[str],
    tp: int,
) -> Dict[str, Any]:
    """Evaluate MoE sharding, quantization groups, PLE, and MTP metadata."""
    checks: List[Dict[str, Any]] = []
    text_config = _as_dict(config.get("text_config"))
    moe_values, moe_sources = _collect_named_ints(
        config, text_config, "moe_intermediate_size"
    )
    group_values, group_sources = _collect_group_sizes(config, text_config)

    unique_moe = _unique_in_order(moe_values)
    unique_groups = _unique_in_order(group_values)
    if len(unique_moe) > 1:
        checks.append(
            make_check(
                "moe_intermediate_size_mismatch",
                "WARN",
                "Multiple moe_intermediate_size values were found in config and text_config.",
                "Use a single consistent MoE intermediate size before starting the server.",
                {"values": unique_moe, "sources": moe_sources},
            )
        )
    if len(unique_groups) > 1:
        checks.append(
            make_check(
                "quantization_group_size_mismatch",
                "WARN",
                "Multiple quantization group_size values were found in the model configuration.",
                "Use one consistent group_size across the quantized model configuration.",
                {"values": unique_groups, "sources": group_sources},
            )
        )

    moe_intermediate_size = unique_moe[0] if unique_moe else None
    group_size = unique_groups[0] if unique_groups else None
    local_moe_dim: Optional[int] = None
    sharding_divisible: Optional[bool] = None

    if moe_intermediate_size is None:
        checks.append(
            make_check(
                "moe_intermediate_size_not_found",
                "INFO",
                "moe_intermediate_size was not found in config or text_config; TP sharding alignment was not evaluated.",
            )
        )
    elif group_size is None:
        checks.append(
            make_check(
                "quantization_group_size_not_found",
                "INFO",
                "quantization_config.group_size was not found; MoE group-size alignment was not evaluated.",
            )
        )
    else:
        local_moe_dim = moe_intermediate_size // tp
        sharding_divisible = moe_intermediate_size % tp == 0
        if group_size <= 0:
            checks.append(
                make_check(
                    "quantization_group_size_not_grouped",
                    "INFO",
                    "The configured quantization group_size is non-positive, so grouped sharding checks do not apply.",
                    details={"group_size": group_size},
                )
            )
        else:
            misaligned = (
                local_moe_dim <= group_size
                or local_moe_dim % group_size != 0
                or not sharding_divisible
            )
            alignment_details = {
                "moe_intermediate_size": moe_intermediate_size,
                "group_size": group_size,
                "tp": tp,
                "local_moe_dim": local_moe_dim,
                "moe_intermediate_size_divisible_by_tp": sharding_divisible,
                "group_size_sources": group_sources,
                "moe_intermediate_size_sources": moe_sources,
            }
            if misaligned:
                checks.append(
                    make_check(
                        "moe_down_proj_group_misalignment",
                        "CRITICAL",
                        "MoE down_proj group-size misalignment: local_moe_dim="
                        + str(local_moe_dim)
                        + " with group_size="
                        + str(group_size)
                        + ". This can corrupt GPTQ/AutoRound Marlin sharding or produce gibberish output.",
                        "Keep tp <= 4, use expert parallelism such as --tp 4 --ep 4, or align -m/--moe-intermediate-size to 1024 so local_moe_dim > group_size and local_moe_dim % group_size == 0.",
                        alignment_details,
                    )
                )
            else:
                checks.append(
                    make_check(
                        "moe_down_proj_group_alignment_ok",
                        "INFO",
                        "MoE down_proj sharding is group-aligned for this tp and quantization group_size.",
                        details=alignment_details,
                    )
                )

    ngram_value = None
    ngram_present = False
    for mapping in (text_config, config):
        if "ngram_vocab_size_base" in mapping:
            ngram_present = True
            ngram_value = _as_int(mapping.get("ngram_vocab_size_base"))
            break
    if ngram_present:
        checks.append(
            make_check(
                "ple_present",
                "INFO",
                "PLE metadata is present via ngram_vocab_size_base.",
                details={"ngram_vocab_size_base": ngram_value},
            )
        )

    mtp_keys = sorted(
        str(key) for key in text_config.keys() if "mtp" in str(key).lower()
    )
    if mtp_keys:
        checks.append(
            make_check(
                "mtp_present",
                "INFO",
                "MTP metadata is present in text_config.",
                details={"keys": mtp_keys},
            )
        )

    return {
        "status": status_for_checks(checks),
        "model_dir": str(Path(model_dir).expanduser()) if model_dir else None,
        "config_path": str(Path(model_dir).expanduser() / "config.json")
        if model_dir
        else None,
        "model_type": config.get("model_type") or text_config.get("model_type"),
        "architectures": config.get("architectures"),
        "moe_intermediate_size": moe_intermediate_size,
        "quantization_group_size": group_size,
        "local_moe_dim": local_moe_dim,
        "tp": tp,
        "ple": {
            "present": ngram_present,
            "ngram_vocab_size_base": ngram_value,
        },
        "mtp": {"present": bool(mtp_keys), "keys": mtp_keys},
        "checks": checks,
    }


def inspect_model_compatibility(model_dir: Optional[str], tp: int) -> Dict[str, Any]:
    """Load and analyze model metadata, preserving load diagnostics on failure."""
    loaded = load_model_config(model_dir)
    if loaded.get("config") is None:
        return {
            "status": loaded["status"],
            "model_dir": loaded.get("model_dir"),
            "config_path": loaded.get("config_path"),
            "model_type": None,
            "architectures": None,
            "moe_intermediate_size": None,
            "quantization_group_size": None,
            "local_moe_dim": None,
            "tp": tp,
            "ple": {"present": False, "ngram_vocab_size_base": None},
            "mtp": {"present": False, "keys": []},
            "checks": loaded["checks"],
        }
    analyzed = analyze_model_config(loaded["config"], model_dir, tp)
    analyzed["checks"] = loaded["checks"] + analyzed["checks"]
    analyzed["status"] = status_for_checks(analyzed["checks"])
    return analyzed


def _format_exception(exc: BaseException) -> str:
    """Return a compact exception label without a traceback."""
    text = str(exc).strip()
    return type(exc).__name__ + (": " + text if text else "")


def collect_runtime_info(check_cuda: bool = True) -> Tuple[Any, Dict[str, Any]]:
    """Try optional torch and triton imports and collect runtime metadata."""
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_available": False,
        "torch_version": None,
        "cuda_checked": check_cuda,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_version": None,
        "torch_error": None,
        "triton_available": False,
        "triton_version": None,
        "triton_error": None,
    }
    torch_module = None
    try:
        import torch as imported_torch

        torch_module = imported_torch
        info["torch_available"] = True
        info["torch_version"] = getattr(imported_torch, "__version__", None)
        info["cuda_version"] = getattr(
            getattr(imported_torch, "version", None), "cuda", None
        )
        if check_cuda:
            try:
                info["cuda_available"] = bool(imported_torch.cuda.is_available())
                if info["cuda_available"]:
                    info["cuda_device_count"] = int(
                        imported_torch.cuda.device_count()
                    )
            except Exception as exc:
                info["torch_error"] = _format_exception(exc)
    except Exception as exc:
        info["torch_error"] = _format_exception(exc)

    try:
        import triton as imported_triton

        info["triton_available"] = True
        info["triton_version"] = getattr(imported_triton, "__version__", None)
    except Exception as exc:
        info["triton_error"] = _format_exception(exc)

    return torch_module, info
def _device_label(device_index: int, device_name: Optional[str]) -> str:
    """Build a compact GPU label for check messages."""
    if device_name:
        return "GPU " + str(device_index) + " (" + str(device_name) + ")"
    return "GPU " + str(device_index)


def _architecture_checks_for_sm(
    sm: int,
    device_index: int,
    device_name: Optional[str],
    kv_cache_dtype: str,
) -> List[Dict[str, Any]]:
    """Build architecture checks for one SM value."""
    checks: List[Dict[str, Any]] = []
    label = _device_label(device_index, device_name)
    details = {
        "device_index": device_index,
        "device_name": device_name,
        "sm": sm,
    }

    def add(
        check_id: str,
        severity: str,
        message: str,
        recommendation: Optional[str] = None,
    ) -> None:
        checks.append(
            make_check(
                check_id,
                severity,
                message,
                recommendation=recommendation,
                details=dict(details),
            )
        )

    if sm < 80:
        add(
            "no_bfloat16_hw",
            "WARN",
            label
            + " is SM"
            + str(sm)
            + " and lacks hardware bfloat16 support; use float16 compute for this GPU.",
            "--dtype float16",
        )
    else:
        add(
            "bfloat16_hw_available",
            "INFO",
            label + " is SM" + str(sm) + " and supports bfloat16 compute.",
        )

    if sm == 70:
        add(
            "no_gptq_marlin",
            "WARN",
            label
            + " is SM70; GPTQ Marlin requires SM75 or newer. Use a Triton W4A16 fallback or a compatible kernel backend.",
            "Select a Triton W4A16 fallback for GPTQ/AutoRound weights on SM70.",
        )
    elif sm >= 75:
        add(
            "gptq_marlin_available",
            "INFO",
            label + " meets the SM75+ requirement for GPTQ Marlin.",
        )

    if sm < 89:
        message = (
            label
            + " is SM"
            + str(sm)
            + " (< SM89) and has no native Triton E4M3 FP8 path; "
            + "software bitwise IEEE FP8 E4M3FN decode is required."
        )
        if sm == 86:
            message += (
                " The Tsukinokan-Sglang SM86 bitwise E4M3FN shim is required "
                "for FP8 PLE and FP8 E4M3 KV."
            )
        add(
            "no_native_triton_fp8",
            "WARN",
            message,
            "Use the SM86/SM8x bitwise E4M3FN software path for FP8 E4M3 data, or avoid FP8 E4M3 on this GPU.",
        )
    else:
        add(
            "native_triton_fp8_available",
            "INFO",
            label + " is SM" + str(sm) + " and has native Triton FP8 support.",
        )

    if 80 <= sm < 89:
        add(
            "qsa_attn_triton_fallback",
            "WARN",
            label
            + " has major < 9; QSA/attention needs the Triton fallback when FlashAttention-3 or Hopper kernels are absent.",
            "--attention-backend triton",
        )

    if sm >= 90:
        add(
            "hopper_fa3_available",
            "INFO",
            label + " is SM90 and can use Hopper/FlashAttention-3 kernels when installed.",
        )

    lower_kv = (kv_cache_dtype or "").lower()
    if sm < 89 and "e4m3" in lower_kv:
        add(
            "fp8_e4m3_kv_software_shim",
            "WARN",
            label
            + " cannot use native Triton FP8 E4M3 KV; the Tsukinokan-Sglang bitwise E4M3FN shim is required.",
            "Use the SM8x shim for FP8 E4M3 KV, or use --kv-cache-dtype fp8_e5m2 where supported.",
        )
    elif sm < 80 and "fp8" in lower_kv:
        add(
            "fp8_kv_software_decode",
            "WARN",
            label
            + " is below SM80 and requires a software FP8 decode path for FP8 KV cache data.",
            "Prefer a non-FP8 KV cache on this GPU.",
        )

    return checks


def inspect_gpu_architecture(
    torch_module: Any,
    runtime_info: Dict[str, Any],
    simulate_sm: Optional[int],
    kv_cache_dtype: str,
) -> Dict[str, Any]:
    """Inspect real CUDA devices or a deterministic simulated SM value."""
    checks: List[Dict[str, Any]] = []
    devices: List[Dict[str, Any]] = []

    if simulate_sm is not None:
        major = simulate_sm // 10
        minor = simulate_sm % 10
        device = {
            "index": 0,
            "name": "simulated SM" + str(simulate_sm),
            "compute_capability": [major, minor],
            "sm": simulate_sm,
        }
        devices.append(device)
        checks.extend(
            _architecture_checks_for_sm(
                simulate_sm,
                0,
                device["name"],
                kv_cache_dtype,
            )
        )
        return {
            "status": status_for_checks(checks),
            "source": "simulated",
            "devices": devices,
            "checks": checks,
        }

    if torch_module is None:
        checks.append(
            make_check(
                "torch_unavailable",
                "WARN",
                "torch is not available; CUDA architecture checks were skipped.",
                "Install a CUDA-enabled torch build, or use --simulate-sm for offline validation.",
            )
        )
        return {
            "status": status_for_checks(checks),
            "source": "unavailable",
            "devices": devices,
            "checks": checks,
        }

    if not runtime_info.get("cuda_available"):
        checks.append(
            make_check(
                "cuda_unavailable",
                "WARN",
                "CUDA is not available to torch; GPU architecture checks were skipped.",
                "Verify the NVIDIA driver and CUDA-enabled torch installation, or use --simulate-sm.",
            )
        )
        return {
            "status": status_for_checks(checks),
            "source": "unavailable",
            "devices": devices,
            "checks": checks,
        }

    try:
        device_count = int(torch_module.cuda.device_count())
    except Exception as exc:
        checks.append(
            make_check(
                "cuda_device_count_error",
                "WARN",
                "Could not enumerate CUDA devices: " + _format_exception(exc) + ".",
            )
        )
        return {
            "status": status_for_checks(checks),
            "source": "cuda",
            "devices": devices,
            "checks": checks,
        }

    for device_index in range(device_count):
        device_name = None
        try:
            device_name = str(torch_module.cuda.get_device_name(device_index))
        except Exception:
            device_name = None

        capability: Optional[Tuple[int, int]] = None
        try:
            raw_capability = torch_module.cuda.get_device_capability(device_index)
            capability = (int(raw_capability[0]), int(raw_capability[1]))
        except Exception:
            try:
                properties = torch_module.cuda.get_device_properties(device_index)
                capability = (int(properties.major), int(properties.minor))
            except Exception:
                capability = None

        if capability is None:
            checks.append(
                make_check(
                    "compute_capability_unavailable",
                    "WARN",
                    _device_label(device_index, device_name)
                    + ": compute capability could not be read.",
                    details={"device_index": device_index},
                )
            )
            continue

        major, minor = capability
        sm = major * 10 + minor
        devices.append(
            {
                "index": device_index,
                "name": device_name,
                "compute_capability": [major, minor],
                "sm": sm,
            }
        )
        checks.extend(
            _architecture_checks_for_sm(
                sm,
                device_index,
                device_name,
                kv_cache_dtype,
            )
        )

    if not devices and device_count == 0:
        checks.append(
            make_check(
                "cuda_device_not_found",
                "WARN",
                "CUDA reported no visible devices.",
                "Expose the intended GPUs through the runtime configuration.",
            )
        )

    sm_values = sorted({device["sm"] for device in devices})
    if len(sm_values) > 1:
        checks.append(
            make_check(
                "mixed_compute_capabilities",
                "WARN",
                "Multiple compute capabilities are visible in the same process; kernel compatibility must be checked for the lowest SM.",
                details={"sm_values": sm_values},
            )
        )

    return {
        "status": status_for_checks(checks),
        "source": "cuda",
        "devices": devices,
        "checks": checks,
    }
def _probe_p2p(torch_module: Any, device_count: int) -> List[List[Optional[bool]]]:
    """Probe directed peer-access capability for every GPU pair."""
    matrix: List[List[Optional[bool]]] = []
    can_access = getattr(
        getattr(torch_module, "cuda", None),
        "can_device_access_peer",
        None,
    )
    for source in range(device_count):
        row: List[Optional[bool]] = []
        for target in range(device_count):
            if source == target:
                row.append(True)
                continue
            if can_access is None:
                row.append(None)
                continue
            try:
                row.append(bool(can_access(source, target)))
            except Exception:
                row.append(None)
        matrix.append(row)
    return matrix


def _parse_nvidia_smi_topology(output: str) -> Dict[str, Any]:
    """Parse the GPU-to-GPU matrix from nvidia-smi topo -m output."""
    lines = output.splitlines()
    header: Optional[List[str]] = None
    for line in lines:
        tokens = line.split()
        gpu_tokens = [
            token
            for token in tokens
            if token.startswith("GPU") and token[3:].isdigit()
        ]
        if len(gpu_tokens) >= 2:
            header = gpu_tokens
            break

    if not header:
        return {
            "parsed": False,
            "labels": [],
            "matrix": [],
            "mode": "unknown",
            "nvlink_pair_count": 0,
            "nvlink_groups": [],
            "contiguous_device_order": None,
            "island_size": None,
            "crosses_numa": False,
            "nvlink_cross_numa": False,
            "numa_nodes": None,
            "numa_cross_pair_count": 0,
            "numa_cross_pairs": [],
        }

    matrix: List[List[str]] = []
    numa_affinity: List[Optional[str]] = []
    for line in lines:
        tokens = line.split()
        if not tokens or not tokens[0].startswith("GPU"):
            continue
        if not tokens[0][3:].isdigit():
            continue
        if len(tokens) > 1 and tokens[1].startswith("GPU"):
            continue
        row = tokens[1 : 1 + len(header)]
        if len(row) != len(header):
            continue
        matrix.append([cell.upper() for cell in row])
        # Trailing columns after the matrix are CPU Affinity, NUMA Affinity,
        # and GPU NUMA ID; NUMA Affinity is the second-to-last column.
        remainder = tokens[1 + len(header) :]
        numa_affinity.append(remainder[-2] if len(remainder) >= 3 else None)

    gpu_indices = [int(label[3:]) for label in header]
    size = min(len(header), len(matrix))
    nvlink_pairs = set()
    numa_cross_pairs = set()
    for source in range(size):
        for target in range(size):
            if source == target:
                continue
            pair = (min(source, target), max(source, target))
            cell = matrix[source][target]
            if cell.startswith("NV"):
                nvlink_pairs.add(pair)
            if cell == "SYS":
                numa_cross_pairs.add(pair)

    # Connected components over the NVLink graph define the islands.
    parent = list(range(size))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_left] = root_right

    for source, target in nvlink_pairs:
        union(source, target)

    components: Dict[int, List[int]] = {}
    for index in range(size):
        components.setdefault(find(index), []).append(index)
    island_groups = sorted(
        (sorted(members) for members in components.values()),
        key=lambda group: group[0],
    )

    nvlink_neighbors = {index: set() for index in range(size)}
    for source, target in nvlink_pairs:
        nvlink_neighbors[source].add(target)
        nvlink_neighbors[target].add(source)
    pairwise_nvlink = bool(
        size >= 2
        and size % 2 == 0
        and all(len(nvlink_neighbors[index]) == 1 for index in range(size))
    )
    island_sizes = {len(group) for group in island_groups}
    islands_cover_all = (
        bool(island_groups)
        and sum(len(group) for group in island_groups) == size
    )
    island_nvlink = (
        len(island_groups) >= 2
        and len(island_sizes) == 1
        and min(island_sizes) >= 3
        and islands_cover_all
    )

    if size < 2:
        mode = "unknown"
    elif len(nvlink_pairs) == size * (size - 1) // 2:
        mode = "full_nvlink"
    elif pairwise_nvlink:
        mode = "pairwise_nvlink"
    elif island_nvlink:
        mode = "island_nvlink"
    elif nvlink_pairs:
        mode = "partial_nvlink"
    else:
        mode = "pcie_only"

    island_size: Optional[int] = None
    if mode == "pairwise_nvlink":
        island_size = 2
    elif mode == "island_nvlink" and island_groups:
        island_size = len(island_groups[0])

    nvlink_groups_out: List[List[int]] = []
    contiguous_device_order: Optional[str] = None
    if mode in ("pairwise_nvlink", "island_nvlink"):
        nvlink_groups_out = [
            sorted(gpu_indices[index] for index in group)
            for group in island_groups
        ]
        contiguous_device_order = ",".join(
            str(device_id)
            for group in nvlink_groups_out
            for device_id in group
        )

    numa_crossing_pairs = sorted(
        [gpu_indices[source], gpu_indices[target]]
        for source, target in numa_cross_pairs
    )

    # Cross-NUMA detection covers inter-island/inter-pair SYS links and
    # intra-island NUMA mismatches (an NVLink island spanning two sockets).
    parsed_numa_nodes = [
        node
        for node in numa_affinity[:size]
        if node is not None and node != "N/A"
    ]
    numa_nodes: Optional[List[Optional[str]]] = None
    if parsed_numa_nodes:
        numa_nodes = [
            (node if node and node != "N/A" else None)
            for node in numa_affinity[:size]
        ]
    intra_island_cross_numa = False
    if numa_nodes is not None:
        for group in island_groups:
            nodes = {
                numa_nodes[index]
                for index in group
                if numa_nodes[index] is not None
            }
            if len(nodes) > 1:
                intra_island_cross_numa = True
    inter_island_sys = any(
        find(source) != find(target) for source, target in numa_cross_pairs
    )
    nvlink_cross_numa = bool(nvlink_pairs) and (
        intra_island_cross_numa or inter_island_sys
    )

    return {
        "parsed": bool(matrix),
        "labels": header,
        "matrix": matrix,
        "mode": mode,
        "nvlink_pair_count": len(nvlink_pairs),
        "nvlink_groups": nvlink_groups_out,
        "contiguous_device_order": contiguous_device_order,
        "island_size": island_size,
        "crosses_numa": bool(numa_crossing_pairs),
        "nvlink_cross_numa": nvlink_cross_numa,
        "numa_nodes": numa_nodes,
        "numa_cross_pair_count": len(numa_crossing_pairs),
        "numa_cross_pairs": numa_crossing_pairs,
    }


def _cross_numa_launch_tuning(
    cross_numa_pairs: Optional[Sequence[Sequence[int]]],
    nvlink_cross_numa: bool,
    numa_nodes: Optional[Sequence[Optional[str]]],
) -> Dict[str, Any]:
    """Return NCCL tuning for cross-NUMA single-node multi-GPU hosts."""
    if not (cross_numa_pairs or nvlink_cross_numa):
        return {}
    tuning: Dict[str, Any] = {
        "nccl_ib_disable": 1,
        "nccl_min_nchannels": 4,
        "nccl_shm_disable": 0,
    }
    if numa_nodes and any(node is not None for node in numa_nodes):
        tuning["numactl_hint"] = (
            "Bind each NVLink island's ranks to its NUMA node with numactl, "
            "e.g. numactl --cpunodebind=<node-cpus> --membind=<node> per island "
            "(NUMA Affinity: "
            + ", ".join(str(node) for node in numa_nodes if node is not None)
            + ")."
        )
    return tuning


def _build_recommended_launch(
    topology_mode: str,
    total_gpus: int,
    nvlink_groups: Sequence[Sequence[int]],
    contiguous_device_order: Optional[str],
    attn_dp_size: int,
    cross_numa_pairs: Optional[Sequence[Sequence[int]]] = None,
    nvlink_cross_numa: bool = False,
    numa_nodes: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, Any]:
    """Build a launch profile for the detected GPU interconnect topology."""
    groups = [list(group) for group in nvlink_groups]
    tuning = _cross_numa_launch_tuning(
        cross_numa_pairs, nvlink_cross_numa, numa_nodes
    )
    if (
        topology_mode == "pairwise_nvlink"
        and len(groups) >= 2
        and all(len(group) == 2 for group in groups)
    ):
        device_order = contiguous_device_order or ",".join(
            str(device_id) for group in groups for device_id in group
        )
        launch = {
            "tp_size": 2,
            "attn_dp_size": len(groups),
            "ep_size": total_gpus,
            "nccl_p2p_level": "NVL",
            "nccl_p2p_disable": False,
            "nccl_cumem_enable": None,
            "disable_custom_all_reduce": False,
            "cuda_visible_devices": device_order,
            "island_size": 2,
        }
        launch.update(tuning)
        return launch
    if topology_mode in ("island_nvlink", "multi_island_nvlink"):
        if not groups:
            return dict(tuning)
        island_size = len(groups[0])
        num_islands = len(groups)
        device_order = contiguous_device_order or ",".join(
            str(device_id) for group in groups for device_id in group
        )
        launch = {
            "tp_size": island_size,
            "attn_dp_size": num_islands,
            "ep_size": total_gpus,
            "nccl_p2p_level": "NVL",
            "nccl_p2p_disable": False,
            "nccl_cumem_enable": None,
            "disable_custom_all_reduce": False,
            "cuda_visible_devices": device_order,
            "island_size": island_size,
            "pp_size_option": num_islands,
        }
        launch.update(tuning)
        return launch
    if topology_mode == "full_nvlink":
        launch = {
            "tp_size": total_gpus,
            "attn_dp_size": 1,
            "ep_size": total_gpus,
            "nccl_p2p_level": None,
            "nccl_p2p_disable": False,
            "disable_custom_all_reduce": False,
        }
        launch.update(tuning)
        return launch
    if topology_mode == "pcie_only":
        launch = {
            "tp_size": total_gpus,
            "attn_dp_size": 1,
            "ep_size": total_gpus,
            "nccl_p2p_level": None,
            "nccl_p2p_disable": bool(attn_dp_size > 1),
            "disable_custom_all_reduce": bool(total_gpus > 2),
        }
        launch.update(tuning)
        return launch
    return dict(tuning)


def _query_nvidia_smi_topology() -> Dict[str, Any]:
    """Run local nvidia-smi topology discovery when it is installed."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {
            "available": False,
            "error": "nvidia-smi was not found",
            "parsed": False,
            "mode": "unknown",
            "nvlink_pair_count": 0,
            "matrix": [],
        }
    try:
        completed = subprocess.run(
            [executable, "topo", "-m"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "error": _format_exception(exc),
            "parsed": False,
            "mode": "unknown",
            "nvlink_pair_count": 0,
            "matrix": [],
        }

    if completed.returncode != 0:
        return {
            "available": True,
            "error": "nvidia-smi topo -m returned " + str(completed.returncode),
            "parsed": False,
            "mode": "unknown",
            "nvlink_pair_count": 0,
            "matrix": [],
        }

    parsed = _parse_nvidia_smi_topology(completed.stdout)
    parsed["available"] = True
    parsed["error"] = None
    return parsed


def inspect_topology(
    torch_module: Any,
    runtime_info: Dict[str, Any],
    simulate_sm: Optional[int],
    tp: int,
    gpu_report: Dict[str, Any],
    attn_dp_size: int = 1,
) -> Dict[str, Any]:
    """Inspect NVLink and P2P topology, with a launch recommendation."""
    checks: List[Dict[str, Any]] = []

    if simulate_sm is not None:
        message = (
            "SM simulation does not inspect NVLink/P2P topology. "
            "If the target has more than two PCIe-only GPUs, use --disable-custom-all-reduce; "
            "for asymmetric 2-GPU DP Attention (--attn-dp-size 2) subgroups on consumer PCIe cards, "
            "set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0."
        )
        checks.append(
            make_check(
                "topology_not_inspected_in_simulation",
                "INFO",
                message,
                "Run without --simulate-sm on the target host to inspect the real topology.",
            )
        )
        return {
            "status": "SKIP",
            "source": "simulated",
            "gpu_count": None,
            "limited": None,
            "limited_reasons": [],
            "p2p_matrix": [],
            "nvlink_groups": [],
            "contiguous_device_order": None,
            "island_size": None,
            "crosses_numa": False,
            "nvlink_cross_numa": False,
            "numa_nodes": None,
            "numa_cross_pairs": [],
            "nvidia_smi": {
                "available": False,
                "mode": "unknown",
                "nvlink_pair_count": 0,
                "nvlink_groups": [],
                "contiguous_device_order": None,
                "island_size": None,
                "crosses_numa": False,
                "nvlink_cross_numa": False,
                "numa_nodes": None,
                "numa_cross_pairs": [],
            },
            "recommended_launch": {},
            "checks": checks,
        }

    if torch_module is None or not runtime_info.get("cuda_available"):
        nvidia_smi_info = _query_nvidia_smi_topology()
        gpu_count_from_smi = (
            len(nvidia_smi_info.get("matrix", []))
            if nvidia_smi_info.get("parsed")
            else None
        )
        recommended_launch = (
            _build_recommended_launch(
                nvidia_smi_info.get("mode", "unknown"),
                gpu_count_from_smi or tp,
                nvidia_smi_info.get("nvlink_groups", []),
                nvidia_smi_info.get("contiguous_device_order"),
                1,
                nvidia_smi_info.get("numa_cross_pairs"),
                bool(nvidia_smi_info.get("nvlink_cross_numa")),
                nvidia_smi_info.get("numa_nodes"),
            )
            if nvidia_smi_info.get("parsed")
            else {}
        )
        checks.append(
            make_check(
                "topology_probe_skipped",
                "INFO",
                "CUDA P2P matrix checks were skipped because PyTorch CUDA is not available; "
                "using nvidia-smi topo -m when present.",
            )
        )
        return {
            "status": "SKIP" if not nvidia_smi_info.get("parsed") else "OK",
            "source": "nvidia-smi" if nvidia_smi_info.get("parsed") else "unavailable",
            "gpu_count": gpu_count_from_smi,
            "limited": (
                nvidia_smi_info.get("mode")
                in ("pcie_only", "pairwise_nvlink", "island_nvlink")
                if nvidia_smi_info.get("parsed")
                else None
            ),
            "limited_reasons": [],
            "p2p_matrix": [],
            "nvlink_groups": nvidia_smi_info.get("nvlink_groups", []),
            "contiguous_device_order": nvidia_smi_info.get("contiguous_device_order"),
            "crosses_numa": bool(nvidia_smi_info.get("crosses_numa")),
            "numa_cross_pairs": nvidia_smi_info.get("numa_cross_pairs", []),
            "nvidia_smi": nvidia_smi_info,
            "recommended_launch": recommended_launch,
            "checks": checks,
        }

    try:
        device_count = int(torch_module.cuda.device_count())
    except Exception as exc:
        checks.append(
            make_check(
                "topology_device_count_error",
                "WARN",
                "Could not enumerate GPUs for topology checks: "
                + _format_exception(exc)
                + ".",
            )
        )
        return {
            "status": status_for_checks(checks),
            "source": "cuda",
            "gpu_count": None,
            "limited": None,
            "limited_reasons": [],
            "p2p_matrix": [],
            "nvlink_groups": [],
            "contiguous_device_order": None,
            "island_size": None,
            "crosses_numa": False,
            "nvlink_cross_numa": False,
            "numa_nodes": None,
            "numa_cross_pairs": [],
            "nvidia_smi": {
                "available": False,
                "mode": "unknown",
                "nvlink_pair_count": 0,
                "nvlink_groups": [],
                "contiguous_device_order": None,
                "island_size": None,
                "crosses_numa": False,
                "nvlink_cross_numa": False,
                "numa_nodes": None,
                "numa_cross_pairs": [],
            },
            "recommended_launch": {},
            "checks": checks,
        }

    if device_count < 1:
        checks.append(
            make_check(
                "topology_no_devices",
                "INFO",
                "No CUDA devices are visible for topology checks.",
            )
        )
        return {
            "status": "SKIP",
            "source": "cuda",
            "gpu_count": device_count,
            "limited": None,
            "limited_reasons": [],
            "p2p_matrix": [],
            "nvlink_groups": [],
            "contiguous_device_order": None,
            "island_size": None,
            "crosses_numa": False,
            "nvlink_cross_numa": False,
            "numa_nodes": None,
            "numa_cross_pairs": [],
            "nvidia_smi": {
                "available": False,
                "mode": "unknown",
                "nvlink_pair_count": 0,
                "nvlink_groups": [],
                "contiguous_device_order": None,
                "island_size": None,
                "crosses_numa": False,
                "nvlink_cross_numa": False,
                "numa_nodes": None,
                "numa_cross_pairs": [],
            },
            "recommended_launch": {},
            "checks": checks,
        }
    device_names: List[str] = []
    for device in gpu_report.get("devices", []):
        if device.get("name"):
            device_names.append(str(device["name"]))
    if not device_names:
        for device_index in range(device_count):
            try:
                device_names.append(
                    str(torch_module.cuda.get_device_name(device_index))
                )
            except Exception:
                device_names.append("GPU " + str(device_index))

    p2p_matrix = _probe_p2p(torch_module, device_count)
    p2p_values = [
        value
        for source, row in enumerate(p2p_matrix)
        for target, value in enumerate(row)
        if source != target
    ]
    p2p_probe_available = any(value is not None for value in p2p_values)
    all_p2p = (
        all(value is True for value in p2p_values)
        if p2p_probe_available
        else None
    )
    missing_p2p_pairs = sum(1 for value in p2p_values if value is False)
    asymmetric_p2p = False
    for source in range(device_count):
        for target in range(device_count):
            if source >= target:
                continue
            forward = p2p_matrix[source][target]
            reverse = p2p_matrix[target][source]
            if forward is not None and reverse is not None and forward != reverse:
                asymmetric_p2p = True

    nvidia_smi = _query_nvidia_smi_topology()
    topology_mode = str(nvidia_smi.get("mode", "unknown"))
    nvlink_pair_count = int(nvidia_smi.get("nvlink_pair_count", 0) or 0)
    nvlink_groups = [
        [int(device_id) for device_id in group]
        for group in nvidia_smi.get("nvlink_groups", [])
    ]
    contiguous_device_order = nvidia_smi.get("contiguous_device_order")
    crosses_numa = bool(nvidia_smi.get("crosses_numa"))
    numa_cross_pairs = nvidia_smi.get("numa_cross_pairs", [])
    nvlink_cross_numa = bool(nvidia_smi.get("nvlink_cross_numa"))
    numa_nodes = nvidia_smi.get("numa_nodes")
    island_size = nvidia_smi.get("island_size")
    recommended_launch = _build_recommended_launch(
        topology_mode,
        device_count,
        nvlink_groups,
        contiguous_device_order,
        attn_dp_size,
        numa_cross_pairs,
        nvlink_cross_numa,
        numa_nodes,
    )
    limited_reasons: List[str] = []

    if device_count > 2:
        if (
            p2p_probe_available
            and not all_p2p
            and topology_mode
            not in ("pairwise_nvlink", "full_nvlink", "island_nvlink")
        ):
            limited_reasons.append(
                "direct peer access is missing for at least one GPU pair"
            )
        if topology_mode == "pcie_only":
            limited_reasons.append("nvidia-smi reports no NVLink pairs")
        elif topology_mode == "pairwise_nvlink":
            limited_reasons.append(
                "NVLink is limited to disjoint GPU pairs; cross-pair traffic uses PCIe"
            )
        elif topology_mode == "island_nvlink":
            limited_reasons.append(
                "NVLink is limited to disjoint islands; cross-island traffic uses PCIe"
            )
        elif topology_mode == "partial_nvlink":
            limited_reasons.append("only a subset of GPU pairs has NVLink")

    limited = bool(device_count > 2 and limited_reasons)
    consumer_like = any(
        term in name.upper()
        for name in device_names
        for term in ("RTX", "GEFORCE", "TITAN")
    )

    if (
        device_count > 2
        and limited
        and topology_mode in ("pcie_only", "partial_nvlink")
    ):
        checks.append(
            make_check(
                "pcie_limited_custom_all_reduce",
                "WARN",
                "More than two GPUs have limited NVLink/P2P topology ("
                + "; ".join(limited_reasons)
                + "). CustomAllReduce can fail or fall back on PCIe-only GPU sets.",
                "--disable-custom-all-reduce",
                {
                    "gpu_count": device_count,
                    "topology_mode": topology_mode,
                    "missing_p2p_pairs": missing_p2p_pairs,
                    "recommended_launch": recommended_launch,
                },
            )
        )
    elif device_count > 2 and topology_mode == "pairwise_nvlink":
        checks.append(
            make_check(
                "pairwise_nvlink_topology",
                "INFO",
                "NVLink is available within disjoint GPU pairs; keep each TP subgroup "
                "inside one NVLink island and leave cross-pair communication on PCIe.",
                "export NCCL_P2P_LEVEL=NVL; do not set NCCL_P2P_DISABLE=1 for intra-pair P2P",
                {
                    "gpu_count": device_count,
                    "nvlink_groups": nvlink_groups,
                    "contiguous_device_order": contiguous_device_order,
                    "recommended_launch": recommended_launch,
                },
            )
        )
    elif device_count > 2 and topology_mode == "island_nvlink":
        checks.append(
            make_check(
                "island_nvlink_topology",
                "INFO",
                "NVLink is available within disjoint islands of uniform size; keep each "
                "TP subgroup inside one island and use attention DP or PP across islands.",
                "export NCCL_P2P_LEVEL=NVL; keep TP <= island size; consider "
                "--pp-size <island-count> when one island cannot hold the model",
                {
                    "gpu_count": device_count,
                    "nvlink_groups": nvlink_groups,
                    "contiguous_device_order": contiguous_device_order,
                    "island_size": island_size,
                    "recommended_launch": recommended_launch,
                },
            )
        )
    elif device_count > 2:
        checks.append(
            make_check(
                "multi_gpu_topology_checked",
                "INFO",
                "More than two GPUs were found without a detected full-link limitation.",
                details={
                    "gpu_count": device_count,
                    "topology_mode": topology_mode,
                    "all_p2p": all_p2p,
                    "recommended_launch": recommended_launch,
                },
            )
        )

    if topology_mode == "pcie_only" and crosses_numa:
        checks.append(
            make_check(
                "pcie_cross_numa_pairs",
                "INFO",
                "At least one PCIe-only GPU pair crosses NUMA nodes (SYS); "
                "cross-socket traffic can reduce collective bandwidth.",
                "Prefer NUMA-local GPU placement and keep TP/DP subgroups within one node when possible.",
                {
                    "numa_cross_pairs": numa_cross_pairs,
                    "numa_cross_pair_count": len(numa_cross_pairs),
                },
            )
        )

    if asymmetric_p2p:
        checks.append(
            make_check(
                "asymmetric_peer_access",
                "WARN",
                "Directed GPU peer access is asymmetric; collective or DP Attention paths may hang or fall back.",
                "Inspect the P2P matrix before enabling cross-pair P2P or DP Attention.",
                {"p2p_matrix": p2p_matrix},
            )
        )

    if (
        device_count >= 2
        and topology_mode
        not in ("pairwise_nvlink", "full_nvlink", "island_nvlink")
        and (consumer_like or asymmetric_p2p or limited)
    ):
        checks.append(
            make_check(
                "nccl_asymmetric_dp_attention_env",
                "WARN" if asymmetric_p2p else "INFO",
                "For asymmetric 2-GPU DP Attention (--attn-dp-size 2) subgroups on consumer PCIe cards, set NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0.",
                "export NCCL_P2P_DISABLE=1; export NCCL_CUMEM_ENABLE=0",
                {"consumer_like": consumer_like, "asymmetric_p2p": asymmetric_p2p},
            )
        )

    if not p2p_probe_available:
        checks.append(
            make_check(
                "p2p_probe_unavailable",
                "INFO",
                "Direct peer-access probing did not return usable results; topology is inferred from nvidia-smi only.",
            )
        )
    if not nvidia_smi.get("available"):
        checks.append(
            make_check(
                "nvidia_smi_topology_unavailable",
                "INFO",
                "nvidia-smi topology discovery is unavailable; NVLink status is unknown.",
            )
        )

    return {
        "status": status_for_checks(checks),
        "source": "cuda",
        "gpu_count": device_count,
        "device_names": device_names,
        "consumer_like": consumer_like,
        "limited": limited,
        "limited_reasons": limited_reasons,
        "p2p_matrix": p2p_matrix,
        "all_p2p": all_p2p,
        "asymmetric_p2p": asymmetric_p2p,
        "nvlink_groups": nvlink_groups,
        "contiguous_device_order": contiguous_device_order,
        "crosses_numa": crosses_numa,
        "nvlink_cross_numa": nvlink_cross_numa,
        "numa_nodes": numa_nodes,
        "island_size": island_size,
        "numa_cross_pairs": numa_cross_pairs,
        "nvidia_smi": {
            "available": bool(nvidia_smi.get("available")),
            "parsed": bool(nvidia_smi.get("parsed")),
            "mode": topology_mode,
            "nvlink_pair_count": nvlink_pair_count,
            "nvlink_groups": nvlink_groups,
            "contiguous_device_order": contiguous_device_order,
            "island_size": island_size,
            "crosses_numa": crosses_numa,
            "nvlink_cross_numa": nvlink_cross_numa,
            "numa_nodes": numa_nodes,
            "numa_cross_pairs": numa_cross_pairs,
            "error": nvidia_smi.get("error"),
        },
        "recommended_launch": recommended_launch,
        "checks": checks,
    }

def build_report(
    args: argparse.Namespace,
    runtime: Dict[str, Any],
    gpu_report: Dict[str, Any],
    topology: Dict[str, Any],
    model_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the complete serializable preflight report."""
    checks: List[Dict[str, Any]] = []
    for section_name, section in (
        ("gpu_architecture", gpu_report),
        ("topology", topology),
        ("model_compatibility", model_report),
    ):
        for check in section.get("checks", []):
            check_with_section = dict(check)
            check_with_section["section"] = section_name
            checks.append(check_with_section)

    counts = {"CRITICAL": 0, "WARN": 0, "INFO": 0}
    for check in checks:
        severity = check.get("severity", "INFO")
        counts[severity] = counts.get(severity, 0) + 1

    if counts["CRITICAL"]:
        overall = "CRITICAL"
    elif counts["WARN"]:
        overall = "WARN"
    else:
        overall = "OK"

    return {
        "schema_version": 1,
        "tool": "Tsukinokan-Sglang Day-3 preflight",
        "generated_at_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "arguments": {
            "model_dir": args.model_dir,
            "tp": args.tp,
            "attn_dp_size": args.attn_dp_size,
            "kv_cache_dtype": args.kv_cache_dtype,
            "simulate_sm": args.simulate_sm,
            "strict": bool(args.strict),
        },
        "summary": {
            "status": overall,
            "critical": counts["CRITICAL"],
            "warnings": counts["WARN"],
            "info": counts["INFO"],
            "checks": len(checks),
            "gpu_count": (
                len(gpu_report["devices"])
                if gpu_report.get("devices")
                else 0
            ),
        },
        "runtime": runtime,
        "gpu_architecture": gpu_report,
        "topology": topology,
        "model_compatibility": model_report,
        "checks": checks,
    }


def determine_exit_code(report: Dict[str, Any], strict: bool) -> int:
    """Return 2 only for critical sharding hazards or strict-mode failures."""
    summary = report.get("summary", {})
    if int(summary.get("critical", 0)) > 0:
        return 2
    if strict and summary.get("status") != "OK":
        return 2
    return 0


def print_human_report(report: Dict[str, Any]) -> None:
    """Print a concise human-readable report."""
    summary = report["summary"]
    arguments = report["arguments"]
    print("Tsukinokan-Sglang Day-3 preflight")
    print("Status: " + str(summary["status"]))
    print(
        "TP: "
        + str(arguments["tp"])
        + " | KV cache dtype: "
        + str(arguments["kv_cache_dtype"])
        + " | SM simulation: "
        + str(arguments["simulate_sm"] or "off")
    )
    model_dir = arguments.get("model_dir")
    if model_dir:
        print("Model dir: " + str(model_dir))
    print(
        "Checks: "
        + str(summary["checks"])
        + " total, "
        + str(summary["critical"])
        + " critical, "
        + str(summary["warnings"])
        + " warnings"
    )
    print("")
    for check in report.get("checks", []):
        print(
            "["
            + check.get("severity", "INFO")
            + "] "
            + check.get("id", "unknown")
            + ": "
            + check.get("message", "")
        )
        recommendation = check.get("recommendation")
        if recommendation:
            print("  recommendation: " + str(recommendation))
    if not report.get("checks"):
        print("No checks were emitted.")


def run_self_tests(emit_json: bool) -> int:
    """Run deterministic unit-style checks without touching the filesystem."""
    tests: List[Dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        tests.append({"name": name, "passed": bool(passed), "detail": detail})

    sm70_checks = _architecture_checks_for_sm(70, 0, "simulated SM70", "auto")
    sm70_ids = {check["id"] for check in sm70_checks}
    record(
        "sm70_flags",
        {"no_bfloat16_hw", "no_gptq_marlin", "no_native_triton_fp8"}.issubset(
            sm70_ids
        ),
        "SM70 must report bfloat16, Marlin, and native-FP8 limitations.",
    )

    sm86_checks = _architecture_checks_for_sm(86, 0, "simulated SM86", "auto")
    sm86_ids = {check["id"] for check in sm86_checks}
    record(
        "sm86_flags",
        "no_native_triton_fp8" in sm86_ids
        and "qsa_attn_triton_fallback" in sm86_ids
        and "no_bfloat16_hw" not in sm86_ids,
        "SM86 must report the FP8 shim and QSA fallback while allowing bfloat16.",
    )

    hazard_config = {
        "moe_intermediate_size": 512,
        "quantization_config": {"group_size": 128},
        "text_config": {
            "ngram_vocab_size_base": 151936,
            "mtp_num_layers": 1,
        },
    }
    hazard = analyze_model_config(hazard_config, "<self-test>", 4)
    record(
        "moe_group_hazard",
        hazard["status"] == "CRITICAL"
        and hazard["local_moe_dim"] == 128
        and "moe_down_proj_group_misalignment"
        in {check["id"] for check in hazard["checks"]},
        "512 / 4 == 128 must trigger the group-size sharding hazard.",
    )
    record(
        "ple_mtp_detection",
        hazard["ple"]["present"] and hazard["mtp"]["present"],
        "PLE and MTP metadata must be detected in text_config.",
    )

    aligned_config = {
        "moe_intermediate_size": 1024,
        "quantization_config": {"group_size": 128},
        "text_config": {},
    }
    aligned = analyze_model_config(aligned_config, "<self-test>", 4)
    record(
        "aligned_group",
        aligned["status"] != "CRITICAL" and aligned["local_moe_dim"] == 256,
        "1024 / 4 == 256 must pass the group-size alignment check.",
    )

    pairwise_topology_output = """\
        GPU0 GPU1 GPU2 GPU3 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0     X  SYS NV12  SYS 0-15 0 N/A
GPU1   SYS    X  SYS NV12 0-15 0 N/A
GPU2  NV12  SYS    X  SYS 16-31 1 N/A
GPU3   SYS NV12  SYS    X 16-31 1 N/A
"""
    pairwise_topology = _parse_nvidia_smi_topology(pairwise_topology_output)
    pairwise_launch = _build_recommended_launch(
        pairwise_topology["mode"],
        4,
        pairwise_topology["nvlink_groups"],
        pairwise_topology["contiguous_device_order"],
        1,
    )
    record(
        "pairwise_nvlink_topology",
        pairwise_topology["mode"] == "pairwise_nvlink"
        and pairwise_topology["nvlink_groups"] == [[0, 2], [1, 3]]
        and pairwise_topology["contiguous_device_order"] == "0,2,1,3"
        and pairwise_launch.get("nccl_p2p_level") == "NVL"
        and pairwise_launch.get("disable_custom_all_reduce") is False,
        "Non-adjacent NVLink pairs must reorder as 0,2,1,3 and keep P2P/custom all-reduce enabled.",
    )

    island_2x4_output = """\
GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0     X   NV4   NV4   NV4   SYS   SYS   SYS   SYS   0-31  0  N/A
GPU1    NV4    X    NV4   NV4   SYS   SYS   SYS   SYS   0-31  0  N/A
GPU2    NV4   NV4    X     NV4  SYS   SYS   SYS   SYS   0-31  0  N/A
GPU3    NV4   NV4   NV4     X    SYS   SYS   SYS   SYS   0-31  0  N/A
GPU4    SYS   SYS   SYS   SYS     X    NV4   NV4   NV4  0-31  1  N/A
GPU5    SYS   SYS   SYS   SYS   NV4     X    NV4   NV4  0-31  1  N/A
GPU6    SYS   SYS   SYS   SYS   NV4   NV4     X    NV4  0-31  1  N/A
GPU7    SYS   SYS   SYS   SYS   NV4   NV4   NV4     X   0-31  1  N/A
"""
    island_2x4 = _parse_nvidia_smi_topology(island_2x4_output)
    island_2x4_launch = _build_recommended_launch(
        island_2x4["mode"],
        8,
        island_2x4["nvlink_groups"],
        island_2x4["contiguous_device_order"],
        1,
        island_2x4["numa_cross_pairs"],
        island_2x4["nvlink_cross_numa"],
        island_2x4["numa_nodes"],
    )
    record(
        "island_nvlink_2x4",
        island_2x4["mode"] == "island_nvlink"
        and island_2x4["nvlink_groups"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
        and island_2x4["contiguous_device_order"] == "0,1,2,3,4,5,6,7"
        and island_2x4["island_size"] == 4
        and island_2x4_launch.get("tp_size") == 4
        and island_2x4_launch.get("attn_dp_size") == 2
        and island_2x4_launch.get("ep_size") == 8
        and island_2x4_launch.get("nccl_p2p_level") == "NVL"
        and island_2x4_launch.get("disable_custom_all_reduce") is False,
        "8-GPU 2x4 NVLink islands must map to TP=4, ATTN_DP=2, EP=8 with NVLink P2P.",
    )

    island_interleaved_output = """\
GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0     X    SYS   NV4   SYS   NV4   SYS   NV4   SYS   0-31  0  N/A
GPU1    SYS      X   SYS   NV4   SYS   NV4   SYS   NV4   0-31  0  N/A
GPU2    NV4   SYS      X   SYS   NV4   SYS   NV4   SYS   0-31  0  N/A
GPU3    SYS   NV4   SYS      X   SYS   NV4   SYS   SYS   0-31  0  N/A
GPU4    NV4   SYS   NV4   SYS      X   SYS   NV4   SYS   0-31  1  N/A
GPU5    SYS   NV4   SYS   NV4   SYS      X   SYS   NV4  0-31  1  N/A
GPU6    NV4   SYS   NV4   SYS   NV4   SYS      X   SYS   0-31  1  N/A
GPU7    SYS   NV4   SYS   SYS   SYS   NV4   SYS      X   0-31  1  N/A
"""
    island_interleaved = _parse_nvidia_smi_topology(island_interleaved_output)
    record(
        "island_nvlink_interleaved",
        island_interleaved["mode"] == "island_nvlink"
        and island_interleaved["nvlink_groups"] == [[0, 2, 4, 6], [1, 3, 5, 7]]
        and island_interleaved["contiguous_device_order"] == "0,2,4,6,1,3,5,7"
        and island_interleaved["island_size"] == 4,
        "Interleaved 4-card NVLink islands must reorder contiguously per island.",
    )

    pairwise_4x2_output = """\
GPU0 GPU1 GPU2 GPU3 GPU4 GPU5 GPU6 GPU7 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0     X   SYS   NV12  SYS   SYS   SYS   SYS   SYS   0-31  0  N/A
GPU1    SYS     X    SYS   NV12  SYS   SYS   SYS   SYS   0-31  0  N/A
GPU2    NV12  SYS      X    SYS   SYS   SYS   SYS   SYS   0-31  0  N/A
GPU3    SYS   NV12  SYS      X   SYS   SYS   SYS   SYS   0-31  0  N/A
GPU4    SYS    SYS   SYS    SYS      X   SYS   NV12  SYS  0-31  1  N/A
GPU5    SYS    SYS   SYS    SYS   SYS      X   SYS   NV12 0-31  1  N/A
GPU6    SYS    SYS   SYS    SYS   NV12   SYS     X    SYS  0-31  1  N/A
GPU7    SYS    SYS   SYS    SYS   SYS   NV12   SYS      X   0-31  1  N/A
"""
    pairwise_4x2 = _parse_nvidia_smi_topology(pairwise_4x2_output)
    pairwise_4x2_launch = _build_recommended_launch(
        pairwise_4x2["mode"],
        8,
        pairwise_4x2["nvlink_groups"],
        pairwise_4x2["contiguous_device_order"],
        1,
        pairwise_4x2["numa_cross_pairs"],
        pairwise_4x2["nvlink_cross_numa"],
        pairwise_4x2["numa_nodes"],
    )
    record(
        "pairwise_nvlink_4x2",
        pairwise_4x2["mode"] == "pairwise_nvlink"
        and pairwise_4x2["nvlink_groups"] == [[0, 2], [1, 3], [4, 6], [5, 7]]
        and pairwise_4x2["contiguous_device_order"] == "0,2,1,3,4,6,5,7"
        and pairwise_4x2["island_size"] == 2
        and pairwise_4x2_launch.get("tp_size") == 2
        and pairwise_4x2_launch.get("attn_dp_size") == 4
        and pairwise_4x2_launch.get("ep_size") == 8
        and pairwise_4x2_launch.get("nccl_p2p_level") == "NVL",
        "8-GPU 4x2 NVLink pairs must map to TP=2, ATTN_DP=4, EP=8.",
    )

    cross_numa_launch = pairwise_4x2_launch
    record(
        "cross_numa_nvlink_tuning",
        pairwise_4x2["nvlink_cross_numa"] is True
        and pairwise_4x2["numa_nodes"]
        == ["0", "0", "0", "0", "1", "1", "1", "1"]
        and pairwise_4x2["numa_cross_pair_count"] > 0
        and cross_numa_launch.get("nccl_ib_disable") == 1
        and cross_numa_launch.get("nccl_min_nchannels") == 4
        and cross_numa_launch.get("nccl_shm_disable") == 0
        and "numactl_hint" in cross_numa_launch,
        "SYS between NVLink islands must enable cross-NUMA NCCL tuning and a numactl hint.",
    )

    pcie_topology_output = """\
        GPU0 GPU1 GPU2 GPU3 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0     X  PIX  SYS  PHB 0-15 0 N/A
GPU1   PIX    X  PHB  SYS 0-15 0 N/A
GPU2   SYS  PHB    X  PIX 16-31 1 N/A
GPU3   PHB  SYS  PIX    X 16-31 1 N/A
"""
    pcie_topology = _parse_nvidia_smi_topology(pcie_topology_output)
    pcie_launch = _build_recommended_launch(
        pcie_topology["mode"],
        4,
        pcie_topology["nvlink_groups"],
        pcie_topology["contiguous_device_order"],
        1,
    )
    record(
        "pcie_only_topology",
        pcie_topology["mode"] == "pcie_only"
        and pcie_topology["crosses_numa"] is True
        and pcie_launch.get("disable_custom_all_reduce") is True,
        "PCIe-only PIX/PHB/SYS matrices must disable custom all-reduce and report cross-NUMA pairs.",
    )
    payload = {
        "mode": "self-test",
        "passed": all(test["passed"] for test in tests),
        "tests": tests,
    }
    try:
        json.dumps(payload, sort_keys=True)
        serializable = True
    except (TypeError, ValueError):
        serializable = False
    record(
        "json_serialization",
        serializable,
        "Self-test payload must be JSON serializable.",
    )
    payload["passed"] = all(test["passed"] for test in tests)

    if emit_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for test in tests:
            print(
                ("[PASS] " if test["passed"] else "[FAIL] ")
                + test["name"]
                + ": "
                + test["detail"]
            )
        print("Self-test: " + ("PASS" if payload["passed"] else "FAIL"))
    return 0 if payload["passed"] else 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the preflight checker."""
    parser = argparse.ArgumentParser(
        description="Day-3 old-architecture GPU and model compatibility preflight checker."
    )
    parser.add_argument(
        "--model-dir",
        help="Optional HuggingFace model directory containing config.json.",
    )
    parser.add_argument(
        "--tp",
        type=positive_int,
        default=4,
        help="Tensor-parallel size used for sharding calculations (default: 4).",
    )
    parser.add_argument(
        "--attn-dp-size",
        type=positive_int,
        default=1,
        help="Attention data-parallel size used for topology recommendations (default: 1).",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help="Requested KV cache dtype (default: auto).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a structured JSON report.",
    )
    parser.add_argument(
        "--simulate-sm",
        type=int,
        choices=SM_CHOICES,
        help="Simulate a GPU SM value for offline architecture checks.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 for warnings as well as critical hazards.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic unit-style checks without probing the host.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the preflight checker and return a process exit code."""
    args = parse_args(argv)
    if args.self_test:
        return run_self_tests(args.json)

    torch_module, runtime = collect_runtime_info(
        check_cuda=args.simulate_sm is None
    )
    gpu_report = inspect_gpu_architecture(
        torch_module,
        runtime,
        args.simulate_sm,
        args.kv_cache_dtype,
    )
    topology = inspect_topology(
        torch_module,
        runtime,
        args.simulate_sm,
        args.tp,
        gpu_report,
        attn_dp_size=args.attn_dp_size,
    )
    model_report = inspect_model_compatibility(args.model_dir, args.tp)
    report = build_report(args, runtime, gpu_report, topology, model_report)
    report["exit_code"] = determine_exit_code(report, args.strict)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human_report(report)
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())