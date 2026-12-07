# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Tsukinokan Studio
"""Tsukinokan GPU topology detection and NCCL auto-tuning.

Parses ``nvidia-smi topo -m`` and applies a conservative, best-effort
tuning profile before the server starts:

* reorder ``CUDA_VISIBLE_DEVICES`` so every NVLink island forms a
  contiguous block (e.g. ``0,2,1,3`` for two cross-linked pairs),
* ``setdefault`` a set of NCCL environment knobs suited to multi-GPU
  NVLink machines, so explicit user env vars always win,
* disable the custom all-reduce when the tensor-parallel group is larger
  than the largest NVLink island, or on PCIe-only machines with
  ``tp_size > 2``.

Everything here is best-effort: :func:`apply_tsukinokan_topology_tuning`
never raises, and it is a no-op when ``nvidia-smi`` is unavailable or
when ``TSUKINOKAN_AUTO_TOPOLOGY=0``.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

#: Set to ``0`` to disable auto-topology tuning entirely.
TOPOLOGY_ENV_FLAG = "TSUKINOKAN_AUTO_TOPOLOGY"

#: Timeout (seconds) for the ``nvidia-smi topo -m`` probe.
TOPOLOGY_PROBE_TIMEOUT = 3.0

_GPU_ROW_RE = re.compile(r"^GPU(\d+)$")

# NCCL knobs applied via ``os.environ.setdefault`` when NVLink is detected.
_NCCL_DEFAULTS = (
    ("NCCL_P2P_LEVEL", "NVL"),
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_MIN_NCHANNELS", "4"),
    ("NCCL_SHM_DISABLE", "0"),
    ("NCCL_P2P_DISABLE", "1"),
    ("NCCL_CUMEM_ENABLE", "0"),
)


def _run_nvidia_smi_topo(timeout: float = TOPOLOGY_PROBE_TIMEOUT) -> Optional[str]:
    """Return stdout of ``nvidia-smi topo -m`` or ``None`` when unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return proc.stdout


def _connected_components(n: int, nv_pairs: List) -> List[List[int]]:
    """Union-find components over NVLink edges, sorted by lowest GPU index."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in nv_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    groups: Dict[int, List[int]] = {}
    for gpu in range(n):
        groups.setdefault(find(gpu), []).append(gpu)
    return [
        sorted(members)
        for _, members in sorted(groups.items(), key=lambda kv: min(kv[1]))
    ]


def parse_topology_matrix(output: str) -> Dict[str, object]:
    """Parse ``nvidia-smi topo -m`` output into a topology summary.

    Returns a dict with the keys: ``gpu_count``, ``matrix``,
    ``nvlink_pairs``, ``sys_pairs``, ``components``, ``islands``,
    ``pairs``, ``classification``, ``cross_numa_pairs`` and
    ``nvlink_cross_numa``.  ``classification`` is one of
    ``full_nvlink``, ``island_nvlink``, ``pairwise_nvlink``,
    ``partial_nvlink``, ``pcie_only``, ``single_gpu`` or ``unknown``.
    """
    rows: Dict[int, List[str]] = {}
    for line in output.splitlines():
        parts = line.split()
        if not parts:
            continue
        match = _GPU_ROW_RE.match(parts[0])
        if not match:
            continue
        idx = int(match.group(1))
        # A real data row has its own label (or "X") on the diagonal; this
        # also rejects a "GPU0 GPU1 ..." style header line.
        if idx + 1 < len(parts) and (
            parts[idx + 1] == "X" or parts[idx + 1] == parts[0]
        ):
            rows[idx] = parts

    n = len(rows)
    if n == 0 or sorted(rows.keys()) != list(range(n)):
        return {
            "gpu_count": 0,
            "matrix": [],
            "nvlink_pairs": [],
            "sys_pairs": [],
            "components": [],
            "islands": [],
            "pairs": [],
            "classification": "unknown",
            "cross_numa_pairs": [],
            "nvlink_cross_numa": False,
        }

    matrix: List[List[str]] = []
    for idx in range(n):
        parts = rows[idx]
        link_row: List[str] = []
        for j in range(n):
            token = parts[j + 1] if j + 1 < len(parts) else "X"
            if j == idx or token == "X":
                token = "X"
            link_row.append(token)
        matrix.append(link_row)

    nvlink_pairs: List = []
    sys_pairs: List = []
    for i in range(n):
        for j in range(i + 1, n):
            link = matrix[i][j]
            if link.upper().startswith("NV"):
                nvlink_pairs.append((i, j))
            elif link == "SYS":
                sys_pairs.append((i, j))

    components = _connected_components(n, nvlink_pairs)
    islands = [comp for comp in components if len(comp) >= 3]
    pairs = [comp for comp in components if len(comp) == 2]

    if n <= 1:
        classification = "single_gpu"
    elif not nvlink_pairs:
        classification = "pcie_only"
    elif len(components) == 1 and len(components[0]) == n:
        classification = "full_nvlink"
    elif islands:
        classification = "island_nvlink"
    elif pairs and sum(len(comp) for comp in pairs) == n:
        classification = "pairwise_nvlink"
    else:
        classification = "partial_nvlink"

    return {
        "gpu_count": n,
        "matrix": matrix,
        "nvlink_pairs": nvlink_pairs,
        "sys_pairs": sys_pairs,
        "components": components,
        "islands": islands,
        "pairs": pairs,
        "classification": classification,
        "cross_numa_pairs": sys_pairs,
        "nvlink_cross_numa": bool(nvlink_pairs) and bool(sys_pairs),
    }


def order_by_islands(topology: Dict[str, object]) -> List[int]:
    """GPU indices ordered so each NVLink island/pair is contiguous.

    Islands are emitted in order of their lowest GPU index, members in
    ascending order; GPUs without any NVLink link (e.g. PCIe-only) keep
    their relative order at the end.  For a 4-GPU ``2x2`` cross layout
    this yields ``[0, 2, 1, 3]``.
    """
    ordered: List[int] = []
    for comp in topology["components"]:  # type: ignore[union-attr]
        ordered.extend(comp)
    seen = set(ordered)
    ordered.extend(
        gpu for gpu in range(int(topology["gpu_count"])) if gpu not in seen
    )
    return ordered


def _apply_nccl_defaults() -> List[str]:
    """``setdefault`` the Tsukinokan NCCL knobs; return what was applied."""
    applied: List[str] = []
    for key, value in _NCCL_DEFAULTS:
        if key not in os.environ:
            os.environ[key] = value
            applied.append(f"{key}={value}")
    return applied


def _cuda_is_initialized() -> bool:
    """True if torch CUDA has already been initialized (best-effort)."""
    try:
        import torch

        return bool(torch.cuda.is_initialized())
    except Exception:
        return False


def apply_tsukinokan_topology_tuning(server_args) -> None:
    """Best-effort topology detection + NCCL auto-tuning for ``server_args``.

    Never raises; safe to call before ``server_args.resolve_once()``.
    """
    if os.environ.get(TOPOLOGY_ENV_FLAG, "1").strip() == "0":
        logger.info(
            "[Tsukinokan-Sglang] Auto-topology: disabled via %s=0.",
            TOPOLOGY_ENV_FLAG,
        )
        return

    try:
        output = _run_nvidia_smi_topo()
        if output is None:
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: nvidia-smi unavailable; skipping."
            )
            return

        topology = parse_topology_matrix(output)
        n = int(topology["gpu_count"])
        if n == 0:
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: could not parse nvidia-smi output; skipping."
            )
            return

        classification = str(topology["classification"])
        logger.info(
            "[Tsukinokan-Sglang] Auto-topology: %d GPU(s), classification=%s.",
            n,
            classification,
        )
        if topology["nvlink_cross_numa"]:
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: NVLink spans NUMA nodes "
                "(SYS pairs: %s).",
                topology["cross_numa_pairs"],
            )

        # 1) Reorder CUDA_VISIBLE_DEVICES so NVLink islands are contiguous.
        #    Only when the user has not pinned visibility, CUDA is not yet
        #    initialized, and the requested world size uses all (or matches
        #    the detected number of) GPUs.
        world = (
            (getattr(server_args, "tp_size", 1) or 1)
            * (getattr(server_args, "pp_size", 1) or 1)
            * (getattr(server_args, "dp_size", 1) or 1)
        )
        current = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ordered = order_by_islands(topology)
        identity = list(range(n))
        if (
            not current
            and ordered != identity
            and (world >= n or world == n)
            and not _cuda_is_initialized()
        ):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
                str(gpu) for gpu in ordered
            )
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: CUDA_VISIBLE_DEVICES=%s",
                os.environ["CUDA_VISIBLE_DEVICES"],
            )

        # 2) NCCL defaults for NVLink machines (explicit user env wins).
        if topology["nvlink_pairs"]:
            applied = _apply_nccl_defaults()
            if applied:
                logger.info(
                    "[Tsukinokan-Sglang] Auto-topology: NCCL defaults set: %s.",
                    ", ".join(applied),
                )

        # 3) Disable custom all-reduce when the TP group exceeds the largest
        #    NVLink block, or on PCIe-only machines with tp_size > 2.
        tp_size = getattr(server_args, "tp_size", 1) or 1
        largest_block = max(
            (len(comp) for comp in topology["components"] if len(comp) >= 2),
            default=0,
        )
        explicit = any(
            arg == "--disable-custom-all-reduce"
            or arg.startswith("--disable-custom-all-reduce=")
            for arg in sys.argv
        )
        if classification == "pcie_only":
            should_disable = tp_size > 2
        else:
            should_disable = tp_size > largest_block
        if getattr(server_args, "dtype", None) in ("float16", "half"):
            os.environ.setdefault("SGLANG_MAMBA_CONV_DTYPE", "float16")

        if (
            should_disable
            and not explicit
            and not getattr(server_args, "disable_custom_all_reduce", False)
        ):
            server_args.disable_custom_all_reduce = True
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: disable_custom_all_reduce=True "
                "(tp_size=%s, largest NVLink block=%s).",
                tp_size,
                largest_block,
            )
    except Exception as exc:  # never block server startup
        logger.warning(
            "[Tsukinokan-Sglang] Auto-topology: unexpected error (%s); "
            "continuing without tuning.",
            exc,
        )


def run_self_test() -> int:
    """Unit-testable checks for :func:`parse_topology_matrix`. Returns 0."""
    # 4 GPUs in two cross-linked NVLink pairs -> order 0,2,1,3.
    cross = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3",
            "GPU0\tX\tX\tNV4\tX",
            "GPU1\tX\tX\tX\tNV4",
            "GPU2\tNV4\tX\tX\tX",
            "GPU3\tX\tNV4\tX\tX",
        ]
    )
    topo = parse_topology_matrix(cross)
    assert topo["classification"] == "pairwise_nvlink", topo
    assert order_by_islands(topo) == [0, 2, 1, 3], topo

    # 4 GPUs fully connected via NVLink.
    full = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3",
            "GPU0\tX\tNV18\tNV18\tNV18",
            "GPU1\tNV18\tX\tNV18\tNV18",
            "GPU2\tNV18\tNV18\tX\tNV18",
            "GPU3\tNV18\tNV18\tNV18\tX",
        ]
    )
    topo = parse_topology_matrix(full)
    assert topo["classification"] == "full_nvlink", topo
    assert order_by_islands(topo) == [0, 1, 2, 3], topo

    # No NVLink links at all.
    pcie = "\n".join(
        [
            "\tGPU0\tGPU1",
            "GPU0\tX\tPHB",
            "GPU1\tPHB\tX",
        ]
    )
    topo = parse_topology_matrix(pcie)
    assert topo["classification"] == "pcie_only", topo

    # Cross-NUMA (SYS) pair without NVLink.
    numa = "\n".join(
        [
            "\tGPU0\tGPU1",
            "GPU0\tX\tSYS",
            "GPU1\tSYS\tX",
        ]
    )
    topo = parse_topology_matrix(numa)
    assert topo["classification"] == "pcie_only", topo
    assert topo["cross_numa_pairs"] == [(0, 1)], topo
    assert topo["nvlink_cross_numa"] is False, topo

    print(
        "[Tsukinokan-Sglang] run_self_test: all topology parsing checks passed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())