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

# NVLink hosts pin NCCL to the NVLink transport level. Pure-PCIe hosts must
# NOT get this: NVL is stricter than PIX/PHB and would disable their P2P.
_NVLINK_DEFAULTS = (("NCCL_P2P_LEVEL", "NVL"),)

# Single-node defaults applied on every multi-GPU host (NVLink or not).
_SINGLE_NODE_DEFAULTS = (
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_SHM_DISABLE", "0"),
)

# Cross-NUMA (SYS) hosts get extra channels to compensate for QPI/UPI hops.
_CROSS_NUMA_DEFAULTS = (("NCCL_MIN_NCHANNELS", "4"),)

# Consumer PCIe DP-Attention sub-groups (no NVLink, attn_dp_size > 1) can hit
# CUDA error 205 (CUDA_ERROR_MAP_FAILED) without P2P/cuMem disabled.
_PCIE_ATTN_DP_DEFAULTS = (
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
    ``pairs``, ``classification``, ``cross_numa_pairs``,
    ``nvlink_cross_numa``, ``numa_nodes``, ``numa_cross_pair_count``,
    ``nvlink_groups``, ``island_size`` and ``contiguous_device_order``.
    ``classification`` is one of ``full_nvlink``, ``island_nvlink``,
    ``pairwise_nvlink``, ``partial_nvlink``, ``pcie_only``, ``single_gpu``
    or ``unknown``.
    """
    rows: Dict[int, List[str]] = {}
    numa_affinity: Dict[int, Optional[str]] = {}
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
            "numa_nodes": None,
            "numa_cross_pair_count": 0,
            "nvlink_groups": [],
            "island_size": None,
            "contiguous_device_order": None,
        }

    # Trailing columns after the matrix are CPU Affinity, NUMA Affinity,
    # and GPU NUMA ID; NUMA Affinity is the second-to-last column. Extract
    # only after n is known and keys are validated, so the slice is the
    # full matrix width (1 + n) and sparse indices cannot KeyError.
    for idx in range(n):
        parts = rows[idx]
        remainder = parts[1 + n :]
        numa_affinity[idx] = remainder[-2] if len(remainder) >= 3 else None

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
    elif (
        n % 2 == 0
        and all(
            sum(1 for a, b in nvlink_pairs if a == g or b == g) == 1
            for g in range(n)
        )
    ):
        # Every GPU has exactly one NVLink neighbor: pure pairs.
        classification = "pairwise_nvlink"
    elif (
        len(components) >= 2
        and len({len(comp) for comp in components}) == 1
        and len(components[0]) >= 3
        and sum(len(comp) for comp in components) == n
    ):
        # Uniform NVLink islands covering every GPU.
        classification = "island_nvlink"
    else:
        classification = "partial_nvlink"

    # Cross-NUMA detection mirrors preflight_check: SYS pairs, an NVLink
    # island spanning two NUMA nodes, or SYS between islands all count.
    numa_nodes: Optional[List[Optional[str]]] = None
    parsed_nodes = [
        node
        for node in (numa_affinity.get(gpu) for gpu in range(n))
        if node is not None and node != "N/A"
    ]
    if parsed_nodes:
        numa_nodes = [
            (
                numa_affinity.get(gpu)
                if numa_affinity.get(gpu) and numa_affinity.get(gpu) != "N/A"
                else None
            )
            for gpu in range(n)
        ]
    intra_island_cross_numa = False
    if numa_nodes is not None:
        for comp in components:
            nodes = {
                numa_nodes[gpu] for gpu in comp if numa_nodes[gpu] is not None
            }
            if len(nodes) > 1:
                intra_island_cross_numa = True
    parent_map = {gpu: comp[0] for comp in components for gpu in comp}
    inter_island_sys = any(
        parent_map[a] != parent_map[b] for a, b in sys_pairs
    )
    nvlink_cross_numa = bool(nvlink_pairs) and (
        intra_island_cross_numa or inter_island_sys
    )

    island_size: Optional[int] = None
    if classification == "pairwise_nvlink":
        island_size = 2
    elif classification == "island_nvlink":
        island_size = len(components[0])
    nvlink_groups = [comp for comp in components if len(comp) >= 2]
    ordered = order_by_islands(
        {
            "components": components,
            "gpu_count": n,
        }
    )
    contiguous = (
        ",".join(str(gpu) for gpu in ordered)
        if classification in ("pairwise_nvlink", "island_nvlink")
        else None
    )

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
        "nvlink_cross_numa": nvlink_cross_numa,
        "numa_nodes": numa_nodes,
        "numa_cross_pair_count": len(sys_pairs),
        "nvlink_groups": nvlink_groups,
        "island_size": island_size,
        "contiguous_device_order": contiguous,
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


def select_gpus(ordered: List[int], topology: Dict[str, object], world: int) -> List[int]:
    """Pick ``world`` GPUs preferring whole NVLink islands.

    Whole islands are taken first (by lowest index) so the TP group spans
    as few NVLink boundaries as possible; leftover slots are filled from
    the remaining GPUs in island order.
    """
    comps = [list(comp) for comp in topology["components"]]  # type: ignore[union-attr]
    chosen: List[int] = []
    for comp in comps:
        if len(chosen) + len(comp) <= world:
            chosen.extend(comp)
    if len(chosen) < world:
        taken = set(chosen)
        rest = [gpu for comp in comps for gpu in comp if gpu not in taken]
        rest += [
            gpu
            for gpu in range(int(topology["gpu_count"]))  # type: ignore[call-overload]
            if gpu not in taken
        ]
        for gpu in rest:
            if len(chosen) >= world:
                break
            if gpu not in taken:
                chosen.append(gpu)
                taken.add(gpu)
    return chosen


def _apply_nccl_defaults(
    *,
    has_nvlink: bool,
    cross_numa: bool,
    multi_gpu: bool = True,
    single_node: bool = True,
    pcie_attn_dp: bool = False,
    allow_cross_island_pcie_p2p: bool = False,
) -> List[str]:
    """``setdefault`` the Tsukinokan NCCL knobs; return what was applied.

    ``NCCL_P2P_DISABLE`` and ``NCCL_CUMEM_ENABLE`` are only set for PCIe-only
    DP-Attention (``pcie_attn_dp=True`` and ``not has_nvlink``): NVLink machines
    need P2P alive, and CUMEM ownership otherwise belongs to the engine's
    symm-mem decision (``entrypoints/engine.py``). ``NCCL_P2P_LEVEL`` is only
    set on NVLink hosts when the TP group stays within one NVLink island or
    spans NUMA nodes; same-NUMA cross-island TP leaves it unset so NCCL can
    use PCIe P2P instead of falling back to SHM.
    """
    applied: List[str] = []
    if not multi_gpu:
        # Single-GPU or unknown topology: skip NCCL tuning entirely.
        return applied
    knobs: List = []
    if single_node:
        knobs += list(_SINGLE_NODE_DEFAULTS)
    if has_nvlink and not allow_cross_island_pcie_p2p:
        knobs += list(_NVLINK_DEFAULTS)
    if cross_numa:
        knobs += list(_CROSS_NUMA_DEFAULTS)
    if pcie_attn_dp and not has_nvlink:
        knobs += list(_PCIE_ATTN_DP_DEFAULTS)
    for key, value in knobs:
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
        #    Only when the user has not pinned visibility and CUDA is not yet
        #    initialized. When world < gpu_count, pick whole islands first so
        #    the TP group does not straddle two islands (e.g. 8-GPU 2x4
        #    islands at world=4 must select [0,1,2,3], not the raw 0,1,2,3).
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
            and not _cuda_is_initialized()
            and world <= n
        ):
            selected = ordered if world == n else select_gpus(ordered, topology, world)
            if world > 1 and selected != identity[:world]:
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
                    str(gpu) for gpu in selected
                )
                logger.info(
                    "[Tsukinokan-Sglang] Auto-topology: CUDA_VISIBLE_DEVICES=%s",
                    os.environ["CUDA_VISIBLE_DEVICES"],
                )

        # 2) NCCL defaults (explicit user env wins). NVLink machines keep P2P
        #    alive; MIN_NCHANNELS only for cross-NUMA, matching preflight.
        #    NCCL does not recognize "NODE" (nvidia-smi terminology); map it to "SYS".
        if os.environ.get("NCCL_P2P_LEVEL", "").strip().upper() == "NODE":
            os.environ["NCCL_P2P_LEVEL"] = "SYS"
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: normalized NCCL_P2P_LEVEL=NODE -> SYS "
                "(NCCL only accepts LOC/NVL/PIX/PXB/PHB/SYS)."
            )
        has_nvlink = bool(topology["nvlink_pairs"])
        cross_numa = bool(topology["nvlink_cross_numa"]) or bool(
            topology["cross_numa_pairs"]
        )
        single_node = (getattr(server_args, "nnodes", 1) or 1) == 1
        attn_dp_size = getattr(server_args, "attn_dp_size", 1) or 1
        pcie_attn_dp = (not has_nvlink) and attn_dp_size > 1
        tp_size = server_args.tp_size or 1
        largest_block = max(
            (len(comp) for comp in topology["components"] if len(comp) >= 2),
            default=0,
        )
        allow_cross_island_pcie_p2p = (
            has_nvlink and tp_size > largest_block and not cross_numa
        )
        if allow_cross_island_pcie_p2p and "NCCL_P2P_LEVEL" not in os.environ:
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: leaving NCCL_P2P_LEVEL unset "
                "for same-NUMA cross-island TP (tp_size=%s, largest NVLink block=%s) "
                "so cross-pair hops can use PCIe P2P.",
                tp_size,
                largest_block,
            )
        applied = _apply_nccl_defaults(
            has_nvlink=has_nvlink,
            cross_numa=cross_numa,
            multi_gpu=(n >= 2 and classification != "unknown"),
            single_node=single_node,
            pcie_attn_dp=pcie_attn_dp,
            allow_cross_island_pcie_p2p=allow_cross_island_pcie_p2p,
        )
        if applied:
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: NCCL defaults set: %s.",
                ", ".join(applied),
            )

        # 3) Disable custom all-reduce when the TP group exceeds the largest
        #    NVLink block, or on PCIe-only machines with tp_size > 2, unless
        #    the opt-in SM8x P2P AllReduce flag is enabled for TP=2 or TP=4.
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

        sm8x_p2p_opt_in = bool(server_args.tsukinokan_sglang_sm8x_p2p_allreduce)
        if should_disable and sm8x_p2p_opt_in and tp_size in (2, 4):
            logger.info(
                "[Tsukinokan-Sglang] Auto-topology: keeping custom all-reduce enabled "
                "for opt-in SM8x P2P AllReduce (tp_size=%s, classification=%s).",
                tp_size,
                classification,
            )
        elif (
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

    # NCCL defaults never inject P2P_DISABLE or CUMEM_ENABLE; MIN_NCHANNELS
    # only on cross-NUMA hosts (aligned with preflight_check.py).
    saved = dict(os.environ)
    try:
        for key in ("NCCL_P2P_LEVEL", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE",
                    "NCCL_MIN_NCHANNELS", "NCCL_P2P_DISABLE", "NCCL_CUMEM_ENABLE"):
            os.environ.pop(key, None)
        _apply_nccl_defaults(has_nvlink=True, cross_numa=False)
        assert "NCCL_P2P_DISABLE" not in os.environ
        assert "NCCL_CUMEM_ENABLE" not in os.environ
        assert "NCCL_MIN_NCHANNELS" not in os.environ
        assert os.environ["NCCL_P2P_LEVEL"] == "NVL"
        for key in ("NCCL_P2P_LEVEL", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE"):
            os.environ.pop(key, None)
        _apply_nccl_defaults(has_nvlink=False, cross_numa=True)
        assert os.environ["NCCL_MIN_NCHANNELS"] == "4"
        assert "NCCL_P2P_DISABLE" not in os.environ
        # User exports always win over setdefault.
        os.environ["NCCL_P2P_LEVEL"] = "PHB"
        os.environ.pop("NCCL_SHM_DISABLE", None)
        _apply_nccl_defaults(has_nvlink=True, cross_numa=True)
        assert os.environ["NCCL_P2P_LEVEL"] == "PHB"
    finally:
        os.environ.clear()
        os.environ.update(saved)

    # 8-GPU interleaved 2x4 NVLink islands, world=4: must pick whole islands.
    interleaved = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7",
            "GPU0\tX\tSYS\tNV4\tSYS\tNV4\tSYS\tNV4\tSYS",
            "GPU1\tSYS\tX\tSYS\tNV4\tSYS\tNV4\tSYS\tNV4",
            "GPU2\tNV4\tSYS\tX\tSYS\tNV4\tSYS\tNV4\tSYS",
            "GPU3\tSYS\tNV4\tSYS\tX\tSYS\tNV4\tSYS\tNV4",
            "GPU4\tNV4\tSYS\tNV4\tSYS\tX\tSYS\tNV4\tSYS",
            "GPU5\tSYS\tNV4\tSYS\tNV4\tSYS\tX\tSYS\tNV4",
            "GPU6\tNV4\tSYS\tNV4\tSYS\tNV4\tSYS\tX\tSYS",
            "GPU7\tSYS\tNV4\tSYS\tNV4\tSYS\tNV4\tSYS\tX",
        ]
    )
    topo = parse_topology_matrix(interleaved)
    assert topo["classification"] == "island_nvlink", topo
    ordered = order_by_islands(topo)
    assert ordered == [0, 2, 4, 6, 1, 3, 5, 7], ordered
    assert select_gpus(ordered, topo, 4) == [0, 2, 4, 6], ordered
    assert select_gpus(ordered, topo, 2) == [0, 2], ordered
    assert select_gpus(ordered, topo, 8) == ordered, ordered

    # 8-GPU 4x2 NVLink pairs, world=4: first two pairs, island-contiguous.
    pairs_4x2 = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7",
            "GPU0\tX\tSYS\tNV12\tSYS\tSYS\tSYS\tSYS\tSYS",
            "GPU1\tSYS\tX\tSYS\tNV12\tSYS\tSYS\tSYS\tSYS",
            "GPU2\tNV12\tSYS\tX\tSYS\tSYS\tSYS\tSYS\tSYS",
            "GPU3\tSYS\tNV12\tSYS\tX\tSYS\tSYS\tSYS\tSYS",
            "GPU4\tSYS\tSYS\tSYS\tSYS\tX\tSYS\tNV12\tSYS",
            "GPU5\tSYS\tSYS\tSYS\tSYS\tSYS\tX\tSYS\tNV12",
            "GPU6\tSYS\tSYS\tSYS\tSYS\tNV12\tSYS\tX\tSYS",
            "GPU7\tSYS\tSYS\tSYS\tSYS\tSYS\tNV12\tSYS\tX",
        ]
    )
    topo = parse_topology_matrix(pairs_4x2)
    assert topo["classification"] == "pairwise_nvlink", topo
    ordered = order_by_islands(topo)
    assert ordered == [0, 2, 1, 3, 4, 6, 5, 7], ordered
    assert select_gpus(ordered, topo, 4) == [0, 2, 1, 3], ordered

    # Pure-PCIe cross-NUMA host must NOT get NCCL_P2P_LEVEL=NVL.
    saved = dict(os.environ)
    try:
        for key in ("NCCL_P2P_LEVEL", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE",
                    "NCCL_MIN_NCHANNELS"):
            os.environ.pop(key, None)
        _apply_nccl_defaults(has_nvlink=False, cross_numa=True)
        assert "NCCL_P2P_LEVEL" not in os.environ, "pure-PCIe must not get NVL"
        assert os.environ["NCCL_MIN_NCHANNELS"] == "4"
        for key in ("NCCL_P2P_LEVEL", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE",
                    "NCCL_MIN_NCHANNELS"):
            os.environ.pop(key, None)
        # Multi-GPU same-NUMA pure-PCIe gets single-node IB/SHM defaults; single-GPU skips.
        _apply_nccl_defaults(has_nvlink=False, cross_numa=False, multi_gpu=True)
        assert os.environ["NCCL_IB_DISABLE"] == "1"
        assert os.environ["NCCL_SHM_DISABLE"] == "0"
        assert "NCCL_P2P_LEVEL" not in os.environ
        for key in ("NCCL_IB_DISABLE", "NCCL_SHM_DISABLE"):
            os.environ.pop(key, None)
        assert _apply_nccl_defaults(has_nvlink=False, cross_numa=False, multi_gpu=False) == []
    finally:
        os.environ.clear()
        os.environ.update(saved)

    # Non-uniform islands (3 NVLink + 1 PCIe) must be partial_nvlink.
    mixed = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3",
            "GPU0\tX\tNV4\tNV4\tPHB",
            "GPU1\tNV4\tX\tNV4\tPHB",
            "GPU2\tNV4\tNV4\tX\tPHB",
            "GPU3\tPHB\tPHB\tPHB\tX",
        ]
    )
    topo = parse_topology_matrix(mixed)
    assert topo["classification"] == "partial_nvlink", topo

    # NUMA column extraction must not leak matrix cells as node names.
    no_numa_cols = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2\tGPU3",
            "GPU0\tX\tNV4\tNV4\tNV4",
            "GPU1\tNV4\tX\tNV4\tNV4",
            "GPU2\tNV4\tNV4\tX\tNV4",
            "GPU3\tNV4\tNV4\tNV4\tX",
        ]
    )
    topo = parse_topology_matrix(no_numa_cols)
    assert topo["numa_nodes"] is None, topo

    # Sparse GPU indices (GPU0, GPU2) must return unknown without KeyError.
    sparse = "\n".join(
        [
            "\tGPU0\tGPU1\tGPU2",
            "GPU0\tX\tPHB\tPHB",
            "GPU2\tPHB\tPHB\tX",
        ]
    )
    topo = parse_topology_matrix(sparse)
    assert topo["classification"] == "unknown", topo

    # Multi-node (single_node=False) skips NCCL_IB_DISABLE; PCIe DP-Attention
    # sets P2P_DISABLE=1 & CUMEM_ENABLE=0 (respecting user overrides), while
    # pairwise NVLink + attn_dp_size=2 leaves P2P alive.
    class _DummyArgs:
        def __init__(
            self,
            *,
            tp_size=2,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            nnodes=1,
            tsukinokan_sglang_sm8x_p2p_allreduce=False,
        ):
            self.tp_size = tp_size
            self.pp_size = pp_size
            self.dp_size = dp_size
            self.attn_dp_size = attn_dp_size
            self.nnodes = nnodes
            self.disable_custom_all_reduce = False
            self.dtype = "bfloat16"
            self.tsukinokan_sglang_sm8x_p2p_allreduce = (
                tsukinokan_sglang_sm8x_p2p_allreduce
            )

    saved = dict(os.environ)
    orig_run = globals()["_run_nvidia_smi_topo"]
    orig_init = globals()["_cuda_is_initialized"]
    try:
        for key in (
            "NCCL_P2P_LEVEL",
            "NCCL_IB_DISABLE",
            "NCCL_SHM_DISABLE",
            "NCCL_MIN_NCHANNELS",
            "NCCL_P2P_DISABLE",
            "NCCL_CUMEM_ENABLE",
            "CUDA_VISIBLE_DEVICES",
        ):
            os.environ.pop(key, None)

        _apply_nccl_defaults(has_nvlink=False, cross_numa=False, single_node=False)
        assert "NCCL_IB_DISABLE" not in os.environ
        assert "NCCL_SHM_DISABLE" not in os.environ

        pcie_4 = "\n".join(
            [
                "\tGPU0\tGPU1\tGPU2\tGPU3",
                "GPU0\tX\tPHB\tPHB\tPHB",
                "GPU1\tPHB\tX\tPHB\tPHB",
                "GPU2\tPHB\tPHB\tX\tPHB",
                "GPU3\tPHB\tPHB\tPHB\tX",
            ]
        )
        globals()["_run_nvidia_smi_topo"] = lambda timeout=3.0: pcie_4
        globals()["_cuda_is_initialized"] = lambda: False

        apply_tsukinokan_topology_tuning(_DummyArgs(tp_size=2, attn_dp_size=2, nnodes=2))
        assert "NCCL_IB_DISABLE" not in os.environ
        assert os.environ["NCCL_P2P_DISABLE"] == "1"
        assert os.environ["NCCL_CUMEM_ENABLE"] == "0"

        # User export wins over PCIe DP-Attention defaults.
        os.environ["NCCL_P2P_DISABLE"] = "0"
        os.environ.pop("NCCL_CUMEM_ENABLE", None)
        apply_tsukinokan_topology_tuning(_DummyArgs(tp_size=2, attn_dp_size=2, nnodes=1))
        assert os.environ["NCCL_P2P_DISABLE"] == "0"
        assert os.environ["NCCL_CUMEM_ENABLE"] == "0"
        assert os.environ["NCCL_IB_DISABLE"] == "1"

        # NCCL_P2P_LEVEL=NODE (nvidia-smi terminology) must be normalized to SYS.
        os.environ["NCCL_P2P_LEVEL"] = "NODE"
        globals()["_run_nvidia_smi_topo"] = lambda timeout=3.0: pcie_4
        apply_tsukinokan_topology_tuning(_DummyArgs(tp_size=4, attn_dp_size=1, nnodes=1))
        assert os.environ["NCCL_P2P_LEVEL"] == "SYS"

        # Pairwise NVLink + attn_dp_size=2 must NOT disable P2P or cuMem.
        for key in ("NCCL_P2P_DISABLE", "NCCL_CUMEM_ENABLE", "CUDA_VISIBLE_DEVICES"):
            os.environ.pop(key, None)
        globals()["_run_nvidia_smi_topo"] = lambda timeout=3.0: cross
        apply_tsukinokan_topology_tuning(_DummyArgs(tp_size=2, attn_dp_size=2, nnodes=1))
        assert "NCCL_P2P_DISABLE" not in os.environ
        assert "NCCL_CUMEM_ENABLE" not in os.environ

        # 2x2 NVLink same-NUMA TP=4: skip NCCL_P2P_LEVEL=NVL; opt-in flag keeps custom AR on.
        os.environ.pop("NCCL_P2P_LEVEL", None)
        args_default = _DummyArgs(tp_size=4, attn_dp_size=1, nnodes=1)
        apply_tsukinokan_topology_tuning(args_default)
        assert "NCCL_P2P_LEVEL" not in os.environ
        assert args_default.disable_custom_all_reduce is True

        os.environ.pop("NCCL_P2P_LEVEL", None)
        args_opt_in = _DummyArgs(
            tp_size=4,
            attn_dp_size=1,
            nnodes=1,
            tsukinokan_sglang_sm8x_p2p_allreduce=True,
        )
        apply_tsukinokan_topology_tuning(args_opt_in)
        assert "NCCL_P2P_LEVEL" not in os.environ
        assert args_opt_in.disable_custom_all_reduce is False

        # 2x2 NVLink cross-NUMA TP=4: keep NCCL_P2P_LEVEL=NVL.
        cross_numa_2x2 = "\n".join(
            [
                "\tGPU0\tGPU1\tGPU2\tGPU3",
                "GPU0\tX\tSYS\tNV4\tSYS",
                "GPU1\tSYS\tX\tSYS\tNV4",
                "GPU2\tNV4\tSYS\tX\tSYS",
                "GPU3\tSYS\tNV4\tSYS\tX",
            ]
        )
        os.environ.pop("NCCL_P2P_LEVEL", None)
        globals()["_run_nvidia_smi_topo"] = lambda timeout=3.0: cross_numa_2x2
        apply_tsukinokan_topology_tuning(_DummyArgs(tp_size=4, attn_dp_size=1, nnodes=1))
        assert os.environ["NCCL_P2P_LEVEL"] == "NVL"

        # Pure PCIe TP=4: default disables custom AR; opt-in flag keeps it enabled.
        globals()["_run_nvidia_smi_topo"] = lambda timeout=3.0: pcie_4
        pcie_default = _DummyArgs(tp_size=4, attn_dp_size=1, nnodes=1)
        apply_tsukinokan_topology_tuning(pcie_default)
        assert pcie_default.disable_custom_all_reduce is True

        pcie_opt_in = _DummyArgs(
            tp_size=4,
            attn_dp_size=1,
            nnodes=1,
            tsukinokan_sglang_sm8x_p2p_allreduce=True,
        )
        apply_tsukinokan_topology_tuning(pcie_opt_in)
        assert pcie_opt_in.disable_custom_all_reduce is False
    finally:
        globals()["_run_nvidia_smi_topo"] = orig_run
        globals()["_cuda_is_initialized"] = orig_init
        os.environ.clear()
        os.environ.update(saved)

    print(
        "[Tsukinokan-Sglang] run_self_test: all topology parsing checks passed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())