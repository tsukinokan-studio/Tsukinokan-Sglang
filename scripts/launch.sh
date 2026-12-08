#!/usr/bin/env bash
set -euo pipefail

# Launcher for < SM89 / Ampere & legacy multi-GPU servers.
# The default profile uses a 1M context window, FP8 KV cache, and persistent
# TileLang/Triton/FlashInfer JIT caches. Use 128K/256K overrides for faster
# short-context serving, or enable HiCache for a file-backed hierarchical cache.
#
# Examples:
#   1M + HiCache:
#     ENABLE_HICACHE=1 HICACHE_SIZE=10 scripts/launch.sh
#   128K / 256K high-speed:
#     CONTEXT_LENGTH=131072 KV_CACHE_DTYPE=bfloat16 scripts/launch.sh
#     CONTEXT_LENGTH=262144 KV_CACHE_DTYPE=bfloat16 scripts/launch.sh
#   Attention data parallelism:
#     ATTN_DP_SIZE=2 scripts/launch.sh
#   MTP/NEXTN hook:
#     ENABLE_MTP=1 scripts/launch.sh

usage() {
  cat <<'EOF'
Usage: scripts/launch.sh [SGLang server args...]

Launch Qwen4-35B-A3B with SGLang on < SM89 / Ampere multi-GPU servers.
Additional arguments are forwarded to sglang.launch_server.

Environment:
  MODEL_DIR                  Local model directory mounted at /models.
                             Default: ./models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE
  CONTAINER_NAME             Docker container name.
                             Default: tsukinokan-sglang
  IMAGE                      Container image. SGLANG_IMAGE_NAME is also accepted.
                             Default: ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest
  PORT                       Host/container API port. Default: 19080
  API_KEY                    Optional server API key. Defaults to EMPTY, or
                             SGLANG_API_KEY when that variable is set. The key is
                             passed only when non-empty and not EMPTY.
  AUTO_TOPOLOGY              0 or 1. Default: 1. When enabled, probe nvidia-smi
                             topology and auto-tune TP/attention-DP/GPU order.
                             Pairwise NVLink uses TP=2 per island; island_nvlink
                             (uniform NVLink islands of size >= 3) uses
                             TP=island_size with ATTN_DP=num_islands. Both keep
                             NCCL_P2P_LEVEL=NVL; cross-NUMA SYS hosts also get
                             NCCL_IB_DISABLE=1 and NCCL_MIN_NCHANNELS=4.
                             PCIe-only keeps cross-GPU P2P disabled for
                             attention DP.
  PP_SIZE                    Optional pipeline-parallel size, e.g. PP_SIZE=2 or
                             --pp-size 2. When set explicitly, the launcher does
                             not force ATTN_DP_SIZE, enabling TP=2 + PP=2 across
                             NVLink islands when one island cannot hold the
                             model.
  NCCL_IB_DISABLE            Override the NCCL InfiniBand-disable flag. Defaults
                             to 1; user exports are preserved.
  NCCL_MIN_NCHANNELS         Override the NCCL minimum channel count. Set to 4
                             automatically when cross-NUMA SYS is detected.
  NCCL_SHM_DISABLE           Override the NCCL shared-memory-disable flag. Set
                             to 0 automatically for PCIe-only and cross-NUMA
                             topologies; user exports are preserved.
  NCCL_P2P_DISABLE           Override the NCCL peer-to-peer-disable flag. NVLink
                             modes default it to 0 (P2P stays enabled); it is
                             only forced to 1 for PCIe-only attention-DP setups.
                             User exports always win.
  NCCL_CUMEM_ENABLE          Override the NCCL cuMem-enable flag. Only defaulted
                             (to 0) for PCIe-only attention-DP setups; the
                             container's symm-mem logic owns it otherwise. User
                             exports always win.
  SGLANG_ENABLE_PCIE_IPC_ALLREDUCE
                             Explicit opt-in (default: off) for the FlashInfer
                             PCIe-IPC all-reduce backend. Requires a PCIe-only
                             host, tp in {2,4,8}, bfloat16 dtype (>= SM80), and
                             mainboard P2P compatibility; pair with
                             SGLANG_PCIE_IPC_MAX_NUMEL to bound the workspace.
                             Never enable it by default.
  TP_SIZE                    Tensor-parallel size. Default: 4, or 2 when
                             AUTO_TOPOLOGY detects pairwise NVLink.
  EP_SIZE                    Expert-parallel size. Default: 4
  ATTN_DP_SIZE               Attention data-parallel size. Default: 1, or the
                             NVLink-pair count with AUTO_TOPOLOGY pairwise mode.
                             PCIe-only values greater than 1 set
                             NCCL_P2P_DISABLE=1 and NCCL_CUMEM_ENABLE=0.
  CUDA_VISIBLE_DEVICES       GPU order exposed to the container. AUTO_TOPOLOGY
                             pairwise mode reorders pairs contiguously unless
                             this variable is set explicitly.
  CONTEXT_LENGTH             Context length. Default: 1048576 (1M)
  KV_CACHE_DTYPE             fp8_e4m3, fp8_e5m2, or bfloat16.
                             Default: fp8_e4m3
  MAX_RUNNING_REQUESTS       Maximum concurrent requests. Default: 16
  MAMBA_FULL_MEMORY_RATIO    Mamba state reservation ratio. Default: 0.25
  CUDA_GRAPH_MAX_BS_PREFILL  Maximum prefill CUDA graph batch size. Default: 2048
  MEM_FRACTION_STATIC        Static GPU memory fraction. Default: 0.78
  CACHE_DIR                  Persistent JIT cache directory mounted at /root/.cache.
                             Default: ./cache/sglang
  ENABLE_HICACHE             0 or 1. Default: 0
  HICACHE_SIZE               Per-rank HiCache host RAM pool in GB (across TP
                             ranks; 10 allocates ~40 GB total at TP=4). Default: 10
  HICACHE_WRITE_POLICY       HiCache write policy. Default: write_through
  HICACHE_DIR                File-backed HiCache directory mounted at /hicache.
                             Default: ./cache/hicache
  ENABLE_MTP                 0 or 1. Adds --speculative-algorithm NEXTN when 1.
                             Default: 0
  TOOL_CALL_PARSER           SGLang tool-call parser (empty or none disables).
                             Default: qwen4

Examples:
  # Default 1M profile with persistent JIT caches.
  scripts/launch.sh

  # 1M profile with file-backed HiCache (~40 GB total host RAM across TP=4).
  ENABLE_HICACHE=1 HICACHE_SIZE=10 scripts/launch.sh

  # Faster 128K or 256K profiles.
  CONTEXT_LENGTH=131072 KV_CACHE_DTYPE=bfloat16 scripts/launch.sh
  CONTEXT_LENGTH=262144 KV_CACHE_DTYPE=bfloat16 scripts/launch.sh

  # Automatic topology tuning (default): 4x PCIe or two NVLink pairs.
  scripts/launch.sh

  # TP=2 + PP=2 across two NVLink pairs when one pair cannot hold the model.
  scripts/launch.sh --pp-size 2

  # Disable topology probing and use the legacy 4-way TP profile.
  AUTO_TOPOLOGY=0 scripts/launch.sh

  # Attention data parallelism on four PCIe GPUs.
  AUTO_TOPOLOGY=0 ATTN_DP_SIZE=2 scripts/launch.sh

  # Optional MTP/NEXTN hook; checkpoint and image support are required.
  ENABLE_MTP=1 scripts/launch.sh
EOF
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac

require_positive_uint() {
  local name="$1"
  local value="$2"

  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Invalid %s: expected a positive integer, got %q\n' "$name" "$value" >&2
    exit 2
  fi
}

require_decimal() {
  local name="$1"
  local value="$2"

  if [[ ! "$value" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    printf 'Invalid %s: expected a decimal number, got %q\n' "$name" "$value" >&2
    exit 2
  fi
}

AUTO_TOPOLOGY="${AUTO_TOPOLOGY:-1}"
TP_SIZE_EXPLICIT=0
EP_SIZE_EXPLICIT=0
ATTN_DP_SIZE_EXPLICIT=0
CUDA_VISIBLE_DEVICES_EXPLICIT=0
if [[ -n "${TP_SIZE+x}" ]]; then
  TP_SIZE_EXPLICIT=1
fi
if [[ -n "${EP_SIZE+x}" ]]; then
  EP_SIZE_EXPLICIT=1
fi
if [[ -n "${ATTN_DP_SIZE+x}" ]]; then
  ATTN_DP_SIZE_EXPLICIT=1
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  CUDA_VISIBLE_DEVICES_EXPLICIT=1
fi

# Optional pipeline-parallel override, e.g. TP=2 + PP=2 across NVLink islands.
PP_SIZE="${PP_SIZE:-}"
PP_SIZE_EXPLICIT=0
if [[ -n "$PP_SIZE" ]]; then
  PP_SIZE_EXPLICIT=1
fi
PP_SIZE_FROM_ARGS=0
prev_arg=""
for arg in "$@"; do
  if [[ "$prev_arg" == "--pp-size" ]]; then
    PP_SIZE="$arg"
    PP_SIZE_FROM_ARGS=1
  fi
  if [[ "$arg" == --pp-size=* ]]; then
    PP_SIZE="${arg#--pp-size=}"
    PP_SIZE_FROM_ARGS=1
  fi
  prev_arg="$arg"
done
if [[ -n "$PP_SIZE" ]]; then
  require_positive_uint "PP_SIZE" "$PP_SIZE"
fi

KV_CACHE_DTYPE_EXPLICIT=0
if [[ -n "${KV_CACHE_DTYPE+x}" ]]; then
  KV_CACHE_DTYPE_EXPLICIT=1
fi
CUDA_GRAPH_MAX_BS_PREFILL_EXPLICIT=0
if [[ -n "${CUDA_GRAPH_MAX_BS_PREFILL+x}" ]]; then
  CUDA_GRAPH_MAX_BS_PREFILL_EXPLICIT=1
fi
MODEL_DIR="${MODEL_DIR:-./models/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
CONTAINER_NAME="${CONTAINER_NAME:-tsukinokan-sglang}"
IMAGE="${IMAGE:-${SGLANG_IMAGE_NAME:-ghcr.io/tsukinokan-studio/tsukinokan-sglang:latest}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-19080}"
API_KEY="${API_KEY:-${SGLANG_API_KEY:-EMPTY}}"
TP_SIZE="${TP_SIZE:-4}"
EP_SIZE="${EP_SIZE:-4}"
ATTN_DP_SIZE="${ATTN_DP_SIZE:-1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-16}"
MAMBA_FULL_MEMORY_RATIO="${MAMBA_FULL_MEMORY_RATIO:-0.25}"
CUDA_GRAPH_MAX_BS_PREFILL="${CUDA_GRAPH_MAX_BS_PREFILL:-2048}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.78}"
CACHE_DIR="${CACHE_DIR:-./cache/sglang}"
ENABLE_HICACHE="${ENABLE_HICACHE:-0}"
HICACHE_SIZE="${HICACHE_SIZE:-10}"
HICACHE_WRITE_POLICY="${HICACHE_WRITE_POLICY:-write_through}"
HICACHE_DIR="${HICACHE_DIR:-./cache/hicache}"
ENABLE_MTP="${ENABLE_MTP:-0}"
MTP_MAX_BS="${MTP_MAX_BS:-}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen4}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

require_positive_uint "PORT" "$PORT"
require_positive_uint "TP_SIZE" "$TP_SIZE"
require_positive_uint "EP_SIZE" "$EP_SIZE"
require_positive_uint "ATTN_DP_SIZE" "$ATTN_DP_SIZE"
require_positive_uint "CONTEXT_LENGTH" "$CONTEXT_LENGTH"
require_positive_uint "MAX_RUNNING_REQUESTS" "$MAX_RUNNING_REQUESTS"
require_positive_uint "CUDA_GRAPH_MAX_BS_PREFILL" "$CUDA_GRAPH_MAX_BS_PREFILL"
require_positive_uint "HICACHE_SIZE" "$HICACHE_SIZE"
require_decimal "MAMBA_FULL_MEMORY_RATIO" "$MAMBA_FULL_MEMORY_RATIO"
require_decimal "MEM_FRACTION_STATIC" "$MEM_FRACTION_STATIC"

if (( PORT > 65535 )); then
  printf 'Invalid PORT: expected a value between 1 and 65535, got %q\n' "$PORT" >&2
  exit 2
fi

case "$KV_CACHE_DTYPE" in
  fp8_e4m3|fp8_e5m2|bfloat16|float16|auto)
    ;;
  *)
    printf 'Invalid KV_CACHE_DTYPE: expected fp8_e4m3, fp8_e5m2, bfloat16, float16, or auto, got %q\n' "$KV_CACHE_DTYPE" >&2
    exit 2
    ;;
esac

case "$ENABLE_HICACHE" in
  0|1)
    ;;
  *)
    printf 'Invalid ENABLE_HICACHE: expected 0 or 1, got %q\n' "$ENABLE_HICACHE" >&2
    exit 2
    ;;
esac

case "$ENABLE_MTP" in
  0|1)
    ;;
  *)
    printf 'Invalid ENABLE_MTP: expected 0 or 1, got %q\n' "$ENABLE_MTP" >&2
    exit 2
    ;;
esac

case "$AUTO_TOPOLOGY" in
  0|1)
    ;;
  *)
    printf 'Invalid AUTO_TOPOLOGY: expected 0 or 1, got %q\n' "$AUTO_TOPOLOGY" >&2
    exit 2
    ;;
esac

TOPOLOGY_MODE="unknown"
RECOMMENDED_TP_SIZE=""
RECOMMENDED_ATTN_DP_SIZE=""
RECOMMENDED_EP_SIZE=""
RECOMMENDED_CUDA_VISIBLE_DEVICES=""
RECOMMENDED_NCCL_P2P_LEVEL=""
RECOMMENDED_ISLAND_SIZE=""
RECOMMENDED_NCCL_IB_DISABLE=""
RECOMMENDED_NCCL_MIN_NCHANNELS=""
RECOMMENDED_NCCL_SHM_DISABLE=""
DETECTED_ISLAND_SIZE=""
DETECTED_NVLINK_CROSS_NUMA=""
DETECTED_NUMA_NODES=""
DETECTED_NUMA_CROSS_PAIR_COUNT=""
DISABLE_CUSTOM_ALL_REDUCE=1
# Capture user-exported NCCL overrides BEFORE any reset, so explicit
# exports are never clobbered by the default initialization below.
USER_NCCL_IB_DISABLE="${NCCL_IB_DISABLE-}"
USER_NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS-}"
USER_NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE-}"
USER_NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL-}"
USER_NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE-}"
USER_NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE-}"
NCCL_P2P_LEVEL=""
NCCL_SHM_DISABLE=""
NCCL_P2P_DISABLE=""
NCCL_CUMEM_ENABLE=""
NCCL_IB_DISABLE="${USER_NCCL_IB_DISABLE:-1}"
NCCL_MIN_NCHANNELS="$USER_NCCL_MIN_NCHANNELS"
NCCL_SHM_DISABLE="$USER_NCCL_SHM_DISABLE"
NCCL_P2P_LEVEL="$USER_NCCL_P2P_LEVEL"
NCCL_P2P_DISABLE="$USER_NCCL_P2P_DISABLE"
NCCL_CUMEM_ENABLE="$USER_NCCL_CUMEM_ENABLE"

if [[ "$AUTO_TOPOLOGY" == "1" ]] \
  && command -v python3 >/dev/null 2>&1 \
  && command -v nvidia-smi >/dev/null 2>&1; then
  TOPOLOGY_JSON=""
  TOPOLOGY_STATUS=0
  set +e
  TOPOLOGY_JSON="$(python3 scripts/preflight_check.py --json 2>/dev/null)"
  TOPOLOGY_STATUS=$?
  set -e

  if [[ -n "$TOPOLOGY_JSON" ]]; then
    TOPOLOGY_FIELDS=""
    if ! TOPOLOGY_FIELDS="$(
      printf '%s' "$TOPOLOGY_JSON" | python3 -c '
import json
import sys

payload = json.load(sys.stdin)
topology = payload.get("topology") or {}
nvidia_smi = topology.get("nvidia_smi") or {}
launch = topology.get("recommended_launch") or {}
gpu_arch = payload.get("gpu_architecture") or {}
sms = [g.get("sm") for g in (gpu_arch.get("gpus") or []) if g.get("sm") is not None]
min_sm = min(sms) if sms else ""


def field(mapping, key):
    value = mapping.get(key)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


print(
    "\t".join(
        [
            field(nvidia_smi, "mode") or "unknown",
            field(launch, "tp_size"),
            field(launch, "attn_dp_size"),
            field(launch, "ep_size"),
            field(launch, "cuda_visible_devices"),
            field(launch, "nccl_p2p_level"),
            field(launch, "nccl_p2p_disable"),
            field(launch, "disable_custom_all_reduce"),
            str(min_sm),
            field(nvidia_smi, "island_size"),
            field(nvidia_smi, "nvlink_cross_numa"),
            ",".join(
                str(node)
                for node in (nvidia_smi.get("numa_nodes") or [])
                if node is not None
            ),
            field(launch, "nccl_ib_disable"),
            field(launch, "nccl_min_nchannels"),
            field(launch, "nccl_shm_disable"),
            str(nvidia_smi.get("numa_cross_pair_count", 0)),
        ]
    )
)
' 2>/dev/null
    )"; then
      TOPOLOGY_FIELDS=""
    fi

    if [[ -n "$TOPOLOGY_FIELDS" ]]; then
      IFS=$'\t' read -r \
        TOPOLOGY_MODE \
        RECOMMENDED_TP_SIZE \
        RECOMMENDED_ATTN_DP_SIZE \
        RECOMMENDED_EP_SIZE \
        RECOMMENDED_CUDA_VISIBLE_DEVICES \
        RECOMMENDED_NCCL_P2P_LEVEL \
        RECOMMENDED_NCCL_P2P_DISABLE \
        RECOMMENDED_DISABLE_CUSTOM_ALL_REDUCE \
        DETECTED_MIN_SM \
        DETECTED_ISLAND_SIZE \
        DETECTED_NVLINK_CROSS_NUMA \
        DETECTED_NUMA_NODES \
        RECOMMENDED_NCCL_IB_DISABLE \
        RECOMMENDED_NCCL_MIN_NCHANNELS \
        RECOMMENDED_NCCL_SHM_DISABLE \
        DETECTED_NUMA_CROSS_PAIR_COUNT <<< "$TOPOLOGY_FIELDS"
    fi
  fi

  if [[ $TOPOLOGY_STATUS -ne 0 && -z "$TOPOLOGY_JSON" ]]; then
    printf 'AUTO_TOPOLOGY: preflight probe failed; using legacy launch defaults\n' >&2
  fi
fi

case "$TOPOLOGY_MODE" in
  pairwise_nvlink|island_nvlink|multi_island_nvlink)
    ISLAND_SIZE="${DETECTED_ISLAND_SIZE:-}"
    if [[ -z "$ISLAND_SIZE" ]]; then
      if [[ "$TOPOLOGY_MODE" == "pairwise_nvlink" ]]; then
        ISLAND_SIZE=2
      else
        ISLAND_SIZE="$TP_SIZE"
      fi
    fi
    if [[ "$TP_SIZE_EXPLICIT" -eq 0 && "$ATTN_DP_SIZE_EXPLICIT" -eq 0 ]] \
      && [[ -n "$RECOMMENDED_TP_SIZE" && -n "$RECOMMENDED_ATTN_DP_SIZE" ]]; then
      TP_SIZE="$RECOMMENDED_TP_SIZE"
      if [[ -z "$PP_SIZE" ]]; then
        ATTN_DP_SIZE="$RECOMMENDED_ATTN_DP_SIZE"
      fi
      if [[ "$EP_SIZE_EXPLICIT" -eq 0 ]]; then
        EP_SIZE="${RECOMMENDED_EP_SIZE:-4}"
      fi
      if [[ "$CUDA_VISIBLE_DEVICES_EXPLICIT" -eq 0 && -n "$RECOMMENDED_CUDA_VISIBLE_DEVICES" ]]; then
        CUDA_VISIBLE_DEVICES="$RECOMMENDED_CUDA_VISIBLE_DEVICES"
      fi
    fi
    if [[ -z "$USER_NCCL_P2P_LEVEL" ]]; then
      NCCL_P2P_LEVEL="${RECOMMENDED_NCCL_P2P_LEVEL:-NVL}"
    fi
    # NVLink hosts keep P2P alive; never override an explicit user export.
    if [[ -z "$USER_NCCL_P2P_DISABLE" ]]; then
      NCCL_P2P_DISABLE=0
    fi
    if (( TP_SIZE <= ISLAND_SIZE )); then
      DISABLE_CUSTOM_ALL_REDUCE=0
    else
      DISABLE_CUSTOM_ALL_REDUCE=1
    fi
    printf 'AUTO_TOPOLOGY: %s NVLink; TP=%s ATTN_DP=%s EP=%s island_size=%s CUDA_VISIBLE_DEVICES=%s NCCL_P2P_LEVEL=%s\n' \
      "$TOPOLOGY_MODE" "$TP_SIZE" "$ATTN_DP_SIZE" "$EP_SIZE" "$ISLAND_SIZE" "$CUDA_VISIBLE_DEVICES" "$NCCL_P2P_LEVEL" >&2
    if [[ -n "$PP_SIZE" ]]; then
      printf 'AUTO_TOPOLOGY: explicit PP_SIZE=%s; keeping ATTN_DP_SIZE=%s (no forced attention DP)\n' "$PP_SIZE" "$ATTN_DP_SIZE" >&2
    fi
    ;;
  full_nvlink)
    if [[ -z "$USER_NCCL_P2P_DISABLE" ]]; then
      NCCL_P2P_DISABLE=0
    fi
    DISABLE_CUSTOM_ALL_REDUCE=0
    printf 'AUTO_TOPOLOGY: full NVLink; custom all-reduce remains enabled\n' >&2
    ;;
  pcie_only)
    if [[ -z "$USER_NCCL_SHM_DISABLE" ]]; then
      NCCL_SHM_DISABLE=0
    fi
    if (( TP_SIZE > 2 )); then
      DISABLE_CUSTOM_ALL_REDUCE=1
    else
      DISABLE_CUSTOM_ALL_REDUCE=0
    fi
    printf 'AUTO_TOPOLOGY: PCIe-only; TP=%s NCCL_SHM_DISABLE=0\n' "$TP_SIZE" >&2
    ;;
  *)
    DISABLE_CUSTOM_ALL_REDUCE=1
    ;;
esac

# Cross-NUMA SYS tuning for single-node multi-GPU hosts; user exports win.
CROSS_NUMA_DETECTED=0
if [[ "$DETECTED_NVLINK_CROSS_NUMA" == "1" ]] \
  || { [[ "$DETECTED_NUMA_CROSS_PAIR_COUNT" =~ ^[0-9]+$ ]] && (( DETECTED_NUMA_CROSS_PAIR_COUNT > 0 )); }; then
  CROSS_NUMA_DETECTED=1
fi
if (( CROSS_NUMA_DETECTED )); then
  if [[ -z "$USER_NCCL_IB_DISABLE" ]]; then
    NCCL_IB_DISABLE="${RECOMMENDED_NCCL_IB_DISABLE:-1}"
  fi
  if [[ -z "$USER_NCCL_MIN_NCHANNELS" ]]; then
    NCCL_MIN_NCHANNELS="${RECOMMENDED_NCCL_MIN_NCHANNELS:-4}"
  fi
  if [[ -z "$USER_NCCL_SHM_DISABLE" ]]; then
    NCCL_SHM_DISABLE="${RECOMMENDED_NCCL_SHM_DISABLE:-0}"
  fi
  if [[ -n "$DETECTED_NUMA_NODES" ]]; then
    printf 'AUTO_TOPOLOGY: cross-NUMA SYS detected (NUMA nodes: %s); consider numactl --cpunodebind/--membind per NVLink island\n' "$DETECTED_NUMA_NODES" >&2
  else
    printf 'AUTO_TOPOLOGY: cross-NUMA SYS detected; NCCL_IB_DISABLE=%s NCCL_MIN_NCHANNELS=%s NCCL_SHM_DISABLE=%s\n' \
      "$NCCL_IB_DISABLE" "$NCCL_MIN_NCHANNELS" "$NCCL_SHM_DISABLE" >&2
  fi
fi

if [[ "$TOPOLOGY_MODE" != "pairwise_nvlink" && "$TOPOLOGY_MODE" != "full_nvlink"   && "$TOPOLOGY_MODE" != "island_nvlink" && "$TOPOLOGY_MODE" != "multi_island_nvlink" ]]   && (( ATTN_DP_SIZE > 1 )); then
  if [[ -z "$USER_NCCL_P2P_DISABLE" ]]; then
    NCCL_P2P_DISABLE=1
  fi
  if [[ -z "$USER_NCCL_CUMEM_ENABLE" ]]; then
    NCCL_CUMEM_ENABLE=0
  fi
  printf 'ATTN_DP_SIZE=%s: setting NCCL_P2P_DISABLE=%s and NCCL_CUMEM_ENABLE=%s
' "$ATTN_DP_SIZE" "$NCCL_P2P_DISABLE" "$NCCL_CUMEM_ENABLE" >&2
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  printf 'MODEL_DIR does not exist: %s\n' "$MODEL_DIR" >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  printf 'docker is required but was not found in PATH\n' >&2
  exit 1
fi

MAMBA_SSM_DTYPE="bfloat16"
EXTRA_SM_ARGS=()
if [[ -n "${DETECTED_MIN_SM:-}" && "$DETECTED_MIN_SM" =~ ^[0-9]+$ ]] && (( DETECTED_MIN_SM < 80 )); then
  EXTRA_SM_ARGS+=(--dtype float16)
  MAMBA_SSM_DTYPE="float16"
  if [[ "$KV_CACHE_DTYPE_EXPLICIT" -eq 0 ]]; then
    KV_CACHE_DTYPE="auto"
  fi
  if [[ "$CUDA_GRAPH_MAX_BS_PREFILL_EXPLICIT" -eq 0 ]]; then
    CUDA_GRAPH_MAX_BS_PREFILL=512
  fi
  printf 'AUTO_ARCH: SM%s (< SM80); forcing --dtype float16, KV_CACHE_DTYPE=%s, MAMBA_SSM_DTYPE=%s, CUDA_GRAPH_MAX_BS_PREFILL=%s\n' \
    "$DETECTED_MIN_SM" "$KV_CACHE_DTYPE" "$MAMBA_SSM_DTYPE" "$CUDA_GRAPH_MAX_BS_PREFILL" >&2
fi

SERVER_ARGS=(
  --model-path /models
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tp "$TP_SIZE"
  --ep "$EP_SIZE"
  --context-length "$CONTEXT_LENGTH"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --max-running-requests "$MAX_RUNNING_REQUESTS"
  --mamba-full-memory-ratio "$MAMBA_FULL_MEMORY_RATIO"
  --cuda-graph-max-bs-prefill "$CUDA_GRAPH_MAX_BS_PREFILL"
  --moe-runner-backend auto
  --moe-a2a-backend none
  --ple-offload-embedding
  --ple-offload-backend pinned
  --attention-backend triton
  --linear-attn-prefill-backend triton
  --linear-attn-decode-backend triton
  --mamba-ssm-dtype "$MAMBA_SSM_DTYPE"
  --trust-remote-code
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --reasoning-parser qwen4
)
if (( ${#EXTRA_SM_ARGS[@]} > 0 )); then
  SERVER_ARGS+=("${EXTRA_SM_ARGS[@]}")
fi

if (( DISABLE_CUSTOM_ALL_REDUCE )); then
  SERVER_ARGS+=(--disable-custom-all-reduce)
fi
if [[ -n "$TOOL_CALL_PARSER" && "$TOOL_CALL_PARSER" != "none" ]]; then
  SERVER_ARGS+=(--tool-call-parser "$TOOL_CALL_PARSER")
fi

if (( PP_SIZE_EXPLICIT )) && [[ "$PP_SIZE_FROM_ARGS" -eq 0 ]]; then
  SERVER_ARGS+=(--pp-size "$PP_SIZE")
fi

if [[ -n "$API_KEY" && "$API_KEY" != "EMPTY" ]]; then
  SERVER_ARGS+=(--api-key "$API_KEY")
fi

if (( ATTN_DP_SIZE > 1 )); then
  SERVER_ARGS+=(--attn-dp-size "$ATTN_DP_SIZE")
fi

if [[ "$ENABLE_HICACHE" == "1" ]]; then
  SERVER_ARGS+=(
    --enable-hierarchical-cache
    --hicache-size "$HICACHE_SIZE"
    --hicache-write-policy "$HICACHE_WRITE_POLICY"
    --hicache-storage-backend file
  )
fi

if [[ "$ENABLE_MTP" == "1" ]]; then
  SERVER_ARGS+=(--speculative-algorithm NEXTN)
  if [[ -n "$MTP_MAX_BS" ]]; then
    SERVER_ARGS+=(--speculative-adaptive-max-bs "$MTP_MAX_BS")
  fi
fi

mkdir -p "$CACHE_DIR"

DOCKER_ARGS=(
  run
  -d
  --name "$CONTAINER_NAME"
  --gpus all
  --ipc=host
  --network=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  --restart=unless-stopped
  -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  -v "${MODEL_DIR}:/models:ro"
  -v "${CACHE_DIR}:/root/.cache"
)

if [[ -n "$NCCL_IB_DISABLE" ]]; then
  export NCCL_IB_DISABLE
  DOCKER_ARGS+=(-e "NCCL_IB_DISABLE=${NCCL_IB_DISABLE}")
fi

if [[ -n "$NCCL_MIN_NCHANNELS" ]]; then
  export NCCL_MIN_NCHANNELS
  DOCKER_ARGS+=(-e "NCCL_MIN_NCHANNELS=${NCCL_MIN_NCHANNELS}")
fi

if [[ -n "$NCCL_P2P_LEVEL" ]]; then
  export NCCL_P2P_LEVEL
  DOCKER_ARGS+=(-e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL}")
fi

if [[ -n "$NCCL_SHM_DISABLE" ]]; then
  export NCCL_SHM_DISABLE
  DOCKER_ARGS+=(-e "NCCL_SHM_DISABLE=${NCCL_SHM_DISABLE}")
fi

if [[ -n "$NCCL_P2P_DISABLE" ]]; then
  export NCCL_P2P_DISABLE
  DOCKER_ARGS+=(-e "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE}")
fi

if [[ -n "$NCCL_CUMEM_ENABLE" ]]; then
  export NCCL_CUMEM_ENABLE
  DOCKER_ARGS+=(-e "NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE}")
fi

if [[ "$ENABLE_HICACHE" == "1" ]]; then
  mkdir -p "$HICACHE_DIR"
  DOCKER_ARGS+=(
    -v "${HICACHE_DIR}:/hicache"
    -e "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/hicache"
  )
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker "${DOCKER_ARGS[@]}" \
  --entrypoint python3 \
  "$IMAGE" \
  -m sglang.launch_server \
  "${SERVER_ARGS[@]}" \
  "$@"
