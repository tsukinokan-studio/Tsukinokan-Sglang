"""Check fork-specific source notices and the contents of release wheels."""

import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


# These files retain their upstream notices. Only the operator changes are ours.
MODIFIED_OPERATORS = {
    "kernels/ops/activation/activation.py",
    "kernels/ops/attention/extend_attention.py",
    "kernels/ops/attention/fla/chunk.py",
    "kernels/ops/attention/fla/chunk_intra.py",
    "kernels/ops/attention/fla/chunk_o.py",
    "kernels/ops/elementwise/hc_combine.py",
    "kernels/ops/elementwise/hc_combine_decode.py",
    "kernels/ops/layernorm/grouped_gemma_rmsnorm.py",
    "kernels/ops/moe/fused_moe_triton_kernels.py",
    "kernels/ops/quantization/gptq_triton.py",
    "kernels/ops/sampling/renorm.py",
    "kernels/ops/speculative/sampling.py",
    "srt/distributed/device_communicators/custom_all_reduce.py",
    "srt/layers/activation.py",
    "srt/layers/attention/linear/gdn_backend.py",
    "srt/layers/attention/qsa/kernel.py",
    "srt/layers/attention/qsa/mqa.py",
    "srt/layers/attention/qsa/sparse_attn.py",
    "srt/layers/attention/qwen_sparse_attn_backend.py",
    "srt/layers/attention/triton_backend.py",
    "srt/layers/layernorm.py",
    "srt/layers/moe/moe_runner/triton_utils/fused_moe.py",
    "srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py",
    "srt/layers/moe/topk.py",
    "srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py",
    "srt/layers/quantization/fp8.py",
    "srt/layers/quantization/modelopt_quant.py",
    "srt/layers/rotary_embedding/base.py",
    "srt/mem_cache/memory_pool_host.py",
    "srt/model_executor/runner_backend_utils/weak_ref_tensor.py",
    "srt/models/gemma4_causal.py",
    "srt/models/qwen3_next.py",
    "srt/models/qwen4_exp.py",
}
SOURCE_SUFFIXES = {".py", ".cu", ".cpp", ".cc", ".cuh", ".h", ".hpp"}


def check_source_notices() -> None:
    source = ROOT / "python/sglang"
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."],
        cwd=source,
    ).decode().split("\0")
    for filename in files:
        path = source / filename
        if path.suffix not in SOURCE_SUFFIXES:
            continue
        if filename in MODIFIED_OPERATORS:
            required = ("Tsukinokan Studio for operator modifications.",)
        elif path.name.startswith(("tsuki", "sm70_", "triton_sm70_")) or filename == (
            "srt/model_executor/runner_backend_utils/weak_ref_tensor_sm70_registration.cpp"
        ):
            required = ("SPDX-License-Identifier: Apache-2.0", "Tsukinokan Studio")
            if "sm70" in path.stem:
                required += ("Author: Tsukinokan", "LICENSE and NOTICE")
        else:
            continue
        with path.open(encoding="utf-8-sig") as src:
            header = src.read(2048)
        if not all(item in header for item in required) or not any(
            "Copyright" in line and "Tsukinokan Studio" in line
            for line in header.splitlines()
        ):
            raise SystemExit(f"Check attribution and license in {filename}")


def check() -> None:
    check_source_notices()

    for name in ("LICENSE", "NOTICE"):
        expected = (ROOT / name).read_text(encoding="utf-8")
        if (ROOT / "python" / name).read_text(encoding="utf-8") != expected:
            raise SystemExit(f"Synchronize python/{name} with {name}")
        for wheel in sys.argv[1:]:
            with ZipFile(wheel) as archive:
                if not any(
                    entry.endswith(
                        (f".dist-info/licenses/{name}", f".dist-info/{name}")
                    )
                    and archive.read(entry).decode().splitlines()
                    == expected.splitlines()
                    for entry in archive.namelist()
                ):
                    raise SystemExit(f"Missing or outdated {name} in {wheel}")


if __name__ == "__main__":
    check()
