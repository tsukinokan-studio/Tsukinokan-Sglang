# Copyright (c) 2026 Tsukinokan Studio for operator modifications.
# https://tsukinokan-sglang.tsukinokan.com/
from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import is_cuda, is_hip, is_mlu, is_musa, is_xpu

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_musa = is_musa()
_is_mlu = is_mlu()

if _is_cuda or _is_hip or _is_xpu or _is_musa:
    from sglang.kernels.ops.moe import moe_align_block_size as sgl_moe_align_block_size

if _is_cuda:
    from sglang.kernels.ops.moe.moe_align import (
        moe_align_single_cta,
        select_single_cta_threads,
    )
    from sglang.kernels.ops.moe.moe_align_small_numel import (
        SMALL_NUMEL_LIMIT,
        moe_align_small_numel,
    )

if _is_mlu:
    from sglang.kernels.ops.moe.moe_align_mlu import moe_align_block_size_mlu

# The default CUDA kernel scans its buckets with one block of 1024 threads; the JIT
# kernel handles up to 8192 buckets.
_CUDA_DEFAULT_MAX_BUCKETS = 1024
MOE_ALIGN_MAX_BUCKETS = 8192


def _is_pre_sm75_cuda() -> bool:
    """Whether the local GPU is CUDA with compute capability below SM 7.5.

    The AOT ``sgl_kernel.moe_align_block_size`` binary ships no SM70 image and
    its launch errors are not checked with ``cudaGetLastError()``, so on
    pre-SM75 devices (e.g. Tesla V100) the call silently fails and leaves the
    output buffers uninitialized. The CUDA C++ JIT backend cannot help either:
    CUDA 13's nvcc removed sm_70 support. Such devices must use the
    pure-PyTorch equivalent below.
    """
    from sglang.kernels.arch import current_arch

    cuda_arch = current_arch().cuda
    return cuda_arch is not None and not cuda_arch.is_sm_at_least(7, 5)


@triton.jit
def _tsuki_sm70_moe_align_count_kernel(
    topk_ids_ptr,
    counts_ptr,
    numel,
    num_buckets,
    IGNORE_INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, numel, stride):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        if IGNORE_INVALID:
            eid = tl.maximum(eid, -1)
        bucket = eid + 1
        valid = mask & (bucket >= 0) & (bucket < num_buckets)
        tl.atomic_add(counts_ptr + bucket, 1, mask=valid)


@triton.jit
def _tsuki_sm70_moe_align_prefix_blocks_kernel(
    counts_ptr,
    cumsum_ptr,
    cursors_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    num_buckets,
    max_blocks,
    block_size,
    IGNORE_INVALID: tl.constexpr,
    WRITE_INACTIVE: tl.constexpr,
    PAD_EXPERT_IDS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    mask = offs < num_buckets
    cnt = tl.load(counts_ptr + offs, mask=mask, other=0)
    padded = ((cnt + block_size - 1) // block_size) * block_size
    if IGNORE_INVALID:
        padded = tl.where(offs == 0, 0, padded)
    inclusive = tl.cumsum(padded, axis=0)
    starts = inclusive - padded
    tl.store(cumsum_ptr + offs, starts, mask=mask)
    tl.store(cursors_ptr + offs, starts, mask=mask)

    # Extract total from last valid lane.
    is_last = offs == (num_buckets - 1)
    total = tl.sum(tl.where(is_last, inclusive, 0), axis=0)
    if tl.program_id(0) == 0:
        tl.store(cumsum_ptr + num_buckets, total)
        tl.store(num_tokens_post_pad_ptr + 0, total)
        if WRITE_INACTIVE:
            inactive_cnt = tl.sum(tl.where(offs == 0, padded, 0), axis=0)
            tl.store(num_tokens_post_pad_ptr + 1, inactive_cnt // block_size)

    # Fill expert_ids for each block belonging to bucket offs.
    b_start = starts // block_size
    b_count = padded // block_size
    for i in range(0, tl.max(b_count, axis=0)):
        active = mask & (i < b_count)
        tl.store(expert_ids_ptr + b_start + i, offs - 1, mask=active)

    if PAD_EXPERT_IDS:
        total_blocks = total // block_size
        for base in range(total_blocks, max_blocks, BLOCK_B):
            bo = base + offs
            tl.store(expert_ids_ptr + bo, -1, mask=bo < max_blocks)


@triton.jit
def _tsuki_sm70_moe_align_scatter_kernel(
    topk_ids_ptr,
    cursors_ptr,
    sorted_ids_ptr,
    numel,
    num_buckets,
    IGNORE_INVALID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, numel, stride):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        if IGNORE_INVALID:
            eid = tl.maximum(eid, -1)
        bucket = eid + 1
        valid = mask & (bucket >= 0) & (bucket < num_buckets)
        if IGNORE_INVALID:
            valid = valid & (bucket != 0)
        pos = tl.atomic_add(cursors_ptr + bucket, 1, mask=valid)
        tl.store(sorted_ids_ptr + pos, offs.to(tl.int32), mask=valid)


def _moe_align_block_size_pre_sm75(
    topk_ids: torch.Tensor,
    num_buckets: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
    *,
    ignore_invalid_expert: bool = False,
    write_inactive_prefix_count: bool = False,
    pad_expert_ids: bool = False,
) -> None:
    """SM70/pre-SM75 ``moe_align_block_size`` using CUDA-graph-safe Triton kernels.

    Falls back to pure PyTorch on CPU or when ``num_buckets > 4096``.
    Matches the "+1 offset" bucket contract without ``torch.argsort`` or
    ``searchsorted`` host/device stalls.
    """
    device = topk_ids.device
    fill_value = topk_ids.numel()
    flat = topk_ids.reshape(-1).contiguous()
    numel = flat.numel()

    if topk_ids.is_cuda and num_buckets <= 4096:
        counts = torch.zeros(num_buckets, dtype=torch.int32, device=device)
        cursors = torch.empty(num_buckets, dtype=torch.int32, device=device)
        sorted_ids.fill_(fill_value)
        if numel > 0:
            n_grid = min(triton.cdiv(numel, 512), 64)
            _tsuki_sm70_moe_align_count_kernel[(n_grid,)](
                flat,
                counts,
                numel,
                num_buckets,
                IGNORE_INVALID=ignore_invalid_expert,
                BLOCK=512,
                num_warps=4,
            )
        block_b = max(32, triton.next_power_of_2(num_buckets))
        _tsuki_sm70_moe_align_prefix_blocks_kernel[(1,)](
            counts,
            cumsum_buffer,
            cursors,
            expert_ids,
            num_tokens_post_pad,
            num_buckets,
            expert_ids.numel(),
            block_size,
            IGNORE_INVALID=ignore_invalid_expert,
            WRITE_INACTIVE=write_inactive_prefix_count,
            PAD_EXPERT_IDS=pad_expert_ids,
            BLOCK_B=block_b,
            num_warps=4 if block_b <= 512 else 8,
        )
        if numel > 0:
            n_grid = min(triton.cdiv(numel, 512), 64)
            _tsuki_sm70_moe_align_scatter_kernel[(n_grid,)](
                flat,
                cursors,
                sorted_ids,
                numel,
                num_buckets,
                IGNORE_INVALID=ignore_invalid_expert,
                BLOCK=512,
                num_warps=4,
            )
        return

    if ignore_invalid_expert:
        # Keep original route indices and avoid a dynamic-size CUDA nonzero.
        flat = flat.clamp_min(-1)

    buckets = flat.to(torch.int64) + 1 if numel else torch.empty(
        0, dtype=torch.int64, device=device
    )
    counts = torch.zeros(num_buckets, dtype=torch.int32, device=device)
    if numel:
        counts.scatter_add_(0, buckets, torch.ones_like(buckets, dtype=torch.int32))

    padded = ((counts + (block_size - 1)) // block_size) * block_size
    if ignore_invalid_expert:
        # Keep counts[0] for intra-bucket ranks, but publish no inactive blocks.
        padded[0] = 0
    starts = torch.zeros(num_buckets + 1, dtype=torch.int32, device=device)
    torch.cumsum(padded, 0, out=starts[1:])
    total = starts[num_buckets]

    # Publish the padded totals and the exclusive bucket starts.
    cumsum_buffer[: num_buckets + 1] = starts
    num_tokens_post_pad[0] = total
    if write_inactive_prefix_count:
        num_tokens_post_pad[1] = padded[0] // block_size

    # Per-block expert id: binary-search each block's start offset in `starts`.
    max_blocks = expert_ids.numel()
    block_starts = torch.arange(max_blocks, device=device, dtype=torch.int32)
    block_starts = block_starts * block_size
    used = block_starts < total
    bucket_of_block = torch.searchsorted(starts, block_starts, right=True) - 1
    if pad_expert_ids:
        expert_ids.copy_(
            torch.where(used, bucket_of_block - 1, torch.full_like(bucket_of_block, -1))
        )
    else:
        expert_ids.copy_(torch.where(used, bucket_of_block - 1, expert_ids))

    sorted_ids.fill_(fill_value)
    if numel:
        order = torch.argsort(buckets, stable=True)
        sorted_buckets = buckets[order]
        # Rank of each sorted element within its own bucket: its hole-free
        # stream position minus the bucket's first position.
        exclusive_counts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(numel, device=device, dtype=torch.int64) - (
            exclusive_counts[sorted_buckets]
        )
        pos = starts[sorted_buckets] + rank
        if ignore_invalid_expert:
            # Each ignored route reserves at least one slot in the original
            # capacity. Write sentinels there, outside the published blocks.
            inactive = sorted_buckets == 0
            pos = torch.where(inactive, total + rank, pos)
            order = torch.where(inactive, fill_value, order)
        sorted_ids[pos] = order.to(torch.int32)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
    *,
    return_inactive_prefix_count: bool = False,
    pad_expert_ids: bool = False,
    allow_single_cta: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Parameters:
    - topk_ids: A tensor of shape [total_tokens, top_k] representing the
        top-k expert indices for each token.
    - block_size: The block size used in block matrix multiplication.
    - num_experts: The total number of experts.

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size. Opting into ``return_inactive_prefix_count``
        returns int32 ``[padded_tokens, inactive_blocks]`` from a supporting local
        producer; the second word counts negative physical blocks, not tokens.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.
    """
    if pad_expert_ids and (not _is_cuda or ignore_invalid_expert):
        raise ValueError(
            "Padding expert IDs requires CUDA and the invalid-expert bucket"
        )

    if return_inactive_prefix_count:
        if not _is_cuda or ignore_invalid_expert or num_experts > 8191:
            raise ValueError(
                "Inactive-prefix counts require CUDA alignment with at most 8191 experts and the +1 bucket convention"
            )

    pre_sm75 = _is_cuda and _is_pre_sm75_cuda()
    # ===== TO BE REFACTORED ====
    use_lora_jit = False
    if (
        _SGLANG_EXPERIMENTAL_LORA_OPTI
        and not pre_sm75
        and not pad_expert_ids
        and not ignore_invalid_expert
    ):
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_lora_jit = lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()
        if use_lora_jit and num_experts <= 8191 and allow_single_cta:
            from sglang.kernels.ops.lora.moe.virtual_experts import (
                _align_block_size_jit,
            )

            return _align_block_size_jit(
                topk_ids,
                block_size,
                num_experts,
                return_inactive_prefix_count=return_inactive_prefix_count,
                map_invalid_experts_to_sentinel=False,
            )
    # ===== END TO BE REFACTORED ====

    if _is_mlu:
        return moe_align_block_size_mlu(
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            ignore_invalid_expert=ignore_invalid_expert,
        )

    if topk_ids.numel() < num_experts + 1:
        max_num_tokens_padded = topk_ids.numel() * block_size
    else:
        max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)
    # Keep the output capacity aligned for vector stores.
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty(
        (2 if return_inactive_prefix_count else 1,),
        dtype=torch.int32,
        device=topk_ids.device,
    )

    pairwise_available = _is_cuda and not (ignore_invalid_expert or pad_expert_ids)
    if _is_cuda and allow_single_cta and not pre_sm75:
        threads = select_single_cta_threads(
            topk_ids.numel(),
            num_experts + 1,
            device_index=topk_ids.get_device(),
            sorted_ids_to_pad=max_num_tokens_padded,
            pairwise_available=pairwise_available,
        )
        if threads is not None:
            moe_align_single_cta(
                topk_ids,
                num_experts + 1,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                pad_sorted_token_ids=True,
                write_inactive_prefix_count=return_inactive_prefix_count,
                pad_expert_ids=pad_expert_ids,
                ignore_invalid_expert=ignore_invalid_expert,
                cta_threads=threads,
            )
            return sorted_ids, expert_ids, num_tokens_post_pad
    if pairwise_available and topk_ids.numel() <= SMALL_NUMEL_LIMIT:
        moe_align_small_numel(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            write_inactive_prefix_count=return_inactive_prefix_count,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad

    # ===== TO BE REFACTORED ====
    # The AOT sgl_kernel binary has no SM70 image and does not check launch
    # errors, and the CUDA C++ JIT backend cannot target SM70 with CUDA 13's
    # nvcc. Route pre-SM75 devices to the pure-PyTorch equivalent; the Triton
    # small-numel path above already handled its own corner cases.
    if pre_sm75:
        cumsum_buffer = torch.empty(
            (num_experts + 2,), dtype=torch.int32, device=topk_ids.device
        )
        _moe_align_block_size_pre_sm75(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            ignore_invalid_expert=ignore_invalid_expert,
            write_inactive_prefix_count=return_inactive_prefix_count,
            pad_expert_ids=pad_expert_ids,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad

    small_batch_no_cumsum = topk_ids.numel() < 1024 and num_experts + 1 <= 64
    use_jit_align = _is_cuda or use_lora_jit
    cumsum_buffer = (
        None
        if use_jit_align and small_batch_no_cumsum
        else torch.empty((num_experts + 2,), dtype=torch.int32, device=topk_ids.device)
    )
    if use_jit_align:
        from sglang.kernels.ops.moe.moe_align import (
            moe_align_block_size as jit_moe_align_block_size,
        )

        jit_moe_align_block_size(
            topk_ids.contiguous(),
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            write_inactive_prefix_count=return_inactive_prefix_count,
            pad_expert_ids=pad_expert_ids,
            ignore_invalid_expert=ignore_invalid_expert,
            # Skip single-CTA when disallowed or when buckets exceed one CTA.
            try_single_cta=(
                allow_single_cta and num_experts + 1 <= _CUDA_DEFAULT_MAX_BUCKETS
            ),
        )
    # ===== END TO BE REFACTORED ====
    else:
        sgl_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            ignore_invalid_expert,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad
