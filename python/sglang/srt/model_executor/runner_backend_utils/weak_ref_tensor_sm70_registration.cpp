// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Tsukinokan Studio (https://tsukinokan-sglang.tsukinokan.com/)
// Author: Tsukinokan <213638032+Tsukinokan@users.noreply.github.com>
// Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE at repo root).
// This notice covers the SM70 registration wrapper only.
#include <ATen/ATen.h>
#include <ATen/Tensor.h>
#include <torch/library.h>

// Original implementation, compiled from
// python/sglang/kernels/aot/csrc/memory/weak_ref_tensor.cpp in the same
// torch.utils.cpp_extension.load() call. Declared here so this translation
// unit can register it without duplicating the from_blob body.
at::Tensor weak_ref_tensor(const at::Tensor& tensor);

// Register the unmodified implementation under a separate namespace and op
// name. This avoids colliding with sgl_kernel::weak_ref_tensor when the
// installed sgl_kernel extension imports but does not register that op.
TORCH_LIBRARY_FRAGMENT(tsukinokan_sm70, m) {
  m.def("weak_ref_tensor_sm70(Tensor tensor) -> Tensor");
  m.impl("weak_ref_tensor_sm70", c10::kCUDA, &weak_ref_tensor);
}
