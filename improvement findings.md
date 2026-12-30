# GPU improvement findings

## Cooperative matrices and feature matchers

The learned matchers already use the shared Vulkan inference layer. Its GEMM and
attention launchers select cooperative-matrix kernels when the device supports
them. The implementation uses `VK_KHR_cooperative_matrix`, rather than separate
NVIDIA WMMA and AMD WMMA code paths, as the portable abstraction for Tensor
Cores, WMMA, and XMX.

### Existing support

- [OpGemm.cpp](src/nn/OpGemm.cpp) selects cooperative GEMM kernels for FP16
  weights, with FP32 accumulation.
- [gemm_coop.slang](src/nn/shaders/gemm_coop.slang) and
  [gemm_coop_fast.slang](src/nn/shaders/gemm_coop_fast.slang) implement
  16x16x16 cooperative matrices, including direct FP16 weight-fragment loads.
- [attention_coop.slang](src/nn/shaders/attention_coop.slang) uses cooperative
  matrices for `Q @ K^T`.
- [attention_coop2.slang](src/nn/shaders/attention_coop2.slang) additionally
  uses cooperative matrices for `P @ V`, but requires
  `VK_NV_cooperative_matrix2` and a 32-lane subgroup.
- [Context.cpp](src/nn/vk/Context.cpp) probes the required FP16/FP32-accumulator
  shape, subgroup scope, FP16 support, memory model, and subgroup-size control.

### Ranked opportunities

1. **FP32-weight GEMMs bypass cooperative matrices.** The cooperative GEMM
   launcher requires `w.dtype == DType::F16`. LightGlue and FlexGlue currently
   load FP32 weights; LoMa enables FP16 weights for its DINOv2 matrices but not
   for its matcher weights. RoMa already has a mixed-precision weight path that
   can serve as a reference. A possible implementation is to query for an FP32
   cooperative-matrix shape first, or provide an explicit FP16-weight path with
   FP32 accumulation. FP32 should remain the default until numerical parity and
   performance are validated. The current launcher also excludes `N < 128`;
   benchmark that restriction for large-row-count layers, but keep tiny `N=1`
   and `N=2` layers on the thin kernel.

2. **Activation-by-activation GEMMs bypass cooperative matrices.**
   `matmul_nt` forwards both operands to the same launcher, and cooperative
   selection requires the second operand to be FP16. This affects LightGlue's
   final similarity matrix, LoMa's final similarity matrix, FlexGlue's search
   logits, and RoMa's score and basis products. A generic cooperative path could
   stage the second operand as FP16 with FP32 accumulation, or use an FP32
   cooperative shape if supported. Profile these before prioritizing them;
   RoMa's dense-correspondence precision requirements need particular care.

3. **KHR-only attention still has a scalar `P @ V`.** The KHR attention kernel
   uses tensor cores for `Q @ K^T`, but not for `P @ V`. A KHR-only implementation
   would need another way to handle per-row online-softmax rescaling of the
   output accumulator. This is a benchmark-driven experiment, not a drop-in
   replacement, because shared-memory staging can add barriers and traffic.

4. **The brute-force uint8 matcher already uses the appropriate primitive.**
   [bruteforce.slang](src/sfm/shaders/match/bruteforce.slang) uses packed uint8
   DP4A through `dot4add_u8packed`, precomputes descriptor norms, tiles train
   descriptors through shared memory, and computes row and column reductions
   together. Its comments report that it became L2-bandwidth-bound after DP4A.
   Do not replace DP4A with cooperative matrices by default. A uint8
   cooperative-matrix prototype is only worthwhile if the device advertises a
   suitable uint8 shape and Slang lowers it correctly, and it must preserve exact
   integer distances, tie-breaking, ratio tests, and cross-check behavior.
   Register blocking or memory-layout work is a better first experiment.

The other Vulkan training, rasterization, sorting, and meshing shaders are
mostly elementwise operations, reductions, and small fixed-size matrix
operations. The SfM BA Cholesky/CG code is matrix-free or uses small dense
blocks, so they are not natural first targets for WMMA.

### Validation for a future implementation

Build with `bash build_develop.bash -DSS_BACKEND=vulkan`, run
`nn_ops_test --bench`, and run the relevant ALIKED, LoMa, FlexGlue, RoMa, and SfM
matcher tests. Use `SS_VK_VALIDATION=1` for pipeline validation. Compare wall
time, peak RAM/VRAM, and match/output quality on a representative workload.

## Wave size on RDNA

Vulkan does not require a slangc wave-size compilation flag. The mechanism is
`VK_EXT_subgroup_size_control` at device creation and
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT.requiredSubgroupSize`
at pipeline creation. Setting the required size to 32 requests wave32 where the
driver supports the requested width.

All three Vulkan runtimes now honor `SS_VK_SUBGROUP` through the shared parser
in `src/core/VulkanSubgroup.h`. The training backend applies it through
`subgroup_force`; inference applies it to `preferredSubgroupSize`; SfM applies
it to every pipeline instead of its per-entry table. Without an override, the
training backend still deliberately chooses wave64 for `kWave64Entries` and wave32
for the others, inference still chooses its widest supported size capped at 64,
and SfM still uses its tuned per-entry table.

Invalid, malformed, overflowing, or unsupported values now produce an error
instead of being silently clamped. A device without `VK_EXT_subgroup_size_control`
cannot be forced to a different width. The inference runtime also enables the
required subgroup-size-control features when they are available, and the SfM
runtime accepts a requested width that matches a device's single supported width.
Required subgroup sizes and full-subgroup pipeline support are probed separately.

The training pipeline's subgroup selection is keyed by the full entry name, so
its wave64 list matches the names emitted by `spirv_tool`. A global wave32 policy
should still account for kernels that intentionally use wave64 and for
`REQUIRE_FULL_SUBGROUPS`; workgroup X dimensions must be multiples of the pinned
width where that flag is used.

Validation performed on the local RADV device:

- `vk_pipeline_smoke` reports `requested subgroup 32, observed 32` with
  `SS_VK_SUBGROUP=32` and `requested subgroup 64, observed 64` with 64.
- `vulkan_subgroup_test` passes for unset, valid, malformed, and overflowing values.
- `sfm_sift_test` passes at wave32.
- The Vulkan build succeeds.
- `nn_ops_test` has five numerical failures at wave32, wave64, and the default;
  the failure lists are identical, so they are pre-existing on this driver rather
  than introduced by the override.
