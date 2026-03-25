<!--
SPDX-FileCopyrightText: Copyright 2026 Fujitsu Limited

SPDX-License-Identifier: Apache-2.0
-->

# SVE-accelerated FBCSR SpMV (OpenMP backend)

This document describes the Arm SVE code path in the OpenMP `Fbcsr`
(fixed-block compressed sparse row) kernels in
[`fbcsr_kernels.cpp`](fbcsr_kernels.cpp).

> **Status: experimental.** The SVE path is opt-in through an environment
> variable, covers one configuration (FP32 values, 4×4 blocks, `spmv` only), and
> reads block values in a different order than the other kernels in the same
> file. See [Limitations](#limitations).

## What the kernel does

`fbcsr::spmv` computes

```
C = A · B
```

- `A` is a `matrix::Fbcsr<ValueType, IndexType>` with block size `bs`.
- `B` and `C` are `matrix::Dense<ValueType>` with `nvecs` columns, the
  right-hand sides (RHS).

The function contains two code paths:

- **SVE path:** an Arm SVE implementation specialized for `float` values and
  4×4 blocks. It vectorizes across the RHS columns.
- **Generic path:** a scalar implementation for all other cases.

The selection happens per call inside the existing OpenMP kernel. No new types,
executors or public interfaces are added. `Fbcsr::apply(b, x)` on an
`OmpExecutor` reaches this kernel as usual.

## Integration with the OpenMP backend

- The kernel is defined in namespace `gko::kernels::omp::fbcsr` with the
  existing `spmv` signature
  (`std::shared_ptr<const OmpExecutor>`, `const Fbcsr*`, `const Dense*`,
  `Dense*`).
- It is instantiated for all value and index types through
  `GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_FBCSR_SPMV_KERNEL)`.
  The SVE path is compiled into the `float` instantiations only, for both index
  types.
- Block rows are distributed over OpenMP threads with
  `#pragma omp parallel for schedule(static)`. Each block row, and therefore each
  group of `bs` output rows, is written by exactly one thread.
- The SVE path is **only** in `spmv`. `advanced_spmv`
  (`C = alpha · A · B + beta · C`) and all other kernels in the file are
  unchanged and have no SVE code.

## Requirements visible in the source

| Requirement | Mechanism in the source |
|-------------|-------------------------|
| SVE enabled at compile time | Code is guarded by `#if defined(__ARM_FEATURE_SVE)`, and `<arm_sve.h>` is included only then. The compiler defines this macro when SVE is enabled through its target flags. |
| `float` values | `if constexpr (is_float)` with `std::is_same<ValueType, float>` |
| Block size 4 | run-time check `bs == 4` on `a->get_block_size()` |
| Opt-in at run time | environment variable `GKO_USE_SVE`, read with `std::getenv` and accepted if `std::atoi` returns non-zero |

If any condition is not met, the generic path runs.

Further details:

- `GKO_USE_SVE` is read once at the start of every `spmv` call, outside the
  parallel region, so its value can change between calls.
- In an SVE-enabled build, `svcntw()` is called at the start of every `spmv`
  call regardless of `GKO_USE_SVE`. Such a build therefore needs a CPU that
  implements SVE.
- Only base SVE intrinsics are used. Nothing in the file requires SVE2 or
  other extensions.

## Data layout

| Array | Accessor | Content |
|-------|----------|---------|
| `row_ptrs` | `a->get_const_row_ptrs()` | per block row, the range of stored blocks |
| `col_idxs` | `a->get_const_col_idxs()` | block-column index of each stored block |
| values | `a->get_const_values()` | `bs * bs` values per stored block, stored block after block |
| `B` | `b->get_const_values()`, `b->get_stride()` | row `k` holds the `nvecs` RHS values for column `k` of `A` |
| `C` | `c->get_values()`, `c->get_stride()` | row `i` receives the `nvecs` results for row `i` of `A` |

For stored block `inz` with block column `j`, the kernel uses rows
`j * bs ... j * bs + bs - 1` of `B` and rows `ibrow * bs ... ibrow * bs + bs - 1`
of `C`.

**Block value order in `spmv`:** both the SVE path and the generic path read
element `(r, c)` of a stored block as `values[inz * bs * bs + r * bs + c]`, that
is, **row-major within each block**. See [Limitations](#limitations).

## SVE path

`VL = svcntw()` is the number of 32-bit lanes in an SVE vector. It is read at
run time, so the code does not depend on a particular vector length. For each
block row, the RHS columns are processed in panels of `VL` columns.

### Main loop: 2×VL RHS blocking

While `rhs + VL < nvecs`, two adjacent panels are processed together:
`[rhs, rhs + VL)` and `[rhs + VL, rhs + 2·VL)`.

1. Two predicates, `svwhilelt_b32(rhs, nvecs)` and
   `svwhilelt_b32(rhs + VL, nvecs)`, mask the lanes beyond `nvecs`.
2. Eight accumulators (`svfloat32_t`), one per output row (4) and panel (2), are
   zero-initialized with `svdup_f32(0.f)`.
3. For each stored block in the block row:
   - The four corresponding rows of `B` are loaded for both panels with `svld1`,
     which makes 8 predicated loads.
   - Each of the 16 block values is applied to the loaded vectors with
     `svmla_n_f32_x` (fused multiply-add of a vector and a scalar), for both
     panels.
   - Every block value loaded from memory is therefore used for `2·VL` RHS
     columns before the kernel moves to the next stored block.
4. The accumulators are written to the four rows of `C` with predicated
   `svst1` stores.

### Cleanup loop

The remaining columns are processed one panel of up to `VL` columns at a time.
The kernel uses one predicate and four accumulators, with the same load, FMA and
store sequence.

### Output semantics

Accumulators start at zero and are stored, not added, into `C`. This matches
`C = A · B`. A block row without stored blocks writes zeros. After the SVE path
finishes a block row, the loop `continue`s, so the generic path is skipped for
that row.

### Intrinsics used

| Intrinsic | Use |
|-----------|-----|
| `svcntw` | vector length in 32-bit lanes |
| `svwhilelt_b32` | predicates for the active RHS columns of a panel |
| `svdup_f32` | zero-initialize accumulators |
| `svld1` | predicated load of RHS values from a row of `B` |
| `svmla_n_f32_x` | `acc += vector · scalar` |
| `svst1` | predicated store of results to a row of `C` |

## Generic path

Used for non-`float` value types, block sizes other than 4, builds without SVE,
or when `GKO_USE_SVE` is not enabled. For each block row it:

1. sets the `bs` output rows of `C` to zero, and
2. for each stored block and each RHS column, accumulates the block's
   contribution with scalar loops, for any block size.

## Supported paths

| Value type | Block size | Kernel | Path |
|------------|------------|--------|------|
| `float` | 4 | `spmv` | SVE (if compiled with SVE and `GKO_USE_SVE` is non-zero) |
| `float` | other | `spmv` | generic |
| all other instantiated value types | any | `spmv` | generic |
| any | any | `advanced_spmv` | unchanged, no SVE path |

The file contains no INT8 or other quantized FBCSR kernel.

## Performance-relevant properties

These follow from the structure of the code. No measurements are given here.

- **Batched RHS:** vectorization is across the `nvecs` RHS columns. The 2×VL
  main loop runs only when `nvecs > VL`. With a single RHS (`nvecs == 1`), each
  vector operation has only one active lane.
- **Block granularity:** work is proportional to the number of stored blocks.
  Each stored block is processed as a full 4×4 dense block.
- **Static scheduling:** block rows are split evenly by count across threads.
  This does not account for different numbers of stored blocks per block row.
- **Numerics:** the SVE path uses fused multiply-adds and a different
  accumulation order than the generic path. FP32 results can therefore differ
  in rounding.

## Limitations

1. **Block value order differs within the file.** `spmv` reads block values
   row-major in both paths, as described above. The other kernels in
   `fbcsr_kernels.cpp`, including `advanced_spmv`, `fill_in_dense`,
   `convert_to_csr`, the transpose kernels and `extract_diagonal`, access block
   values through `acc::block_col_major`, that is, column-major within each
   block. As a result:
   - `spmv` and `advanced_spmv` interpret the same `Fbcsr` matrix differently
     unless its blocks are symmetric.
   - A matrix whose blocks follow the column-major convention used by the other
     kernels is multiplied with each block transposed by `spmv`.

   Bringing `spmv` in line with the rest of the file requires reading the block
   values column-major in both the SVE path and the generic path.
2. **Single specialization:** only `float` values with block size 4 in `spmv`
   use SVE.
3. **Selection by environment variable:** the path is enabled only through
   `GKO_USE_SVE`. It is not configurable through an executor or matrix
   parameter.
4. **SVE-enabled builds require SVE hardware**, because `svcntw()` is executed
   on every `spmv` call.
5. **Experimental:** the selection mechanism and behavior may change.

## Development notes

- Keep the SVE path and the generic path consistent in how they index block
  values. Compare both against the `advanced_spmv` and Reference results for
  non-symmetric blocks.
- Cover `nvecs` values below, equal to and above `VL` and `2·VL`, so that the
  main loop, the cleanup loop and partial predicates are all exercised. Run them
  once with `GKO_USE_SVE` set and once without.
- Derive all panel sizes from `svcntw()` and use predicates for tails. Never
  hard-code a vector width.
- Keep SVE code inside `#if defined(__ARM_FEATURE_SVE)` so that non-SVE builds
  are unaffected.
