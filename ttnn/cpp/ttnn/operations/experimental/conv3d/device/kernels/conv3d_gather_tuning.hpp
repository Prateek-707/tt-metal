// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

// Shared between conv3d_program_factory (host) and reader_vol2col (kernel) so the
// trid-ring cutoffs stay in one place.
//
// Two cooperating gates select whether gather_rows_to_shard runs the trid ring:
//
//   1. Host per-shape classifier (program_factory): if the shape is compute-bound,
//      `gather_trids` is set to 0 and all ring code is constexpr-elided in the
//      kernel.  See conv3d_program_factory.cpp.
//
//   2. Kernel per-call fast-path (reader_vol2col): even when the host enables the
//      ring, an individual gather call with too few reads to fill at least two ring
//      cycles takes the issue-all + single-trailing-barrier path.  Threshold is
//      `2 * kGatherTridDepth` reads (i.e., kGatherInnerBurstCutoff drives the host
//      gate, the per-call burst guard is one-extra ring cycle).
namespace conv3d_gather_tuning {

// Trid ring depth when the ring is engaged (number of in-flight reads).
inline constexpr uint32_t kGatherTridDepth = 8;

// Host gate: minimum bytes per matmul tile op (T_shard * H_shard * W_shard *
// C_in_block_bytes / matmul_tiles).  Below this the kernel is compute-bound and
// the ring overhead exceeds the reader gain.
inline constexpr uint64_t kGatherIntensityCutoffBytes = 128;

// Host gate: minimum reads per inner gather (T_shard * W_shard).  Below this each
// ring iteration trips a barrier-on-(i-N) before earlier reads have had time to
// drain, so the ring is pure overhead.
inline constexpr uint32_t kGatherInnerBurstCutoff = kGatherTridDepth;

}  // namespace conv3d_gather_tuning
