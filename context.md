# Working Context

## Current Branch
`mvasilijevic/chaining_k_v_pr`

## Recent Commits
- fe032b209fe - Fix sem initialization
- aa190b00785 - Address PR comment
- 64092d26a2f - Gate batch chain resources behind NHK == 1 and add ChainConfig struct
- 4af79d8abd7 - Add missing flush
- f540ec2b973 - Fix hang for straddle + padded iterations

## Modified Files
- `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py`

## Untracked Files
- `analyze_sdpa_diffs.py`
- `sdpa-context.md`
- `sdpa_determinism_debug/`

## Session Notes

### Analyzed Test
`test_mla_sdpa[blackhole-balanced-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8]`

> **Code ref**: `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py:531` (`def test_mla_sdpa`)

### Key Parameters
- **Mesh**: 4x2 (8 devices), rp_axis=0, up_axis=1
- **Batch**: 1
- **Q/V heads**: 64 (scaled from 128 for 4x2 mesh)
- **K heads**: 1 (MLA-style single K head for all Q heads)
- **Sequence**: 16384 (scaled from 128k for 4x2 mesh)
- **Head dims**: Q/K=576, V=128
- **Dtypes**: Q=bf16, K/V=bf8

> **Code ref**: `test_ring_joint_mla.py:477-529` (pytest.mark.parametrize decorators)

### Tensor Shapes Entering Compute (per device)
| Tensor | Shape | Notes |
|--------|-------|-------|
| tt_Q | (1, 32, 4096, 576) | Sharded on seq & heads |
| tt_K | (1, 1, 4096, 576) | Sharded on seq only |
| tt_V | (1, 32, 4096, 128) | Sharded on seq & heads |
| persistent_K (AG output) | (1, 1, 16384, 576) | Full seq, replicated |
| persistent_V (AG output) | (1, 32, 16384, 128) | Full seq, heads sharded |

> **Code ref**: `test_ring_joint_mla.py:143-144` (`ag_output_shape_k/v`), `:263-303` (tt_Q/K/V creation)

### Compute Flow
1. K/V are AllGathered along rp_axis (4 devices) → full sequence
2. SDPA computes attention: Q @ K^T → softmax → @ V
3. Output has same shape as Q: (1, 32, 4096, 576)

> **Code ref**: `test_ring_joint_mla.py:348` (`ring_joint_scaled_dot_product_attention` call)

### Device Layout (4x2 mesh)
```
              up_axis=1 (heads)
              col 0     col 1
          ┌─────────┬─────────┐
rp_axis=0 │   D0    │   D1    │  row 0
(seq)     ├─────────┼─────────┤
          │   D2    │   D3    │  row 1
          ├─────────┼─────────┤
          │   D4    │   D5    │  row 2
          ├─────────┼─────────┤
          │   D6    │   D7    │  row 3
          └─────────┴─────────┘
```

> **Code ref**: `test_ring_joint_mla.py:560` (`create_ring_joint_sdpa_submesh`)

### Per-Device Sharding Summary
| Device | Seq Range | Q/V Heads | K Heads |
|--------|-----------|-----------|---------|
| D0 | [0-4095] | [0-31] | [0] (replicated) |
| D1 | [0-4095] | [32-63] | [0] (replicated) |
| D2 | [4096-8191] | [0-31] | [0] (replicated) |
| D3 | [4096-8191] | [32-63] | [0] (replicated) |
| D4 | [8192-12287] | [0-31] | [0] (replicated) |
| D5 | [8192-12287] | [32-63] | [0] (replicated) |
| D6 | [12288-16383] | [0-31] | [0] (replicated) |
| D7 | [12288-16383] | [32-63] | [0] (replicated) |

> **Code ref**: `test_ring_joint_mla.py:248-261` (`sdpa_input_shard_dims`, `sdpa_k_input_shard_dims`)

### AllGather Rings
- **Ring 0** (col 0): D0 ↔ D2 ↔ D4 ↔ D6
- **Ring 1** (col 1): D1 ↔ D3 ↔ D5 ↔ D7

> **Code ref**: `ring_joint_sdpa_program_factory.cpp:116-128` (`forward_coord`, `backward_coord`)

### run_ring_joint_sdpa() Parameters
| Parameter | Value | Notes |
|-----------|-------|-------|
| submesh | MeshDevice(4,2) | Created from mesh_device |
| b | 1 | Batch size |
| nhq | 64 | Scaled: (128 // 4) * 2 |
| nhk | 1 | MLA: single K head |
| nhv | 64 | Same as nhq |
| base_seq_len | 16384 | Scaled: (131072 // 32) * 4 |
| padded_seq_len | 16384 | No padding needed |
| joint_seq_len | 0 | No joint tokens (causal) |
| head_dim_q | 576 | Q/K head dimension |
| head_dim_k | 576 | Same as head_dim_q |
| head_dim_v | 128 | V head dimension |
| q_chunk_size | 256 | Q chunking for SDPA |
| k_chunk_size | 128 | K chunking for SDPA |
| q_dtype | ttnn.bfloat16 | Q precision |
| kv_dtype | ttnn.bfloat8_b | K/V precision |
| n_iters | 3 | determinism_check mode |
| trace_enabled | False | no_trace mode |
| num_links | 1 | 1link |
| rp_axis | 0 | Ring-parallel axis (sequence) |
| up_axis | 1 | User-parallel axis (heads) |
| all_gather_topology | ttnn.Topology.Linear | line topology |
| skip_check | False | pcc_check enabled |
| pcc_threshold | 0.999 | Hardcoded in test |
| max_mse | None | Default |
| is_causal | True | Hardcoded in test |
| is_balanced | True | balanced mode |
| cache_path | None | No caching |
| math_fidelity | ttnn.MathFidelity.HiFi2 | Default |

> **Code ref**: `test_ring_joint_mla.py:68-97` (`def run_ring_joint_sdpa` signature), `:573-600` (call site)

### Derived Internal Values
| Variable | Value | Notes |
|----------|-------|-------|
| full_compute_grid | (13, 10) | From submesh.compute_with_storage_grid_size() |
| sdpa_compute_grid | (12, 10) | (full_x - 1, full_y) for CCL column |
| ccl_core_grid_offset | (12, 0) | (full_x - 1, 0) |
| ag_output_shape_k | (1, 1, 16384, 576) | AllGather K output |
| ag_output_shape_v | (1, 64, 16384, 128) | AllGather V output |
| sdpa_input_shard_dims | [2, 1] | Q/V: seq on rp, heads on up |
| sdpa_k_input_shard_dims | [2, None] | K: seq on rp, replicated on up (nhk=1) |
| sdpa_joint_shard_dims | [None, 1] | Joint: heads on up only |
| kv_shard_dims | [None, 1] | AG output: heads on up |
| persistent_k_output_shard_dims | [None, None] | K buf replicated (nhk=1) |
| chunk_order | [0,7,1,6,2,5,3,4] | Balanced reorder for 4 RP devices |

> **Code ref**: `test_ring_joint_mla.py:98-101` (grid), `:123-125` (`kv_shard_dims`), `:143-144` (`ag_output_shape`)

### Balanced Chunk Reordering Effect
With `is_balanced=True`, sequence is split into 8 chunks (2048 tokens each) and reordered before sharding:

> **Code ref**: `models/demos/deepseek_v3_d_p/tt/mla/utils.py:11` (`def create_balanced_chunk_order`)
> **Code ref**: `test_ring_joint_mla.py:221-226` (reordering applied to Q/K/V)

**Reordering Pattern:**
| New Position | Original Chunk | Original Tokens | Type |
|--------------|----------------|-----------------|------|
| 0 | 0 | [0-2047] | EARLY |
| 1 | 7 | [14336-16383] | LATE |
| 2 | 1 | [2048-4095] | EARLY |
| 3 | 6 | [12288-14335] | LATE |
| 4 | 2 | [4096-6143] | EARLY |
| 5 | 5 | [10240-12287] | LATE |
| 6 | 3 | [6144-8191] | EARLY |
| 7 | 4 | [8192-10239] | LATE |

**Per-Device Token Assignment (after reordering):**
| Device | Original Chunks | Token Ranges | Mix |
|--------|-----------------|--------------|-----|
| D0,D1 | 0 + 7 | [0-2047] + [14336-16383] | EARLY+LATE |
| D2,D3 | 1 + 6 | [2048-4095] + [12288-14335] | EARLY+LATE |
| D4,D5 | 2 + 5 | [4096-6143] + [10240-12287] | EARLY+LATE |
| D6,D7 | 3 + 4 | [6144-8191] + [8192-10239] | EARLY+LATE |

**Workload Balance (causal attention):**
- WITHOUT balancing: Row 0→12.5%, Row 1→37.5%, Row 2→62.5%, Row 3→87.5%
- WITH balancing: All rows → 50% (perfectly balanced!)

### Reordering vs Sharding
**Reordering** (same for all): Q, K, V all get the same `chunk_order` reordering on seq dim.

**Sharding** (differs for K):
| Tensor | Shard Dims | Sequence (rp_axis) | Heads (up_axis) |
|--------|------------|-------------------|-----------------|
| Q | [2, 1] | Sharded | Sharded |
| K | [2, None] | Sharded | **Replicated** (nhk=1) |
| V | [2, 1] | Sharded | Sharded |

**Result**: D0 and D1 have **identical K** (same seq chunks, same head), but different Q/V (different head subsets). This is the MLA design - one K head serves all Q heads.

> **Code ref**: `test_ring_joint_mla.py:256-261` (K sharding special case for nhk==1)

### Ring K/V Exchange Pattern (4 iterations)
Q stays local, K/V rotates around the ring. Each device sees all K/V chunks after 4 iterations.

**Ring 0** (D0–D2–D4–D6) and **Ring 1** (D1–D3–D5–D7) operate independently.

#### Direction-Alternating Sequencer

The order is **not** a simple rotation. `RingIdSequencer` alternates between forward and backward directions based on each device's position in the line:

| Device | Position | Pattern |
|--------|----------|---------|
| D0/D1 | Start of line | All forward (receives from D6→D4→D2) |
| D2/D3 | Middle (ring_index=1) | Alternates: bwd=1, fwd=2 |
| D4/D5 | Middle (ring_index=2) | Alternates: bwd=2, fwd=1 |
| D6/D7 | End of line | All backward (receives from D0→D2→D4) |

> **Code ref**: `sdpa/device/kernels/dataflow/ring_utils.hpp:25-91` (`RingIdSequencer`)
> **Code ref**: `sdpa/device/kernels/dataflow/fused_op_receiver.hpp:35` (sequencer initialization)

#### K/V Chunk Processing Order (verified against RingIdSequencer trace)

| Device | Iter 0 | Iter 1 | Iter 2 | Iter 3 |
|--------|--------|--------|--------|--------|
| D0 (R0) | C0,C7 (local) | C3,C4 (←D6) | C2,C5 (←D4) | C1,C6 (←D2) |
| D1 (R1) | C0,C7 (local) | C3,C4 (←D7) | C2,C5 (←D5) | C1,C6 (←D3) |
| D2 (R0) | C1,C6 (local) | C2,C5 (←D4) | C0,C7 (←D0) | C3,C4 (←D6) |
| D3 (R1) | C1,C6 (local) | C2,C5 (←D5) | C0,C7 (←D1) | C3,C4 (←D7) |
| D4 (R0) | C2,C5 (local) | C3,C4 (←D6) | C1,C6 (←D2) | C0,C7 (←D0) |
| D5 (R1) | C2,C5 (local) | C3,C4 (←D7) | C1,C6 (←D3) | C0,C7 (←D1) |
| D6 (R0) | C3,C4 (local) | C0,C7 (←D0) | C1,C6 (←D2) | C2,C5 (←D4) |
| D7 (R1) | C3,C4 (local) | C0,C7 (←D1) | C1,C6 (←D3) | C2,C5 (←D5) |

**Note**: C0-C7 are original chunk IDs. Each device computes partial attention with its local Q against the received K/V, then accumulates results. The AllGather fused signaler synchronizes data availability.

> **Code ref**: `ring_joint_sdpa_program_factory.cpp:141-163` (forward/backward expected computation)
> **Code ref**: `ring_joint_sdpa_program_factory.cpp:48-88` (algorithm description in comments)

#### Q Position to Global Position Mapping

Each device's local Q positions map to global positions via the balanced chunk assignment:

| Device | Local chunks | Local pos 0-2047 maps to | Local pos 2048-4095 maps to |
|--------|--------------|--------------------------|----------------------------|
| D2/D3  | C1, C6       | Global 2048-4095 (C1)    | Global 12288-14335 (C6)    |

**Example: Q chunk 14 on D2**
- Local range: [3584, 3839] (256 positions)
- Global range: [13824, 14079] (within C6's global range)

#### Causal Masking Interaction with Ring Iterations

For causal SDPA, Q at global position `g` can only attend to K/V at positions ≤ `g`.

**Example: Q chunk 14 (global 13824-14079) on D2**

| Iter | K/V chunks | Global K/V ranges          | Causal status |
|------|------------|----------------------------|---------------|
| 0    | C1, C6     | [2048,4095], [12288,14335] | C1: full, C6: **partial** |
| 1    | C2, C5     | [4096,6143], [10240,12287] | C2: full, C5: full |
| 2    | C0, C7     | [0,2047], [14336,16383]    | C0: full, C7: **skip** |
| 3    | C3, C4     | [6144,8191], [8192,10239]  | C3: full, C4: full |

Key: C6 has the **causal boundary** (Q chunk 14 only uses K/V at 12288-14079). C7 is entirely masked.

> **Code ref**: `context.py:analyze_q_chunk_ring_iterations()` (analysis utility)

### Q Distribution to Compute Cores (per device)
Compute grid: 12×10 = 120 cores
Q tensor per device: (1, 32, 4096, 576) → 32 heads × 16 q_chunks = 512 total Q chunks

**Zigzag balancing**: `enable_zigzag_balancing = True` (is_balanced && is_causal && num_q_chunks%2==0)

> **Code ref**: `ring_joint_sdpa_program_factory.cpp:393` (`enable_zigzag_balancing` definition)

#### Two-Level Distribution Mechanism

**Level 1 - Host (program_factory.cpp)**: Distributes "positions" linearly to cores
- 16 cores get 6 positions each (positions 0-5, 6-11, ...)
- 104 cores get 4 positions each
- Total: 16×6 + 104×4 = 512 positions ✓

> **Code ref**: `ring_joint_sdpa_program_factory.cpp:830-840` (position distribution)
> **Code ref**: `ring_joint_sdpa_program_factory.cpp:853-895` (core work assignment loop)

**Level 2 - Kernel (q_chunk_remapping.hpp)**: Remaps position → actual q_chunk at runtime
```
linear_to_zigzag(position, num_q_chunks=16):
  Even positions (0,2,4,...) → forward q_chunks: 0,1,2,...
  Odd positions  (1,3,5,...) → backward q_chunks: 15,14,13,...
```

> **Code ref**: `sdpa/device/kernels/q_chunk_remapping.hpp:30` (`linear_to_zigzag`)
> **Code ref**: `sdpa/device/kernels/dataflow/ring_joint_reader.cpp:279` (remap call site)

**Example mapping** (num_q_chunks=16):
| Position | q_chunk | Work Type |
|----------|---------|-----------|
| 0 | 0 | light |
| 1 | 15 | heavy |
| 2 | 1 | light |
| 3 | 14 | heavy |
| ... | ... | ... |
| 14 | 7 | light |
| 15 | 8 | heavy |

**Result**: Core 0 gets positions 0-5, which map to q_chunks {0,15,1,14,2,13} — a mix of light and heavy work.

**Why zigzag?** In causal attention, early Q chunks (0-7) process fewer K/V tokens than late chunks (8-15). Zigzag ensures each core's positions map to interleaved light+heavy q_chunks for balanced workload.

## Key Source Files
| File | Purpose |
|------|---------|
| `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py` | Test file, tensor setup, sharding config |
| `models/demos/deepseek_v3_d_p/tt/mla/utils.py` | `create_balanced_chunk_order`, `reorder_tensor_chunks` |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp` | Host-side: core distribution, position assignment, chain configs |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/q_chunk_remapping.hpp` | Kernel-side: `linear_to_zigzag` position→q_chunk mapping |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/ring_joint_reader.cpp` | Kernel reader: applies zigzag remapping via `remap_q_index` |
| `ttnn/cpp/ttnn/operations/transformer/sdpa_config.hpp` | `SDPAProgramConfig` struct |
