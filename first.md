# Working Context — `no_balancing` variant (passes deterministically)

## Test Identity
`test_mla_sdpa[blackhole-no_balancing-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8]`

> **Code ref**: `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py:530` (`def test_mla_sdpa`)
> **Code ref**: `test_ring_joint_mla.py:528` (`@pytest.mark.parametrize("is_balanced", [False, True], ids=["no_balancing", "balanced"])`)

## What changes vs. the `balanced` variant
1. **No chunk reordering across devices.** The branch `if is_balanced and skip_check == False:` (test_ring_joint_mla.py:217-225) is skipped, so `padded_Q/K/V` are **not** passed through `reorder_tensor_chunks` and `chunk_order` stays `None`. Each device gets a **single contiguous 4096‑token slice** of the global sequence, in linear order.
2. **No zigzag remap inside a device.** The kernel-side flag `enable_zigzag_balancing = is_balanced && is_causal && (num_q_chunks % 2 == 0)` is **False** because `is_balanced=False` (`ring_joint_sdpa_program_factory.cpp:393`). The host distributor falls into the *else* branch (line 836–840) and the kernel’s `remap_q_index(linear, …, use_zigzag=false)` is the identity (`q_chunk_remapping.hpp:54-59`).
3. **Workload becomes severely imbalanced.** With causal attention and linear sharding, row r of the mesh does ≈ (2r+1)/8 of the per‑row maximum work (12.5% / 37.5% / 62.5% / 87.5%). Balancing was specifically added to fix this; turning it off restores the imbalance.
4. **No per-iteration partial / boundary mixing.** Each ring iteration is either *fully valid* (K block is entirely before Q), *fully skipped* (K block is entirely after Q), or *partial* — and *partial only happens on the diagonal* iteration (the device’s own ring_id). There is no second “late chunk” bringing a second partial block into the same iteration.

## Key Parameters (unchanged)
- **Mesh**: 4x2 (8 devices), rp_axis=0, up_axis=1
- **Batch**: 1
- **Q/V heads**: 64 (scaled from 128 for 4x2)
- **K heads**: 1 (MLA-style single K head)
- **Sequence**: 16384 (scaled from 128k for 4x2)
- **Head dims**: Q/K=576, V=128
- **Dtypes**: Q=bf16, K/V=bf8
- **q_chunk_size=256, k_chunk_size=128**
- **n_iters=3**, `trace_enabled=False`, `pcc_check=True`, `num_links=1`, `is_causal=True`, **`is_balanced=False`**

> **Code ref**: `test_ring_joint_mla.py:476-528` (parametrize decorators)

## Tensor Shapes Entering Compute (per device) — same as balanced
| Tensor | Shape | Notes |
|--------|-------|-------|
| tt_Q | (1, 32, 4096, 576) | Sharded on seq & heads |
| tt_K | (1, 1, 4096, 576) | Sharded on seq only (nhk=1) |
| tt_V | (1, 32, 4096, 128) | Sharded on seq & heads |
| persistent_K (AG output) | (1, 1, 16384, 576) | Full seq, replicated |
| persistent_V (AG output) | (1, 32, 16384, 128) | Full seq, heads sharded |

> **Code ref**: `test_ring_joint_mla.py:142-144` (AG output shapes), `:266-302` (tt_Q/K/V creation)

## Compute Flow (unchanged)
1. K/V are AllGathered along rp_axis (4 devices) → full sequence, fused with SDPA via the ring exchange
2. SDPA computes Q @ K^T → softmax → @ V, processing one rp‑shard of K/V at a time
3. Output has same shape as Q

> **Code ref**: `test_ring_joint_mla.py:347` (`ring_joint_scaled_dot_product_attention` call)

## Device Layout (4x2 mesh) — unchanged
```
              up_axis=1 (heads)
              col 0     col 1
          ┌─────────┬─────────┐
rp_axis=0 │   D0    │   D1    │  row 0  (ring_index 0)
(seq)     ├─────────┼─────────┤
          │   D2    │   D3    │  row 1  (ring_index 1)
          ├─────────┼─────────┤
          │   D4    │   D5    │  row 2  (ring_index 2)
          ├─────────┼─────────┤
          │   D6    │   D7    │  row 3  (ring_index 3)
          └─────────┴─────────┘
```

## Per-Device Sharding Summary — **linear, no reordering**
| Device | Seq Range (global) | Q/V Heads | K Heads | ring_index |
|--------|--------------------|-----------|---------|------------|
| D0 | [0, 4095]      | [0, 31]  | [0] (replicated) | 0 |
| D1 | [0, 4095]      | [32, 63] | [0] (replicated) | 0 |
| D2 | [4096, 8191]   | [0, 31]  | [0] (replicated) | 1 |
| D3 | [4096, 8191]   | [32, 63] | [0] (replicated) | 1 |
| D4 | [8192, 12287]  | [0, 31]  | [0] (replicated) | 2 |
| D5 | [8192, 12287]  | [32, 63] | [0] (replicated) | 2 |
| D6 | [12288, 16383] | [0, 31]  | [0] (replicated) | 3 |
| D7 | [12288, 16383] | [32, 63] | [0] (replicated) | 3 |

> **Code ref**: `test_ring_joint_mla.py:247-260` (`sdpa_input_shard_dims`, `sdpa_k_input_shard_dims`)

Each device's slice is one **contiguous 4096-token block**. There is no notion of an "early + late" pair like the balanced case; the row index in the mesh equals the ring_index, which equals the rp shard id.

## Sharding (still differs for K because nhk=1) — same as balanced
| Tensor | Shard Dims | Sequence (rp_axis) | Heads (up_axis) |
|--------|------------|--------------------|-----------------|
| Q | [2, 1] | Sharded | Sharded |
| K | [2, None] | Sharded | **Replicated** (nhk=1) |
| V | [2, 1] | Sharded | Sharded |

D0 and D1 hold *identical* K (same seq slice, the single K head is replicated); their Q/V differ in head subset.

> **Code ref**: `test_ring_joint_mla.py:255-260` (K sharding special case for `nhk == 1`)

## Workload Balance (causal, no balancing)
For Q at global positions [Q_start, Q_end], causal work ∝ Σ (q+1) over Q. Normalized to per-row max (= per_device_seq × global_seq):

| Mesh row | Devices | Q range | Causal workload |
|----------|---------|---------|-----------------|
| 0 | D0/D1 | [0, 4095]      | **12.5%** |
| 1 | D2/D3 | [4096, 8191]   | **37.5%** |
| 2 | D4/D5 | [8192, 12287]  | **62.5%** |
| 3 | D6/D7 | [12288, 16383] | **87.5%** |

D6/D7 do ~7× more work than D0/D1. With balancing, every row hits ~50% — that's the whole motivation for the chunk reorder + zigzag combo.

## AllGather Rings (unchanged)
- **Ring 0** (col 0): D0 ↔ D2 ↔ D4 ↔ D6
- **Ring 1** (col 1): D1 ↔ D3 ↔ D5 ↔ D7

> **Code ref**: `ring_joint_sdpa_program_factory.cpp` (forward/backward coords on linear topology)

## Ring K/V Exchange (Linear topology, identical sequencer logic)

The `RingIdSequencer` is unchanged across balanced/no_balancing — it only depends on position in the line, not on chunk reordering.

| Device | ring_index | ring_id sequence (iter 0..3) |
|--------|-----------|------------------------------|
| D0/D1 | 0 (start) | [0, 1, 2, 3] |
| D2/D3 | 1 (mid)   | [1, 2, 0, 3] |
| D4/D5 | 2 (mid)   | [2, 3, 1, 0] |
| D6/D7 | 3 (end)   | [3, 2, 1, 0] |

The difference from the balanced case is **what each `ring_id` corresponds to**: here, `ring_id` is a single contiguous K/V block, not a pair of (early, late) chunks.

| `ring_id` | Global K/V seq range |
|-----------|----------------------|
| 0 | [0, 4095] |
| 1 | [4096, 8191] |
| 2 | [8192, 12287] |
| 3 | [12288, 16383] |

> **Code ref**: `sdpa/device/kernels/dataflow/ring_utils.hpp:25-91` (`RingIdSequencer`)

### K/V Block Processing Order Per Iteration

| Device | Iter 0 (local) | Iter 1 | Iter 2 | Iter 3 |
|--------|----------------|--------|--------|--------|
| D0 (R0, idx=0) | rid=0 [0,4095]      | rid=1 [4096,8191]    | rid=2 [8192,12287]   | rid=3 [12288,16383] |
| D1 (R1, idx=0) | rid=0               | rid=1                | rid=2                | rid=3 |
| D2 (R0, idx=1) | rid=1 [4096,8191]   | rid=2 [8192,12287]   | rid=0 [0,4095]       | rid=3 [12288,16383] |
| D3 (R1, idx=1) | rid=1               | rid=2                | rid=0                | rid=3 |
| D4 (R0, idx=2) | rid=2 [8192,12287]  | rid=3 [12288,16383]  | rid=1 [4096,8191]    | rid=0 [0,4095] |
| D5 (R1, idx=2) | rid=2               | rid=3                | rid=1                | rid=0 |
| D6 (R0, idx=3) | rid=3 [12288,16383] | rid=2 [8192,12287]   | rid=1 [4096,8191]    | rid=0 [0,4095] |
| D7 (R1, idx=3) | rid=3               | rid=2                | rid=1                | rid=0 |

## Causal Masking Interaction with Ring Iterations

Without balancing, each device's Q range is `[r·4096, (r+1)·4096-1]` and each iteration processes one source K block `[rk·4096, (rk+1)·4096-1]`. The coarse status of an iteration is therefore exactly:

| Comparison | Status | Why |
|-----------|--------|-----|
| `rk < r` | **full** | All source K positions are < every Q position in this device → no masking needed |
| `rk == r` | **partial** | Diagonal block: K and Q overlap exactly; causal triangle within the block |
| `rk > r` | **skip** | All source K positions are > every Q position |

Concretely, for the *first* local Q chunk (the one closest to the diagonal start), only iter 0 has any non-skipped K when r = 0; for the *last* local Q chunk on the highest device (D6/D7), every iteration is full or partial. The total non-skipped work per device matches the 12.5 / 37.5 / 62.5 / 87.5 split.

### Worked example — Q chunk 0 across devices

| Device | Q chunk 0 global | iter 0 | iter 1 | iter 2 | iter 3 |
|--------|------------------|--------|--------|--------|--------|
| D0 | [0, 255]      | partial (rid 0) | skip | skip | skip |
| D2 | [4096, 4351]  | partial (rid 1) | skip | full (rid 0) | skip |
| D4 | [8192, 8447]  | partial (rid 2) | skip | full (rid 1) | full (rid 0) |
| D6 | [12288, 12543]| partial (rid 3) | full (rid 2) | full (rid 1) | full (rid 0) |

Note that the “skip” iterations on D2/D4 are not contiguous; the sequencer interleaves directions.

> Helper: `first.py:analyze_q_chunk_ring_iterations(device, local_q_chunk_idx)`

### Inner K-chunk granularity

Even within a "partial" iteration, the actual masking happens at K-chunk (k_chunk_size = 128) granularity. A 4096-token block contains 32 inner K chunks. For Q chunk j on device r, the diagonal partial block uses inner K chunks `0..2*(j+1)-1` (i.e., the first `2*(j+1)` of the 32 inner chunks); the rest of the block is fully masked.

> Helper: `first.py:num_valid_k_chunks_for_q(device, local_q_chunk_idx, kv_block_ring_id)`

## Q Distribution to Compute Cores (per device)

Compute grid: 12×10 = 120 cores. Per device: 32 heads × 16 q_chunks_per_head = **512 total Q chunks**.

`enable_zigzag_balancing = False` here (gated on `is_balanced=True`).

> **Code ref**: `ring_joint_sdpa_program_factory.cpp:393` (gate)
> **Code ref**: `ring_joint_sdpa_program_factory.cpp:836-840` (no-zigzag distributor)

### Distribution (no zigzag)
- `cores_doing_extra_work = 512 % 120 = 32`
- `base_chunks_per_core = 512 // 120 = 4`
- `extra_chunks_per_core = 1`
- ⇒ **first 32 cores** get **5** chunks each; remaining **88 cores** get **4** chunks each. Total = 32·5 + 88·4 = 512 ✓.

### Position → q_chunk mapping (no remap)
The kernel calls `remap_q_index(linear_index, num_q_chunks, /*use_zigzag=*/false)` which returns `linear_index` unchanged (`q_chunk_remapping.hpp:54-59`). So:
- Position 0  → (head 0, q_chunk 0)
- Position 1  → (head 0, q_chunk 1)
- …
- Position 15 → (head 0, q_chunk 15)
- Position 16 → (head 1, q_chunk 0)
- …
- Position 511 → (head 31, q_chunk 15)

Concretely, **core 0** owns positions 0..4 ⇒ (head 0, q_chunks 0..4) — **all light**. **Core 31** owns positions 155..159 ⇒ a contiguous block from head 9 → head 10 of the early/light side of work. There is no light/heavy interleaving inside a core, which is exactly the imbalance the zigzag scheme was designed to fix.

> Helpers: `first.py:find_core_for_local_q`, `first.py:find_device_and_core_for_q`

## Worked example — Core 20 on D2 / D3

A concrete walk-through of what one core processes, end-to-end.

### Position assignment

Core 20 is in the "extra" group (idx < 32), so it gets 5 flat positions.

- Logical grid coord: **(8, 1)** (`core_idx % 12, core_idx // 12`)
- Owned flat positions: **100, 101, 102, 103, 104**
- Decoding `pos = local_head * 16 + local_q_chunk` (no zigzag):

| pos | local_head | local_q_chunk | local seq | global seq on D2/D3 |
|---:|---:|---:|---|---|
| 100 | 6 | 4 | [1024, 1279] | **[5120, 5375]** |
| 101 | 6 | 5 | [1280, 1535] | [5376, 5631] |
| 102 | 6 | 6 | [1536, 1791] | [5632, 5887] |
| 103 | 6 | 7 | [1792, 2047] | [5888, 6143] |
| 104 | 6 | 8 | [2048, 2303] | **[6144, 6399]** |

All 5 positions land on a **single head** (local head 6) and form a **contiguous span of q_chunks 4..8** in the *first half* of the device's seq slab. On **D2** that's global head 6; on **D3** it's global head 38 (col-1 offset by `PER_DEVICE_NH=32`). D2 and D3 share the same K (replicated, `nhk=1`); only Q/V heads differ.

### Per-iteration behavior

D2/D3 sit at `ring_index=1`, so the sequencer yields **rid = [1, 2, 0, 3]**. Each iteration delivers one contiguous 4096-token K block (32 inner K chunks at `k_chunk_size=128`). For core 20's 5 q_chunks (max global Q = 6399, comfortably within D2/D3's own K range [4096, 8191]):

| local q_chunk | global Q range | iter 0 (rid=1, KV [4096,8191]) | iter 1 (rid=2, KV [8192,12287]) | iter 2 (rid=0, KV [0,4095]) | iter 3 (rid=3, KV [12288,16383]) |
|---:|---|---|---|---|---|
| 4 | [5120, 5375] | **partial 10/32** | skip | full 32 | skip |
| 5 | [5376, 5631] | partial 12/32     | skip | full 32 | skip |
| 6 | [5632, 5887] | partial 14/32     | skip | full 32 | skip |
| 7 | [5888, 6143] | partial 16/32     | skip | full 32 | skip |
| 8 | [6144, 6399] | **partial 18/32** | skip | full 32 | skip |

What each q_chunk does across the 4 ring iterations:
- **iter 0** (local diagonal block, rid=1): the only iteration that touches the causal frontier. Active inner K chunks grow 10 → 12 → 14 → 16 → 18 as Q advances. The last 1–2 inner K chunks per q_chunk straddle the diagonal and get partially masked; the rest are fully unmasked.
- **iter 1** (rid=2, future K): max Q = 6399 < 8192 ⇒ all K is after Q ⇒ **fully skipped** for every q_chunk.
- **iter 2** (rid=0, past K from D0/D1): K range [0, 4095] is entirely before Q ⇒ **fully unmasked, all 32 inner K chunks active**.
- **iter 3** (rid=3, future K): same as iter 1, **skip**.

So across the 4 ring iterations, core 20 actually does work in **only 2** of them (iter 0 and iter 2). Iters 1 and 3 are dispatched but bail out on every inner K chunk.

### Aggregate work per core

Summed across the 5 q_chunks × 4 ring iterations:
- **160** "full" inner K-chunk iterations (iter 2: 5 × 32)
- **70** "partial" inner K-chunk iterations (iter 0: 10+12+14+16+18)
- **0** in iters 1 & 3
- **230** active inner K chunks total, out of a 640 maximum (5 q_chunks × 4 iters × 32 K chunks).

Compare with core 0 (positions 0..4 ⇒ head 0, q_chunks 0..4 on D0/D1) — its q_chunks are at the very start of the sequence, so iter 0 partials are tiny (2/32, 4/32, 6/32, 8/32, 10/32 = 30 partials) and iters 1/2/3 are all skips on D0/D1. That's 30 active inner K chunks for core 0 vs. 230 for core 20. The lack of zigzag means this kind of imbalance shows up directly across cores; with zigzag, each core would see an interleaving of light + heavy q_chunks and the work counts would converge.

> Helpers used: `first.py:find_core_for_local_q`, `first.py:analyze_q_chunk_ring_iterations`, `first.py:num_valid_k_chunks_for_q`

## Why this variant is reliably deterministic

- **No reordering on host side** ⇒ every input tile is placed at a fixed position with no auxiliary data movement; the only run-to-run variability source is the device-side reduction order.
- **No zigzag remap** ⇒ each core processes a contiguous block of (head, q_chunk) positions, so its access pattern over the AG-output buffer and accumulator is fixed and contiguous.
- **No straddle / partial-pair masking** at coarse granularity ⇒ the “partial” case happens *only* on the diagonal iteration and is identical to a single‑device causal SDPA over a 4096‑token Q×K square. The "balanced" mode introduces a second partial path (the late chunk in each device pair), and that path's interaction with the K‑chunk straddle (`KCausalStraddleInfo` in `ring_utils.hpp:162-171`) is where the determinism investigation has been focused.

## Key Source Files
| File | Purpose |
|------|---------|
| `models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py` | Test, sharding setup, `is_balanced=False` branch (lines 217–225 skipped) |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp` | Host-side: `enable_zigzag_balancing` gate (393); no-zigzag distributor (836–840) |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/q_chunk_remapping.hpp` | `remap_q_index` returns identity when `use_zigzag=false` |
| `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/ring_utils.hpp` | `RingIdSequencer` (unchanged); `KCausalStraddleInfo` (only relevant under balancing) |
