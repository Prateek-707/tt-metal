# SDPA Determinism Investigation

## Test Under Investigation
`test_mla_sdpa[blackhole-balanced-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8]`

See `context.md` for full test configuration.

## Debug Dumps
Location: `sdpa_determinism_debug/`
- `diff_mask_iter1.pt` - Boolean mask of differing elements (iter 1 vs iter 0)
- `expected_output_iter0.pt` - Output from iteration 0
- `tt_out_iter1.pt` - Output from iteration 1

## Investigation Log

## How to Reproduce Evidence

### Generate debug dumps

Uncomment lines 437-444 in `test_ring_joint_mla.py` and run:
```bash
pytest models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py \
  -k "blackhole-balanced-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8" \
  -v
```

Dumps are saved to `sdpa_determinism_debug/`.

### Run analysis

```bash
python determinism.py
```

### Interactive verification (Python REPL)

```python
import torch
from determinism import load_diff_mask, load_tensors
from context import *

diff_mask = load_diff_mask()
tensors = load_tensors()
```

---

## Reasoning Chain

### Step 1: Where do differences occur?

**Tensor shape**: `[1, 64, 16384, 128]` = `[batch, heads, seq, head_dim_v]`

---

#### Observation 1: Only 2 heads are affected

**Evidence:**
```
Affected heads: [7, 39]
Head 7:  6,701 differing elements, 63 seq positions
Head 39: 6,252 differing elements, 63 seq positions
```

**How to verify:**
```python
diff_mask = load_diff_mask()
diffs_per_head = diff_mask.sum(dim=(0, 2, 3))  # [64]
affected = torch.where(diffs_per_head > 0)[0].tolist()
print(f"Affected heads: {affected}")
for h in affected:
    print(f"  Head {h}: {diff_mask[0, h].sum().item()} diffs")
```

**Conclusion:** The issue is highly localized — 62 heads are fine, only 2 are affected.

---

#### Observation 2: Both affected heads are "local head 7"

**Evidence:**
```
Head 7:  UP device 0, local head = 7 % 32 = 7
Head 39: UP device 1, local head = 39 % 32 = 7
```

**How to verify:**
```python
from context import PER_DEVICE_NH  # = 32
for h in [7, 39]:
    up_device = h // PER_DEVICE_NH
    local_head = h % PER_DEVICE_NH
    print(f"Head {h}: UP device {up_device}, local head {local_head}")
```

**Conclusion:** The problem is tied to **local head index 7**, not to a specific global head. Whatever causes this affects local head 7 on BOTH UP devices identically.

---

#### Observation 3: Same sequence range affected for both heads

**Evidence:**
```
Head 7:  Seq range: [14016, 14079]
Head 39: Seq range: [14016, 14079]
```

**How to verify:**
```python
for h in [7, 39]:
    head_mask = diff_mask[0, h]  # [seq, head_dim]
    seq_has_diff = head_mask.any(dim=1)  # [seq]
    affected_seq = torch.where(seq_has_diff)[0]
    print(f"Head {h}: seq range [{affected_seq.min().item()}, {affected_seq.max().item()}]")
```

**Conclusion:** The bug affects the same 64 sequence positions regardless of UP device. This suggests the issue is in the RP (sequence) dimension, not the UP (head) dimension.

---

#### Observation 4: Affected positions map to D2/D3, core 20

**Evidence:**
```
Head 7  → D2 core 20: 63 positions, Q chunks [14], Original chunks [6]
Head 39 → D3 core 20: 63 positions, Q chunks [14], Original chunks [6]
```

**How to verify:**
```python
from context import find_device_and_core_for_q

# Pick a few affected positions
for head_id in [7, 39]:
    for seq_pos in [14016, 14050, 14079]:
        info = find_device_and_core_for_q(head_id, seq_pos)
        print(f"Head {head_id}, seq {seq_pos} → {info['device']} core {info['core_idx']}, "
              f"q_chunk={info['local_q_chunk_idx']}, orig_chunk={info['original_chunk_id']}")
```

**Conclusion:**
- D2 handles head 7 (UP=0), D3 handles head 39 (UP=1)
- Both are in **mesh row 1** (ring_index=1 in their respective rings)
- The SAME core (20) is affected on both devices
- The SAME Q chunk (14) and original chunk (6) are involved

---

#### Observation 5: D2 and D3 are "middle" devices in linear topology

**Evidence:**
```
Ring 0: D0-D2-D4-D6  (D2 at ring_index=1)
Ring 1: D1-D3-D5-D7  (D3 at ring_index=1)
```

**Conclusion:** D2/D3 are not edge devices. They participate in direction-alternating ring exchange (see context.md "Ring K/V Exchange Pattern"). However, we need to check which iteration processes the affected data.

---

### Step 2: Core 20 work assignment

#### Observation 6: Core 20 processes exactly 4 positions, all for head 7

**Evidence:**
```
Core 20 gets 4 positions: [112, 115]
Heads processed by core 20:
  Head 7: q_chunks [0, 1, 14, 15]
```

**How to verify:**
```python
from determinism import analyze_core_work
analyze_core_work(20, local_head_id=7)
```

**Conclusion:** Core 20 is dedicated to head 7's work. It processes 4 Q chunks via zigzag pairing.

---

#### Observation 7: Q chunk 14 is the LAST position processed by core 20

**Evidence:**
```
Position 112: pos_in_head=0 → q_chunk=0  (light)
Position 113: pos_in_head=1 → q_chunk=15 (HEAVY)
Position 114: pos_in_head=2 → q_chunk=1  (light)
Position 115: pos_in_head=3 → q_chunk=14 (HEAVY) ← AFFECTED
```

**How to verify:**
```python
from context import find_core_for_local_q, NUM_Q_CHUNKS_PER_HEAD

# Check all Q chunks for local head 7, find which go to core 20
for q_chunk in range(NUM_Q_CHUNKS_PER_HEAD):
    info = find_core_for_local_q(local_head_id=7, local_q_chunk_idx=q_chunk)
    if info['core_idx'] == 20:
        print(f"q_chunk={q_chunk} → core 20, pos_in_head={info['pos_in_head']}, "
              f"pos_within_core={info['pos_within_core']}")
```

**Conclusion:** The affected Q chunk (14) is processed at **position 3**, the last of core 20's 4 positions. This could be relevant if there's an off-by-one or boundary condition.

---

#### Observation 8: Q chunk 14 is a "HEAVY" chunk

**Evidence:**
```
Q chunk 14 >= 8 (half of 16 chunks per head)
HEAVY chunks process more K/V data in causal attention
```

**Conclusion:** HEAVY chunks do more work. Q chunk 14 processes K/V tokens from positions 0 to 14×256+255 = 3839 (in local device space).

---

### Step 3: Ring iteration analysis

#### Observation 9: Original chunk 6 is LOCAL to D2/D3

**Evidence:**
```
D2 local chunks: (1, 6)
chunk_order = [0, 7, 1, 6, 2, 5, 3, 4]
Chunk 6 appears at index 3 → assigned to row 1 (D2, D3)
```

**How to verify:**
```python
from context import DEVICE_CHUNKS, CHUNK_ORDER

print(f"D2 local chunks: {DEVICE_CHUNKS['D2']}")
print(f"D3 local chunks: {DEVICE_CHUNKS['D3']}")
print(f"chunk_order = {CHUNK_ORDER}")
print(f"Chunk 6 at index: {CHUNK_ORDER.index(6)}")  # Should be 3
# Index 3 means reordered positions 6,7 → row 1 (indices 6//2=3? No, 3//2=1 → row 1)
# Actually: indices 2,3 → row 1
```

**Conclusion:** Original chunk 6 is owned by D2/D3. It's not received from another device.

---

#### Observation 10: Chunk 6 is processed at ring iteration 0

**Evidence:**
```
RING_ITERATIONS[("D2", 0)] = (1, 6)
Source: LOCAL (this device's own data)
```

**How to verify:**
```python
from context import RING_ITERATIONS, DEVICE_CHUNKS

# Check which iteration processes chunk 6 on D2
for iteration in range(4):
    chunks = RING_ITERATIONS[("D2", iteration)]
    if 6 in chunks:
        print(f"Chunk 6 processed at iteration {iteration}: {chunks}")
        local = DEVICE_CHUNKS["D2"]
        print(f"D2 local chunks: {local}")
        print(f"Is local? {6 in local}")
```

Or use the helper:
```python
from determinism import analyze_ring_iteration_for_chunk
analyze_ring_iteration_for_chunk("D2", 6)
```

**Conclusion:** **The affected data is processed during LOCAL iteration (iter 0), NOT during ring exchange.**

This is critical: the bug is NOT in CCL/ring communication. It's in local K/V processing.

---

### Summary: Reasoning Chain

```
Affected heads 7, 39 are both "local head 7"
    ⇒ Bug is tied to local head index, not global head

Same seq range [14016, 14079] on both heads
    ⇒ Bug is in RP (sequence) dimension

Maps to D2/D3, both at ring_index=1
    ⇒ Bug affects "middle" devices in linear topology

Same core (20) affected on both devices
    ⇒ Bug is in core 20's specific work assignment

Core 20 processes head 7's Q chunks [0, 1, 14, 15]
    ⇒ Q chunk 14 (affected) is last position (pos_in_head=3)

Original chunk 6 is LOCAL to D2/D3
    ⇒ Processed at ring iteration 0

Ring iteration 0 = LOCAL data
    ⇒ BUG IS NOT IN RING EXCHANGE, IT'S IN LOCAL COMPUTATION
```

---

## Cross-Run Analysis (5 runs)

**Folders analyzed:**
```
sdpa_determinism_debug/
├── 20260428_121230_143642/
├── 20260428_121405_629534/
├── 20260428_121536_140642/
├── 20260428_121706_062942/
├── 20260428_121848_126129/
└── 20260428_223812_521562/
```

### Observation 11: Bug manifests differently across runs

**Evidence:**
```
Run 1: Head 7  → D2 core 20, q_chunk=14
Run 2: Head 39 → D3 core 20, q_chunk=14
Run 3: Head 7  → D2 core 22, q_chunk=10
        Head 39 → D3 core 20, q_chunk=14
Run 4: Head 7  → D2 core 20, q_chunk=14
        Head 39 → D3 core 21, q_chunk=12
Run 5: Head 7  → D2 core 21, q_chunk=12
        Head 39 → D3 core 21, q_chunk=12
Run 6: Head 7  → D2 core 20, q_chunk=14
        Head 39 → D3 core 21, q_chunk=12
```

**How to verify:**
```bash
python3 << 'EOF'
# See full script in conversation - analyzes all subfolders
EOF
```

**Conclusion:** The bug is **non-deterministic in its manifestation**. Different runs produce errors in different cores/Q chunks, but the pattern has invariants.

---

### Refined Pattern: What's ALWAYS true vs. what VARIES

| Attribute | Consistent? | Values |
|-----------|-------------|--------|
| Local head | ✓ ALWAYS | 7 |
| RP devices | ✓ ALWAYS | D2 and/or D3 (row 1) |
| Original chunk | ✓ ALWAYS | 6 |
| Q chunk type | ✓ ALWAYS | HEAVY (≥8) |
| Ring iteration | ✓ ALWAYS | 0 (LOCAL) |
| Specific core | ✗ VARIES | 20, 21, or 22 |
| Specific Q chunk | ✗ VARIES | 10, 12, or 14 |
| Which UP device | ✗ VARIES | D2, D3, or both |

---

### Refined Reasoning Chain

```
All runs affect local head 7
    ⇒ Bug is tied to head index 7 specifically

All runs affect D2/D3 (row 1, ring_index=1)
    ⇒ Bug is specific to middle devices in linear topology

All runs affect original chunk 6
    ⇒ Bug involves this specific data shard

All affected Q chunks are HEAVY (10, 12, 14)
    ⇒ Bug only manifests in high-workload chunks

Affected core varies (20, 21, 22)
    ⇒ NOT a specific core bug, but something about head 7's cores

Cores 20, 21, 22 all process head 7's HEAVY chunks
    ⇒ Bug is in the HEAVY chunk processing path for head 7
```

---

### Observation 12: All affected Q chunks are at pos_within_core=3 (LAST position)

**Evidence:**
```
Core 20: q_chunk=14 (HEAVY), pos_within_core=3 ← AFFECTED
Core 21: q_chunk=12 (HEAVY), pos_within_core=3 ← AFFECTED
Core 22: q_chunk=10 (HEAVY), pos_within_core=3 ← AFFECTED
Core 23: q_chunk= 8 (HEAVY), pos_within_core=3 ← NOT affected (yet?)
```

**How to verify:**
```python
from context import find_core_for_local_q, NUM_Q_CHUNKS_PER_HEAD

affected = {10, 12, 14}
for q in range(NUM_Q_CHUNKS_PER_HEAD):
    info = find_core_for_local_q(7, q)
    if q in affected:
        print(f"q_chunk={q}: core={info['core_idx']}, pos_within_core={info['pos_within_core']}")
```

**Conclusion:** The bug affects the **last chunk** processed by each core. This suggests a boundary condition or cleanup issue at the end of a core's work.

---

### Refined Pattern (with pos_within_core insight)

| Attribute | Consistent? | Values |
|-----------|-------------|--------|
| Local head | ✓ ALWAYS | 7 |
| RP devices | ✓ ALWAYS | D2, D3 (row 1) |
| Original chunk | ✓ ALWAYS | 6 |
| Q chunk type | ✓ ALWAYS | HEAVY (≥8) |
| pos_within_core | ✓ ALWAYS | **3 (last position)** |
| Ring iteration | ✓ ALWAYS | 0 (LOCAL) |
| Specific core | ✗ VARIES | 20, 21, or 22 |
| Specific Q chunk | ✗ VARIES | 10, 12, or 14 |

---

### Open Questions

1. **Why local head 7 specifically?** All other local heads (0-6, 8-31) are fine.
2. **Why pos_within_core=3?** The LAST chunk a core processes. Off-by-one? Cleanup issue?
3. **Why not core 23?** It also has a HEAVY chunk at pos_within_core=3, but never affected.
4. **Why original chunk 6?** Other chunks on D2/D3 (chunk 1) are fine.
5. **What's the race condition?** Same code, same data, different results between iterations.
