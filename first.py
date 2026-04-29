"""
Context for test_mla_sdpa NO-BALANCING variant.
Test: test_mla_sdpa[blackhole-no_balancing-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8]

Key differences vs. the balanced variant (`context.py`):
  1. NO chunk reordering: the global sequence is sliced LINEARLY across rp_axis.
     Each device owns ONE contiguous 4096-token block (not two paired chunks).
  2. NO zigzag remapping inside a device: host distributes linear "positions"
     to cores, and the kernel uses position == q_chunk (no remap).
  3. Workload is HEAVILY imbalanced (12.5% / 37.5% / 62.5% / 87.5% by rp row).
"""

# =============================================================================
# SOURCE FILE REFERENCES
# =============================================================================
SOURCE_FILES = {
    "test_file": "models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py",
    "program_factory": "ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp",
    "q_chunk_remapping": "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/q_chunk_remapping.hpp",
    "ring_utils": "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/ring_utils.hpp",
    "sdpa_config": "ttnn/cpp/ttnn/operations/transformer/sdpa_config.hpp",
}

LINE_REFS = {
    "test_mla_sdpa": "test_ring_joint_mla.py:530",
    "is_balanced_param": "test_ring_joint_mla.py:528",
    "no_reorder_branch": "test_ring_joint_mla.py:217-225",  # `if is_balanced and skip_check == False:`
    "enable_zigzag_balancing": "ring_joint_sdpa_program_factory.cpp:393",
    "no_zigzag_distribution": "ring_joint_sdpa_program_factory.cpp:836-840",  # else branch
    "remap_q_index": "q_chunk_remapping.hpp:54",  # use_zigzag=false → identity
    "ring_id_sequencer": "ring_utils.hpp:25-91",
}

# =============================================================================
# TEST PARAMETERS
# =============================================================================
RAW_PARAMS = {
    "b": 1,
    "nhq_v": 128,
    "nhk": 1,
    "head_dim_q_k": 576,
    "head_dim_v": 128,
    "seq_len": 128 * 1024,
    "q_chunk_size": 256,
    "k_chunk_size": 128,
    "n_iters": 3,  # determinism_check
    "trace_enabled": False,
    "skip_check": False,  # pcc_check
    "num_links": 1,
    "rp_axis": 0,
    "up_axis": 1,
    "is_balanced": False,  # << difference from context.py
    "is_causal": True,
}

MESH_SHAPE = (4, 2)
PRODUCTION_SHAPE = (32, 4)

RP_FACTOR = MESH_SHAPE[RAW_PARAMS["rp_axis"]]  # 4
UP_FACTOR = MESH_SHAPE[RAW_PARAMS["up_axis"]]  # 2

SCALED_PARAMS = {
    "b": 1,
    "nhq": (RAW_PARAMS["nhq_v"] // PRODUCTION_SHAPE[1]) * UP_FACTOR,  # 64
    "nhk": 1,
    "nhv": (RAW_PARAMS["nhq_v"] // PRODUCTION_SHAPE[1]) * UP_FACTOR,  # 64
    "base_seq_len": (RAW_PARAMS["seq_len"] // PRODUCTION_SHAPE[0]) * RP_FACTOR,  # 16384
    "padded_seq_len": 16384,
    "joint_seq_len": 0,
    "head_dim_q": RAW_PARAMS["head_dim_q_k"],
    "head_dim_k": RAW_PARAMS["head_dim_q_k"],
    "head_dim_v": RAW_PARAMS["head_dim_v"],
    "q_chunk_size": RAW_PARAMS["q_chunk_size"],
    "k_chunk_size": RAW_PARAMS["k_chunk_size"],
}

# =============================================================================
# TENSOR SHAPES
# =============================================================================
FULL_SHAPES = {
    "Q": (1, 64, 16384, 576),
    "K": (1, 1, 16384, 576),
    "V": (1, 64, 16384, 128),
    "joint_Q": (1, 64, 0, 576),
    "joint_K": (1, 1, 0, 576),
    "joint_V": (1, 64, 0, 128),
}

PER_DEVICE_SHAPES = {
    "tt_Q": (1, 32, 4096, 576),
    "tt_K": (1, 1, 4096, 576),  # heads replicated (nhk=1), seq/4
    "tt_V": (1, 32, 4096, 128),
    "persistent_K": (1, 1, 16384, 576),
    "persistent_V": (1, 32, 16384, 128),
}

SHARD_DIMS = {
    "sdpa_input": [2, 1],
    "sdpa_k_input": [2, None],
    "sdpa_joint": [None, 1],
    "kv_output": [None, 1],
    "persistent_k": [None, None],
}

# =============================================================================
# DEVICE LAYOUT
# =============================================================================
DEVICES = ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7"]

DEVICE_COORDS = {
    "D0": (0, 0),
    "D1": (0, 1),
    "D2": (1, 0),
    "D3": (1, 1),
    "D4": (2, 0),
    "D5": (2, 1),
    "D6": (3, 0),
    "D7": (3, 1),
}

# Per-device sequence range (LINEAR slicing — no reordering)
PER_DEVICE_SEQ = SCALED_PARAMS["base_seq_len"] // RP_FACTOR  # 4096

DEVICE_SEQ_RANGES = {
    "D0": (0, 4095),
    "D1": (0, 4095),  # row 0 → ring_id 0
    "D2": (4096, 8191),
    "D3": (4096, 8191),  # row 1 → ring_id 1
    "D4": (8192, 12287),
    "D5": (8192, 12287),  # row 2 → ring_id 2
    "D6": (12288, 16383),
    "D7": (12288, 16383),  # row 3 → ring_id 3
}

DEVICE_HEADS = {
    "D0": (0, 31),
    "D1": (32, 63),
    "D2": (0, 31),
    "D3": (32, 63),
    "D4": (0, 31),
    "D5": (32, 63),
    "D6": (0, 31),
    "D7": (32, 63),
}

# Each device's row position == its ring_index along rp_axis
DEVICE_RING_INDEX = {
    "D0": 0,
    "D1": 0,
    "D2": 1,
    "D3": 1,
    "D4": 2,
    "D5": 2,
    "D6": 3,
    "D7": 3,
}

# =============================================================================
# RING COMMUNICATION
# =============================================================================
RINGS = {
    "ring_0": ["D0", "D2", "D4", "D6"],  # col 0, heads 0-31
    "ring_1": ["D1", "D3", "D5", "D7"],  # col 1, heads 32-63
}


def get_ring_id_sequence(ring_index, ring_size, backward_expected, forward_expected):
    """Simulate RingIdSequencer.get_next_ring_id() for all iterations.

    Identical to the balanced case — the sequencer logic is independent of
    the chunk-reordering scheme. See ring_utils.hpp:25-91.
    """
    received = [0, 0]
    expected = [backward_expected, forward_expected]
    curr_dir = 0
    sequence = []

    for transfer_idx in range(ring_size):
        if transfer_idx == 0:
            sender_ring_id = ring_index
        else:
            received[curr_dir] += 1
            if curr_dir == 1:
                sender_ring_id = (ring_index - received[curr_dir] + ring_size) % ring_size
            else:
                sender_ring_id = (ring_index + received[curr_dir]) % ring_size

        sequence.append(sender_ring_id)

        if transfer_idx == 0:
            if expected[curr_dir] == 0:
                curr_dir = 1 - curr_dir
        else:
            next_dir = 1 - curr_dir
            if received[next_dir] < expected[next_dir]:
                curr_dir = next_dir

    return sequence


def get_ring_id_sequence_for_device(device, ring_size=RP_FACTOR):
    """Return the list of ring_ids each iteration sees on `device` (Linear topology)."""
    ring_index = DEVICE_RING_INDEX[device]
    num_targets_forward = ring_size - 1 - ring_index
    num_targets_backward = ring_index
    forward_writes_expected = num_targets_backward
    backward_writes_expected = num_targets_forward
    return get_ring_id_sequence(ring_index, ring_size, backward_writes_expected, forward_writes_expected)


def ring_id_to_seq_range(ring_id):
    """ring_id (= row in mesh along rp_axis) → global seq range, no reordering."""
    start = ring_id * PER_DEVICE_SEQ
    end = start + PER_DEVICE_SEQ - 1
    return (start, end)


# K/V seq range each device sees per ring iteration (Linear topology, NO reordering)
# Verified against RingIdSequencer for ring_size=4.
RING_ITERATIONS = {}
for _dev in DEVICES:
    _seq = get_ring_id_sequence_for_device(_dev)
    for _it, _rid in enumerate(_seq):
        RING_ITERATIONS[(_dev, _it)] = (_rid, ring_id_to_seq_range(_rid))

# =============================================================================
# COMPUTE GRID (per device)
# =============================================================================
COMPUTE_GRID = (12, 10)
NUM_CORES = COMPUTE_GRID[0] * COMPUTE_GRID[1]  # 120

PER_DEVICE_NH = SCALED_PARAMS["nhq"] // UP_FACTOR  # 32
NUM_Q_CHUNKS_PER_HEAD = PER_DEVICE_SEQ // SCALED_PARAMS["q_chunk_size"]  # 16
TOTAL_Q_CHUNKS = SCALED_PARAMS["b"] * PER_DEVICE_NH * NUM_Q_CHUNKS_PER_HEAD  # 512

# is_balanced=False ⇒ zigzag DISABLED (program_factory.cpp:393)
ENABLE_ZIGZAG_BALANCING = (
    RAW_PARAMS["is_balanced"] and RAW_PARAMS["is_causal"] and NUM_Q_CHUNKS_PER_HEAD % 2 == 0
)  # False

# Distribution (no zigzag): just split TOTAL_Q_CHUNKS across NUM_CORES
CORES_WITH_EXTRA = TOTAL_Q_CHUNKS % NUM_CORES  # 512 % 120 = 32
BASE_CHUNKS_PER_CORE = TOTAL_Q_CHUNKS // NUM_CORES  # 4
EXTRA_CHUNKS = 1
# Sanity: 32*5 + 88*4 = 512 ✓


# =============================================================================
# WORKLOAD ANALYSIS (causal, no balancing → severe imbalance)
# =============================================================================
def causal_work_for_range(start, end_inclusive, total_seq):
    """Work proportional to sum of (q+1) over Q range, normalized to per-row max."""
    work = ((end_inclusive + 1) * (end_inclusive + 2) - start * (start + 1)) // 2
    max_work = (end_inclusive - start + 1) * total_seq
    return work / max_work


DEVICE_WORKLOAD = {}
for _dev in DEVICES:
    _s, _e = DEVICE_SEQ_RANGES[_dev]
    DEVICE_WORKLOAD[_dev] = causal_work_for_range(_s, _e, SCALED_PARAMS["base_seq_len"])


# =============================================================================
# UTILITIES
# =============================================================================
def get_device_for_coord(row, col):
    return f"D{row * 2 + col}"


def get_ring_for_device(device):
    return "ring_0" if device in RINGS["ring_0"] else "ring_1"


def find_core_for_local_q(local_head_id, local_q_chunk_idx):
    """Map (local_head, local_q_chunk) to compute core (no zigzag remap).

    Host distributes flat positions linearly; kernel uses position as q_chunk
    directly (remap_q_index returns linear_index unchanged when use_zigzag=false).
    """
    pos_in_head = local_q_chunk_idx  # identity (no zigzag)
    flat_position = local_head_id * NUM_Q_CHUNKS_PER_HEAD + pos_in_head

    if flat_position < CORES_WITH_EXTRA * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS):
        core_idx = flat_position // (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
        pos_within_core = flat_position % (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
    else:
        remaining = flat_position - CORES_WITH_EXTRA * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
        core_idx = CORES_WITH_EXTRA + remaining // BASE_CHUNKS_PER_CORE
        pos_within_core = remaining % BASE_CHUNKS_PER_CORE

    core_x = core_idx % COMPUTE_GRID[0]
    core_y = core_idx // COMPUTE_GRID[0]

    return {
        "local_head_id": local_head_id,
        "local_q_chunk_idx": local_q_chunk_idx,
        "pos_in_head": pos_in_head,
        "flat_position": flat_position,
        "core_idx": core_idx,
        "core_coord": (core_x, core_y),
        "pos_within_core": pos_within_core,
    }


def find_device_and_core_for_q(head_id, seq_pos):
    """Map global (head_id, seq_pos) of full Q tensor to (device, core).

    No reordering: device row == seq_pos // PER_DEVICE_SEQ.
    """
    device_col = head_id // PER_DEVICE_NH
    local_head_id = head_id % PER_DEVICE_NH

    device_row = seq_pos // PER_DEVICE_SEQ  # 0..3
    local_seq_pos = seq_pos % PER_DEVICE_SEQ
    local_q_chunk_idx = local_seq_pos // SCALED_PARAMS["q_chunk_size"]

    device = get_device_for_coord(device_row, device_col)
    core_info = find_core_for_local_q(local_head_id, local_q_chunk_idx)

    return {
        "device": device,
        "device_row": device_row,
        "device_col": device_col,
        "core_idx": core_info["core_idx"],
        "core_coord": core_info["core_coord"],
        "local_head_id": local_head_id,
        "local_seq_pos": local_seq_pos,
        "local_q_chunk_idx": local_q_chunk_idx,
        "ring_index": DEVICE_RING_INDEX[device],
        "flat_position": core_info["flat_position"],
    }


def print_q_location(head_id, seq_pos):
    info = find_device_and_core_for_q(head_id, seq_pos)
    print(f"Original Q position: head={head_id}, seq={seq_pos}")
    print(
        f"  → Device: {info['device']} (row={info['device_row']}, col={info['device_col']}, ring_idx={info['ring_index']})"
    )
    print(f"  → Core: {info['core_idx']} at grid {info['core_coord']}")
    print(f"  → Local: head={info['local_head_id']}, seq={info['local_seq_pos']}, q_chunk={info['local_q_chunk_idx']}")
    return info


def print_local_q_core(local_head_id, local_q_chunk_idx):
    info = find_core_for_local_q(local_head_id, local_q_chunk_idx)
    print(f"Local Q: head={local_head_id}, q_chunk={local_q_chunk_idx}")
    print(f"  → Flat position: {info['flat_position']} (no zigzag remap)")
    print(f"  → Core: {info['core_idx']} at grid {info['core_coord']}, pos_within_core={info['pos_within_core']}")
    return info


# =============================================================================
# RING ITERATION ANALYSIS
# =============================================================================
def q_chunk_to_global_range(device, local_q_chunk_idx):
    """Local Q chunk on device → global seq range (no reordering)."""
    base = DEVICE_SEQ_RANGES[device][0]
    qcs = SCALED_PARAMS["q_chunk_size"]
    return (base + local_q_chunk_idx * qcs, base + (local_q_chunk_idx + 1) * qcs - 1)


def kv_block_status_for_q(q_global_end, kv_global_start, kv_global_end):
    """Coarse causal status of an entire 4096-token K/V block vs. a Q chunk.

    Returns "full" | "partial" | "skip".
    Within a "partial" block, finer K-chunk-level masking still applies.
    """
    if kv_global_start > q_global_end:
        return "skip"
    if kv_global_end <= q_global_end:
        return "full"
    return "partial"


def analyze_q_chunk_ring_iterations(device, local_q_chunk_idx):
    """Per-iteration K/V block status for a Q chunk.

    Returns the source ring_id, its global seq range, and causal status.
    Without balancing the pattern is simple:
      ring_id < device.ring_index → full
      ring_id == device.ring_index → partial (diagonal)
      ring_id > device.ring_index → skip
    """
    g_start, g_end = q_chunk_to_global_range(device, local_q_chunk_idx)
    result = {
        "device": device,
        "local_q_chunk": local_q_chunk_idx,
        "global_range": (g_start, g_end),
        "iterations": [],
    }
    for ring_iter in range(RP_FACTOR):
        rid, (kv_s, kv_e) = RING_ITERATIONS[(device, ring_iter)]
        status = kv_block_status_for_q(g_end, kv_s, kv_e)
        result["iterations"].append(
            {
                "iteration": ring_iter,
                "source_ring_id": rid,
                "kv_global_range": (kv_s, kv_e),
                "status": status,
            }
        )
    return result


def num_valid_k_chunks_for_q(device, local_q_chunk_idx, kv_block_ring_id):
    """For a Q chunk processing the K block from `kv_block_ring_id`, how many
    of the 32 inner k-chunks (k_chunk_size=128) are non-fully-masked?
    """
    _, q_g_end = q_chunk_to_global_range(device, local_q_chunk_idx)
    kv_s, kv_e = ring_id_to_seq_range(kv_block_ring_id)
    k_chunk = SCALED_PARAMS["k_chunk_size"]
    n_k = (kv_e - kv_s + 1) // k_chunk  # 32
    valid = 0
    for k in range(n_k):
        k_s = kv_s + k * k_chunk
        if k_s <= q_g_end:
            valid += 1
    return valid


if __name__ == "__main__":
    print("Test Configuration Summary (NO BALANCING)")
    print("=" * 60)
    print(f"Mesh: {MESH_SHAPE} ({MESH_SHAPE[0] * MESH_SHAPE[1]} devices)")
    print(f"Per-device seq slice: {PER_DEVICE_SEQ} tokens (one contiguous block)")
    print(f"Compute grid: {COMPUTE_GRID} ({NUM_CORES} cores)")
    print(f"Q chunks per head: {NUM_Q_CHUNKS_PER_HEAD}")
    print(f"Total Q chunks (per device): {TOTAL_Q_CHUNKS}")
    print(f"Zigzag balancing: {ENABLE_ZIGZAG_BALANCING}")
    print(
        f"Distribution: {CORES_WITH_EXTRA} cores get {BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS} chunks, "
        f"{NUM_CORES - CORES_WITH_EXTRA} get {BASE_CHUNKS_PER_CORE}"
    )
    print()
    print("Per-device causal workload (severe imbalance):")
    for d in DEVICES:
        print(f"  {d}: {DEVICE_WORKLOAD[d]:.1%}  (seq {DEVICE_SEQ_RANGES[d]})")

    print()
    print("=" * 60)
    print("Ring iterations (source ring_id → KV global range)")
    print("=" * 60)
    for d in DEVICES:
        seq = get_ring_id_sequence_for_device(d)
        print(f"  {d} (ring_idx={DEVICE_RING_INDEX[d]}): {seq}")

    print()
    print("=" * 60)
    print("Causal status per ring iteration (Q chunk 0 on each device)")
    print("=" * 60)
    for d in DEVICES:
        info = analyze_q_chunk_ring_iterations(d, local_q_chunk_idx=0)
        print(f"  {d} Q-chunk 0 @ {info['global_range']}:")
        for it in info["iterations"]:
            print(
                f"    iter {it['iteration']}: rid={it['source_ring_id']} "
                f"kv={it['kv_global_range']} → {it['status']}"
            )
