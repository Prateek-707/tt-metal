"""
Context for test_mla_sdpa analysis.
Test: test_mla_sdpa[blackhole-balanced-rpxup-4x2-line-1link-pcc_check-no_trace-determinism_check-1-128-1-576-128-seq128k-q_bf16_kv_bf8]
"""

# =============================================================================
# SOURCE FILE REFERENCES
# =============================================================================
SOURCE_FILES = {
    "test_file": "models/demos/deepseek_v3_d_p/tests/op_unit_tests/test_ring_joint_mla.py",
    "utils": "models/demos/deepseek_v3_d_p/tt/mla/utils.py",
    "program_factory": "ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp",
    "sdpa_config": "ttnn/cpp/ttnn/operations/transformer/sdpa_config.hpp",
}

LINE_REFS = {
    "test_mla_sdpa": "test_ring_joint_mla.py:531",
    "run_ring_joint_sdpa": "test_ring_joint_mla.py:68",
    "parametrize_decorators": "test_ring_joint_mla.py:477-529",
    "sdpa_input_shard_dims": "test_ring_joint_mla.py:248-250",
    "sdpa_k_input_shard_dims": "test_ring_joint_mla.py:256-261",
    "kv_shard_dims": "test_ring_joint_mla.py:123-125",
    "ag_output_shapes": "test_ring_joint_mla.py:143-144",
    "balanced_reorder_apply": "test_ring_joint_mla.py:221-226",
    "ring_joint_sdpa_call": "test_ring_joint_mla.py:348",
    "create_balanced_chunk_order": "mla/utils.py:11",
    "enable_zigzag_balancing": "ring_joint_sdpa_program_factory.cpp:393",
    "zigzag_distribution": "ring_joint_sdpa_program_factory.cpp:830-840",
    "core_work_assignment": "ring_joint_sdpa_program_factory.cpp:853-895",
    "ring_algorithm_comment": "ring_joint_sdpa_program_factory.cpp:48-88",
}

# =============================================================================
# TEST PARAMETERS
# =============================================================================
# Raw pytest parameters (before scaling)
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
    "is_balanced": True,
    "is_causal": True,
}

# Mesh configuration
MESH_SHAPE = (4, 2)  # 4x2 mesh, 8 devices total
PRODUCTION_SHAPE = (32, 4)  # Reference production shape

# Derived/scaled parameters
RP_FACTOR = MESH_SHAPE[RAW_PARAMS["rp_axis"]]  # 4
UP_FACTOR = MESH_SHAPE[RAW_PARAMS["up_axis"]]  # 2

SCALED_PARAMS = {
    "b": 1,
    "nhq": (RAW_PARAMS["nhq_v"] // PRODUCTION_SHAPE[1]) * UP_FACTOR,  # 64
    "nhk": 1,
    "nhv": (RAW_PARAMS["nhq_v"] // PRODUCTION_SHAPE[1]) * UP_FACTOR,  # 64
    "base_seq_len": (RAW_PARAMS["seq_len"] // PRODUCTION_SHAPE[0]) * RP_FACTOR,  # 16384
    "padded_seq_len": 16384,  # No padding needed (divisible by TILE_SIZE * RP_FACTOR)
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
# Full tensors (before sharding)
FULL_SHAPES = {
    "Q": (1, 64, 16384, 576),
    "K": (1, 1, 16384, 576),
    "V": (1, 64, 16384, 128),
    "joint_Q": (1, 64, 0, 576),
    "joint_K": (1, 1, 0, 576),
    "joint_V": (1, 64, 0, 128),
}

# Per-device shapes (after sharding)
PER_DEVICE_SHAPES = {
    "tt_Q": (1, 32, 4096, 576),  # heads/2, seq/4
    "tt_K": (1, 1, 4096, 576),  # heads replicated (nhk=1), seq/4
    "tt_V": (1, 32, 4096, 128),  # heads/2, seq/4
    "persistent_K": (1, 1, 16384, 576),  # full seq, replicated
    "persistent_V": (1, 32, 16384, 128),  # full seq, heads/2
}

# Sharding dimensions: [rp_axis_dim, up_axis_dim] where value is tensor dim to shard
SHARD_DIMS = {
    "sdpa_input": [2, 1],  # Q, V: seq on rp, heads on up
    "sdpa_k_input": [2, None],  # K: seq on rp, replicated on up (nhk=1)
    "sdpa_joint": [None, 1],  # Joint: heads on up only
    "kv_output": [None, 1],  # AG output: replicated on rp, heads on up
    "persistent_k": [None, None],  # K buf replicated (nhk=1)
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

# Sequence ranges per device (after balanced reordering)
# chunk_order = [0, 7, 1, 6, 2, 5, 3, 4]
CHUNK_ORDER = [0, 7, 1, 6, 2, 5, 3, 4]
CHUNK_SIZE = 2048  # 16384 / 8 chunks

DEVICE_CHUNKS = {
    "D0": (0, 7),
    "D1": (0, 7),  # row 0: chunks 0,7
    "D2": (1, 6),
    "D3": (1, 6),  # row 1: chunks 1,6
    "D4": (2, 5),
    "D5": (2, 5),  # row 2: chunks 2,5
    "D6": (3, 4),
    "D7": (3, 4),  # row 3: chunks 3,4
}


def chunk_to_tokens(chunk_id):
    """Convert original chunk ID to token range."""
    return (chunk_id * CHUNK_SIZE, (chunk_id + 1) * CHUNK_SIZE - 1)


DEVICE_TOKEN_RANGES = {dev: [chunk_to_tokens(c) for c in chunks] for dev, chunks in DEVICE_CHUNKS.items()}

# Head ranges per device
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

# =============================================================================
# RING COMMUNICATION
# =============================================================================
RINGS = {
    "ring_0": ["D0", "D2", "D4", "D6"],  # col 0, heads 0-31
    "ring_1": ["D1", "D3", "D5", "D7"],  # col 1, heads 32-63
}


def get_ring_id_sequence(ring_index, ring_size, backward_expected, forward_expected):
    """
    Simulate RingIdSequencer.get_next_ring_id() for all iterations.

    Matches the C++ implementation in:
      sdpa/device/kernels/dataflow/ring_utils.hpp:25-91

    For Linear topology:
      - Devices at start of line (ring_index=0): all backward
      - Devices at end of line (ring_index=ring_size-1): all forward
      - Middle devices: alternate directions
    """
    received = [0, 0]  # [backward, forward]
    expected = [backward_expected, forward_expected]
    curr_dir = 0
    sequence = []

    for transfer_idx in range(ring_size):
        if transfer_idx == 0:
            sender_ring_id = ring_index
        else:
            received[curr_dir] += 1
            if curr_dir == 1:  # forward direction
                sender_ring_id = (ring_index - received[curr_dir] + ring_size) % ring_size
            else:  # backward direction
                sender_ring_id = (ring_index + received[curr_dir]) % ring_size

        sequence.append(sender_ring_id)

        # Direction switch
        if transfer_idx == 0:
            if expected[curr_dir] == 0:
                curr_dir = 1 - curr_dir
        else:
            next_dir = 1 - curr_dir
            if received[next_dir] < expected[next_dir]:
                curr_dir = next_dir

    return sequence


def get_ring_iterations_for_device(ring_index, ring_size=RP_FACTOR):
    """
    Get the K/V chunk processing order for a device in Linear topology.

    Returns list of (ring_id, chunks) tuples for each iteration.
    """
    # For Linear topology (from program_factory.cpp lines 148-150)
    num_targets_forward = ring_size - 1 - ring_index
    num_targets_backward = ring_index
    forward_writes_expected = num_targets_backward
    backward_writes_expected = num_targets_forward

    seq = get_ring_id_sequence(ring_index, ring_size, backward_writes_expected, forward_writes_expected)

    # Map ring_id to chunks
    chunk_map = {0: (0, 7), 1: (1, 6), 2: (2, 5), 3: (3, 4)}
    return [(rid, chunk_map[rid]) for rid in seq]


# K/V chunks each device processes at each ring iteration (Linear topology)
# Verified against RingIdSequencer implementation in ring_utils.hpp
# Pattern: direction-alternating based on position in line
RING_ITERATIONS = {
    # Ring 0 (col 0): D0-D2-D4-D6
    # D0 (start): all backward → processes ring_ids [0,1,2,3]
    ("D0", 0): (0, 7),
    ("D0", 1): (1, 6),
    ("D0", 2): (2, 5),
    ("D0", 3): (3, 4),
    # D2 (middle): alternates → ring_ids [1,2,0,3]
    ("D2", 0): (1, 6),
    ("D2", 1): (2, 5),
    ("D2", 2): (0, 7),
    ("D2", 3): (3, 4),
    # D4 (middle): alternates → ring_ids [2,3,1,0]
    ("D4", 0): (2, 5),
    ("D4", 1): (3, 4),
    ("D4", 2): (1, 6),
    ("D4", 3): (0, 7),
    # D6 (end): all forward → ring_ids [3,2,1,0]
    ("D6", 0): (3, 4),
    ("D6", 1): (2, 5),
    ("D6", 2): (1, 6),
    ("D6", 3): (0, 7),
    # Ring 1 (col 1): D1-D3-D5-D7 - same pattern
    ("D1", 0): (0, 7),
    ("D1", 1): (1, 6),
    ("D1", 2): (2, 5),
    ("D1", 3): (3, 4),
    ("D3", 0): (1, 6),
    ("D3", 1): (2, 5),
    ("D3", 2): (0, 7),
    ("D3", 3): (3, 4),
    ("D5", 0): (2, 5),
    ("D5", 1): (3, 4),
    ("D5", 2): (1, 6),
    ("D5", 3): (0, 7),
    ("D7", 0): (3, 4),
    ("D7", 1): (2, 5),
    ("D7", 2): (1, 6),
    ("D7", 3): (0, 7),
}

# =============================================================================
# COMPUTE GRID (per device)
# =============================================================================
COMPUTE_GRID = (12, 10)  # sdpa_compute_grid
NUM_CORES = COMPUTE_GRID[0] * COMPUTE_GRID[1]  # 120

# Q distribution (per device)
# Per-device: Q shape is (1, 32, 4096, 576) - 32 heads, 4096 seq
PER_DEVICE_NH = SCALED_PARAMS["nhq"] // UP_FACTOR  # 64 / 2 = 32 heads per device
PER_DEVICE_SEQ = SCALED_PARAMS["base_seq_len"] // RP_FACTOR  # 16384 / 4 = 4096 seq per device
NUM_Q_CHUNKS_PER_HEAD = PER_DEVICE_SEQ // SCALED_PARAMS["q_chunk_size"]  # 4096 / 256 = 16
TOTAL_Q_CHUNKS = SCALED_PARAMS["b"] * PER_DEVICE_NH * NUM_Q_CHUNKS_PER_HEAD  # 1 * 32 * 16 = 512

# Zigzag balancing (enabled: is_balanced && is_causal && num_q_chunks % 2 == 0)
ENABLE_ZIGZAG_BALANCING = (
    RAW_PARAMS["is_balanced"] and RAW_PARAMS["is_causal"] and NUM_Q_CHUNKS_PER_HEAD % 2 == 0
)  # True

# Distribution with zigzag
if ENABLE_ZIGZAG_BALANCING:
    TOTAL_PAIRS = TOTAL_Q_CHUNKS // 2  # 256
    CORES_WITH_EXTRA = TOTAL_PAIRS % NUM_CORES  # 16
    BASE_CHUNKS_PER_CORE = (TOTAL_PAIRS // NUM_CORES) * 2  # 4
    EXTRA_CHUNKS = 2
else:
    CORES_WITH_EXTRA = TOTAL_Q_CHUNKS % NUM_CORES  # 32
    BASE_CHUNKS_PER_CORE = TOTAL_Q_CHUNKS // NUM_CORES  # 4
    EXTRA_CHUNKS = 1


# =============================================================================
# BALANCED WORKLOAD ANALYSIS
# =============================================================================
def causal_work_per_chunk(chunk_id):
    """Approximate causal attention work for a chunk (relative to full work)."""
    start = chunk_id * CHUNK_SIZE
    end = start + CHUNK_SIZE
    # Each token j attends to tokens 0..j
    work = (end * (end + 1) // 2) - (start * (start + 1) // 2)
    max_work = CHUNK_SIZE * SCALED_PARAMS["base_seq_len"]
    return work / max_work


# Per-device workload (with balanced reordering)
DEVICE_WORKLOAD = {}
for dev, chunks in DEVICE_CHUNKS.items():
    total = sum(causal_work_per_chunk(c) for c in chunks)
    DEVICE_WORKLOAD[dev] = total


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def get_device_for_coord(row, col):
    """Get device name from mesh coordinates."""
    return f"D{row * 2 + col}"


def get_ring_for_device(device):
    """Get which ring a device belongs to."""
    return "ring_0" if device in RINGS["ring_0"] else "ring_1"


def get_kv_source_at_iteration(device, iteration):
    """Get which device's K/V data a device processes at given iteration."""
    ring = RINGS[get_ring_for_device(device)]
    device_idx = ring.index(device)
    source_idx = (device_idx - iteration) % len(ring)
    return ring[source_idx]


def decode_flat_q_chunk(flat_idx):
    """Decode flat Q chunk index to (batch, head, q_chunk_idx)."""
    head_idx = flat_idx // NUM_Q_CHUNKS_PER_HEAD
    q_idx = flat_idx % NUM_Q_CHUNKS_PER_HEAD
    batch = head_idx // SCALED_PARAMS["nhq"]
    head = head_idx % SCALED_PARAMS["nhq"]
    return batch, head, q_idx


def q_chunk_to_linear_pos(q_chunk_idx, num_q_chunks):
    """
    Convert actual q_chunk_idx to linear position (inverse of zigzag).

    The kernel applies zigzag remapping: linear_pos -> q_chunk
    This function inverts that: q_chunk -> linear_pos

    Zigzag mapping (kernel-side):
      - Even positions (0, 2, 4, ...) map to forward q_chunks: 0, 1, 2, ...
      - Odd positions (1, 3, 5, ...) map to backward q_chunks: N-1, N-2, ...

    Inverse:
      - q_chunk < N/2: came from even position, pos = q_chunk * 2
      - q_chunk >= N/2: came from odd position, pos = (N - 1 - q_chunk) * 2 + 1
    """
    half = num_q_chunks // 2
    if q_chunk_idx < half:
        return q_chunk_idx * 2
    else:
        return (num_q_chunks - 1 - q_chunk_idx) * 2 + 1


def linear_pos_to_q_chunk(linear_pos, num_q_chunks):
    """
    Convert linear position to actual q_chunk_idx (zigzag mapping).

    Matches kernel's linear_to_zigzag() in q_chunk_remapping.hpp.
    """
    if linear_pos % 2 == 0:
        return linear_pos // 2
    else:
        return num_q_chunks - 1 - (linear_pos // 2)


def find_core_for_local_q(local_head_id, local_q_chunk_idx):
    """
    Given a local (head_id, q_chunk_idx) on a device, find which core processes it.

    IMPORTANT: Host distributes "linear positions" to cores, not actual q_chunk indices.
    The kernel applies zigzag remapping at runtime: position -> q_chunk.
    This function inverts that to find which core owns a given q_chunk.

    Args:
        local_head_id: Head index local to device (0 to PER_DEVICE_NH-1, i.e. 0-31)
        local_q_chunk_idx: Q chunk index local to device (0 to NUM_Q_CHUNKS_PER_HEAD-1, i.e. 0-15)

    Returns:
        dict with core_idx, core_coord, position info, and zigzag details
    """
    if ENABLE_ZIGZAG_BALANCING:
        # Convert q_chunk to the linear position that maps to it
        pos_in_head = q_chunk_to_linear_pos(local_q_chunk_idx, NUM_Q_CHUNKS_PER_HEAD)
    else:
        pos_in_head = local_q_chunk_idx

    # Flat position = head * num_q_chunks + position_in_head
    flat_position = local_head_id * NUM_Q_CHUNKS_PER_HEAD + pos_in_head

    result = {
        "local_head_id": local_head_id,
        "local_q_chunk_idx": local_q_chunk_idx,
        "pos_in_head": pos_in_head,
        "flat_position": flat_position,
    }

    # Host distributes positions linearly to cores
    # Distribution: first CORES_WITH_EXTRA cores get extra chunks
    if flat_position < CORES_WITH_EXTRA * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS):
        core_idx = flat_position // (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
        pos_within_core = flat_position % (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
    else:
        remaining = flat_position - CORES_WITH_EXTRA * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
        core_idx = CORES_WITH_EXTRA + remaining // BASE_CHUNKS_PER_CORE
        pos_within_core = remaining % BASE_CHUNKS_PER_CORE

    # Core coordinates in grid (x varies fastest)
    core_x = core_idx % COMPUTE_GRID[0]
    core_y = core_idx // COMPUTE_GRID[0]

    result["core_idx"] = core_idx
    result["core_coord"] = (core_x, core_y)
    result["pos_within_core"] = pos_within_core

    if ENABLE_ZIGZAG_BALANCING:
        result["is_light_chunk"] = local_q_chunk_idx < NUM_Q_CHUNKS_PER_HEAD // 2

    return result


def find_device_and_core_for_q(head_id, seq_pos):
    """
    Given an original (head_id, seq_pos) in the full Q tensor,
    find which device and core processes it.

    Args:
        head_id: Head index in full tensor (0-63)
        seq_pos: Sequence position in full tensor (0-16383)

    Returns:
        dict with device, core_idx, core_coord, and additional info
    """
    # Step 1: Determine device column from head_id
    # Heads 0-31 → col 0, Heads 32-63 → col 1
    device_col = head_id // PER_DEVICE_NH  # 0 or 1
    local_head_id = head_id % PER_DEVICE_NH  # 0-31

    # Step 2: Determine which original chunk this seq_pos belongs to
    original_chunk_id = seq_pos // CHUNK_SIZE  # 0-7
    pos_within_chunk = seq_pos % CHUNK_SIZE

    # Step 3: Find which device row has this chunk (after balanced reordering)
    # chunk_order = [0, 7, 1, 6, 2, 5, 3, 4]
    # Row 0 gets positions 0,1 → chunks 0,7
    # Row 1 gets positions 2,3 → chunks 1,6
    # Row 2 gets positions 4,5 → chunks 2,5
    # Row 3 gets positions 6,7 → chunks 3,4
    reordered_pos = CHUNK_ORDER.index(original_chunk_id)
    device_row = reordered_pos // 2  # Each row gets 2 reordered positions
    pos_within_device = reordered_pos % 2  # 0 or 1 (which of the 2 chunks on this device)

    # Step 4: Get device name
    device = get_device_for_coord(device_row, device_col)

    # Step 5: Calculate local sequence position on this device
    # Device has 4096 seq positions (2 chunks of 2048 each)
    # First chunk is at positions 0-2047, second at 2048-4095
    local_seq_pos = pos_within_device * CHUNK_SIZE + pos_within_chunk

    # Step 6: Calculate local Q chunk index
    local_q_chunk_idx = local_seq_pos // SCALED_PARAMS["q_chunk_size"]  # 0-15

    # Step 7: Use find_core_for_local_q for core mapping (handles zigzag correctly)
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
        "original_chunk_id": original_chunk_id,
        "reordered_pos": reordered_pos,
        "flat_position": core_info["flat_position"],
    }


def print_q_location(head_id, seq_pos):
    """Pretty print the location of a Q position."""
    info = find_device_and_core_for_q(head_id, seq_pos)
    print(f"Original Q position: head={head_id}, seq={seq_pos}")
    print(f"  → Device: {info['device']} (row={info['device_row']}, col={info['device_col']})")
    print(f"  → Core: {info['core_idx']} at grid position {info['core_coord']}")
    print(f"  → Local: head={info['local_head_id']}, seq={info['local_seq_pos']}, q_chunk={info['local_q_chunk_idx']}")
    print(f"  → Original chunk: {info['original_chunk_id']} → reordered pos: {info['reordered_pos']}")
    return info


def print_local_q_core(local_head_id, local_q_chunk_idx):
    """Pretty print which core processes a local Q chunk."""
    info = find_core_for_local_q(local_head_id, local_q_chunk_idx)
    print(f"Local Q: head={local_head_id}, q_chunk={local_q_chunk_idx}")
    if ENABLE_ZIGZAG_BALANCING:
        light_heavy = "light" if info["is_light_chunk"] else "heavy"
        print(f"  → Zigzag: q_chunk {local_q_chunk_idx} ({light_heavy}) → position {info['pos_in_head']}")
    print(f"  → Flat position: {info['flat_position']}")
    print(f"  → Core: {info['core_idx']} at grid {info['core_coord']}, pos_within_core={info['pos_within_core']}")
    return info


# =============================================================================
# RING ITERATION ANALYSIS UTILITIES
# =============================================================================
def local_to_global_pos(local_pos, device_chunks):
    """
    Convert local sequence position on a device to global position.

    Args:
        local_pos: Position within device's sequence shard (0 to PER_DEVICE_SEQ-1)
        device_chunks: Tuple of (chunk_early, chunk_late) that device owns

    Returns:
        Global sequence position (0 to GLOBAL_SEQ-1)
    """
    c_early, c_late = device_chunks
    if local_pos < CHUNK_SIZE:
        # First half: from early chunk
        return c_early * CHUNK_SIZE + local_pos
    else:
        # Second half: from late chunk
        return c_late * CHUNK_SIZE + (local_pos - CHUNK_SIZE)


def q_chunk_to_local_range(q_chunk_idx):
    """Convert local Q chunk index to local position range."""
    q_chunk_size = SCALED_PARAMS["q_chunk_size"]
    start = q_chunk_idx * q_chunk_size
    end = (q_chunk_idx + 1) * q_chunk_size - 1
    return (start, end)


def q_chunk_to_global_range(q_chunk_idx, device_chunks):
    """
    Convert local Q chunk index to global position range.

    Args:
        q_chunk_idx: Q chunk index local to device (0 to NUM_Q_CHUNKS_PER_HEAD-1)
        device_chunks: Tuple of (chunk_early, chunk_late) that device owns

    Returns:
        Tuple of (global_start, global_end) positions
    """
    local_start, local_end = q_chunk_to_local_range(q_chunk_idx)
    global_start = local_to_global_pos(local_start, device_chunks)
    global_end = local_to_global_pos(local_end, device_chunks)
    return (global_start, global_end)


def get_kv_chunk_status_for_q(q_global_end, kv_chunk_id):
    """
    Determine if a K/V chunk is valid for a Q position (causal masking).

    Args:
        q_global_end: Last global position of the Q chunk
        kv_chunk_id: K/V chunk ID (0-7)

    Returns:
        "full", "partial", or "skip"
    """
    kv_start = kv_chunk_id * CHUNK_SIZE
    kv_end = (kv_chunk_id + 1) * CHUNK_SIZE - 1

    if kv_start > q_global_end:
        return "skip"  # All K/V positions are after max Q position
    elif kv_end <= q_global_end:
        return "full"  # All K/V positions are valid
    else:
        return "partial"  # Some K/V positions are masked


def analyze_q_chunk_ring_iterations(device, local_q_chunk_idx):
    """
    Analyze which K/V chunks contribute to a Q chunk across all ring iterations.

    Returns dict with iteration details including which K/V chunks are used.
    """
    device_chunks = DEVICE_CHUNKS[device]
    global_start, global_end = q_chunk_to_global_range(local_q_chunk_idx, device_chunks)

    result = {
        "device": device,
        "local_q_chunk": local_q_chunk_idx,
        "global_range": (global_start, global_end),
        "iterations": [],
    }

    for ring_iter in range(RP_FACTOR):
        kv_chunks = RING_ITERATIONS[(device, ring_iter)]
        iter_info = {
            "iteration": ring_iter,
            "kv_chunks": kv_chunks,
            "kv_status": {},
        }
        for kv_c in kv_chunks:
            status = get_kv_chunk_status_for_q(global_end, kv_c)
            iter_info["kv_status"][kv_c] = status
        result["iterations"].append(iter_info)

    return result


if __name__ == "__main__":
    print("Test Configuration Summary")
    print("=" * 60)
    print(f"Mesh: {MESH_SHAPE} ({MESH_SHAPE[0] * MESH_SHAPE[1]} devices)")
    print(f"Full tensor: nhq={SCALED_PARAMS['nhq']}, seq={SCALED_PARAMS['base_seq_len']}")
    print(f"Per-device: nhq={PER_DEVICE_NH}, seq={PER_DEVICE_SEQ}")
    print(f"Per-device Q shape: {PER_DEVICE_SHAPES['tt_Q']}")
    print(f"Compute grid: {COMPUTE_GRID} ({NUM_CORES} cores)")
    print(f"Q chunks per head: {NUM_Q_CHUNKS_PER_HEAD}")
    print(f"Total Q chunks (per device): {TOTAL_Q_CHUNKS}")
    print(f"Zigzag balancing: {ENABLE_ZIGZAG_BALANCING}")
    print(f"Chunks per core: {BASE_CHUNKS_PER_CORE} (+ {EXTRA_CHUNKS} for {CORES_WITH_EXTRA} cores)")
    print()
    print("Device workload (causal attention, with balancing):")
    for dev in DEVICES:
        print(f"  {dev}: {DEVICE_WORKLOAD[dev]:.1%}")

    print()
    print("=" * 60)
    print("Example: find_device_and_core_for_q()")
    print("=" * 60)
    print()

    # Test cases covering different regions
    test_cases = [
        (0, 0),  # Head 0, seq 0 → chunk 0 → D0/D1
        (0, 100),  # Head 0, seq 100 → chunk 0
        (0, 14500),  # Head 0, seq 14500 → chunk 7 → D0/D1
        (32, 0),  # Head 32, seq 0 → chunk 0, but col 1 → D1
        (32, 14500),  # Head 32, seq 14500 → chunk 7, col 1 → D1
        (0, 2048),  # Head 0, seq 2048 → chunk 1 → D2/D3
        (0, 8192),  # Head 0, seq 8192 → chunk 4 → D6/D7
        (31, 4000),  # Head 31, seq 4000 → chunk 1
        (63, 16000),  # Head 63, seq 16000 → chunk 7,
        (0, 8 * 256 + 1),
    ]

    for head_id, seq_pos in test_cases:
        print_q_location(head_id, seq_pos)
        print()

    print()
    print("=" * 60)
    print("Example: find_core_for_local_q()")
    print("=" * 60)
    print()

    # Test cases for local Q chunk to core mapping
    # With zigzag, paired chunks should map to same core:
    #   q_chunk 0 (light) pairs with q_chunk 15 (heavy) → positions 0,1
    #   q_chunk 1 (light) pairs with q_chunk 14 (heavy) → positions 2,3
    local_test_cases = [
        # Zigzag pairs - these should land on same core
        (0, 0),  # Head 0, q_chunk 0 (light) → pos 0
        (0, 15),  # Head 0, q_chunk 15 (heavy) → pos 1
        (0, 1),  # Head 0, q_chunk 1 (light) → pos 2
        (0, 14),  # Head 0, q_chunk 14 (heavy) → pos 3
        (0, 7),  # Head 0, q_chunk 7 (light) → pos 14
        (0, 8),  # Head 0, q_chunk 8 (heavy) → pos 15
        # Different heads
        (31, 0),  # Last head, first Q chunk
        (31, 15),  # Last head, last Q chunk
    ]

    print("Verifying zigzag pairing: q_chunks 0,15 and 1,14 should pair on same core")
    print()
    for local_head, local_q in local_test_cases:
        print_local_q_core(local_head, local_q)
        print()
