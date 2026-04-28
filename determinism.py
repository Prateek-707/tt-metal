"""
Determinism debugging tools for ring joint SDPA.
Uses context.py for test configuration and mapping utilities.
"""

import torch
from pathlib import Path
from collections import defaultdict

# Import configuration from context.py
from context import (
    SCALED_PARAMS,
    PER_DEVICE_NH,
    PER_DEVICE_SEQ,
    NUM_Q_CHUNKS_PER_HEAD,
    CHUNK_SIZE,
    CHUNK_ORDER,
    RP_FACTOR,
    UP_FACTOR,
    find_core_for_local_q,
    find_device_and_core_for_q,
    q_chunk_to_linear_pos,
)

# Output tensor shape: [batch, heads, seq, head_dim_v]
# After reverse_reorder, seq is in original order

DUMP_DIR = Path("sdpa_determinism_debug")


def load_diff_mask(dump_dir=DUMP_DIR):
    """Load the diff_mask tensor."""
    path = dump_dir / "diff_mask_iter1.pt"
    return torch.load(path)


def load_tensors(dump_dir=DUMP_DIR):
    """Load all debug tensors."""
    return {
        "diff_mask": torch.load(dump_dir / "diff_mask_iter1.pt"),
        "expected": torch.load(dump_dir / "expected_output_iter0.pt"),
        "actual": torch.load(dump_dir / "tt_out_iter1.pt"),
    }


def analyze_diff_mask(diff_mask):
    """
    Analyze diff_mask to find affected positions.

    diff_mask shape: [batch, heads, seq, head_dim_v]
    After reverse_reorder, seq is in ORIGINAL order (not kernel order).
    """
    print(f"diff_mask shape: {diff_mask.shape}")
    print(f"diff_mask dtype: {diff_mask.dtype}")

    total_diffs = diff_mask.sum().item()
    print(f"Total differing elements: {total_diffs:,}")

    if total_diffs == 0:
        print("No differences found!")
        return {}

    # Find which dimensions have differences
    batch_size, num_heads, seq_len, head_dim = diff_mask.shape

    # Aggregate by head
    diffs_per_head = diff_mask.sum(dim=(0, 2, 3))  # [num_heads]
    affected_heads = torch.where(diffs_per_head > 0)[0].tolist()
    print(f"\nAffected heads: {affected_heads}")

    results = {
        "total_diffs": total_diffs,
        "shape": list(diff_mask.shape),
        "affected_heads": affected_heads,
        "head_details": {},
    }

    for head_id in affected_heads:
        head_mask = diff_mask[0, head_id]  # [seq, head_dim]
        head_diffs = head_mask.sum().item()

        # Find affected seq positions
        seq_has_diff = head_mask.any(dim=1)  # [seq]
        affected_seq = torch.where(seq_has_diff)[0].tolist()

        # Map head to UP device
        up_device = head_id // PER_DEVICE_NH
        local_head = head_id % PER_DEVICE_NH

        print(f"\nHead {head_id} (UP device {up_device}, local head {local_head}):")
        print(f"  Differing elements: {head_diffs:,}")
        print(f"  Affected seq positions: {len(affected_seq)}")

        if affected_seq:
            print(f"  Seq range: [{min(affected_seq)}, {max(affected_seq)}]")

        results["head_details"][head_id] = {
            "up_device": up_device,
            "local_head": local_head,
            "diff_count": head_diffs,
            "affected_seq_positions": affected_seq,
        }

    return results


def map_seq_to_devices(seq_positions, head_id):
    """
    Map original sequence positions to devices and cores.

    seq_positions: list of original seq indices (after reverse_reorder)
    head_id: global head index

    Returns dict mapping (device, core) -> list of positions
    """
    device_core_map = defaultdict(list)

    for seq_pos in seq_positions:
        info = find_device_and_core_for_q(head_id, seq_pos)
        key = (info["device"], info["core_idx"])
        device_core_map[key].append(
            {
                "original_seq": seq_pos,
                "local_seq": info["local_seq_pos"],
                "local_q_chunk": info["local_q_chunk_idx"],
                "original_chunk": info["original_chunk_id"],
            }
        )

    return dict(device_core_map)


def analyze_affected_devices(results):
    """
    For each affected head, map seq positions to devices and cores.
    """
    print("\n" + "=" * 60)
    print("DEVICE AND CORE ANALYSIS")
    print("=" * 60)

    device_summary = defaultdict(lambda: {"heads": set(), "positions": 0, "q_chunks": set()})

    for head_id, details in results.get("head_details", {}).items():
        seq_positions = details["affected_seq_positions"]
        if not seq_positions:
            continue

        print(f"\nHead {head_id} (UP={details['up_device']}, local={details['local_head']}):")

        device_core_map = map_seq_to_devices(seq_positions, head_id)

        for (device, core_idx), positions in sorted(device_core_map.items()):
            q_chunks = set(p["local_q_chunk"] for p in positions)
            orig_chunks = set(p["original_chunk"] for p in positions)

            print(f"  {device} core {core_idx}: {len(positions)} positions")
            print(f"    Q chunks (local): {sorted(q_chunks)}")
            print(f"    Original chunks: {sorted(orig_chunks)}")

            # Update summary
            device_summary[device]["heads"].add(head_id)
            device_summary[device]["positions"] += len(positions)
            device_summary[device]["q_chunks"].update(q_chunks)

    print("\n" + "-" * 60)
    print("SUMMARY BY DEVICE")
    print("-" * 60)

    for device in sorted(device_summary.keys()):
        info = device_summary[device]
        print(f"{device}:")
        print(f"  Affected heads: {sorted(info['heads'])}")
        print(f"  Total affected positions: {info['positions']}")
        print(f"  Q chunks involved: {sorted(info['q_chunks'])}")

    return dict(device_summary)


def analyze_core_work(core_idx, local_head_id=None):
    """
    Analyze what work a specific core does.

    Core assignment: cores get positions (not q_chunks) assigned linearly.
    Kernel remaps position -> q_chunk via zigzag.
    """
    from context import (
        COMPUTE_GRID,
        NUM_CORES,
        TOTAL_Q_CHUNKS,
        BASE_CHUNKS_PER_CORE,
        EXTRA_CHUNKS,
        CORES_WITH_EXTRA,
        ENABLE_ZIGZAG_BALANCING,
        linear_pos_to_q_chunk,
    )

    print(f"\n{'=' * 60}")
    print(f"CORE {core_idx} WORK ANALYSIS")
    print(f"{'=' * 60}")

    # Find position range for this core
    if core_idx < CORES_WITH_EXTRA:
        start_pos = core_idx * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
        num_positions = BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS
    else:
        start_pos = (
            CORES_WITH_EXTRA * (BASE_CHUNKS_PER_CORE + EXTRA_CHUNKS)
            + (core_idx - CORES_WITH_EXTRA) * BASE_CHUNKS_PER_CORE
        )
        num_positions = BASE_CHUNKS_PER_CORE

    print(f"Core {core_idx} gets {num_positions} positions: [{start_pos}, {start_pos + num_positions - 1}]")

    # Decode each position to (head, q_chunk)
    positions_info = []
    for pos in range(start_pos, start_pos + num_positions):
        head_idx = pos // NUM_Q_CHUNKS_PER_HEAD
        pos_in_head = pos % NUM_Q_CHUNKS_PER_HEAD

        if ENABLE_ZIGZAG_BALANCING:
            q_chunk = linear_pos_to_q_chunk(pos_in_head, NUM_Q_CHUNKS_PER_HEAD)
        else:
            q_chunk = pos_in_head

        is_heavy = q_chunk >= NUM_Q_CHUNKS_PER_HEAD // 2
        positions_info.append(
            {
                "flat_pos": pos,
                "head": head_idx,
                "pos_in_head": pos_in_head,
                "q_chunk": q_chunk,
                "is_heavy": is_heavy,
            }
        )

    # Group by head
    by_head = defaultdict(list)
    for info in positions_info:
        by_head[info["head"]].append(info)

    print(f"\nHeads processed by core {core_idx}:")
    for head, chunks in sorted(by_head.items()):
        q_chunks = [c["q_chunk"] for c in chunks]
        heavy = [c["q_chunk"] for c in chunks if c["is_heavy"]]
        light = [c["q_chunk"] for c in chunks if not c["is_heavy"]]
        print(f"  Head {head}: q_chunks {sorted(q_chunks)} (light: {sorted(light)}, heavy: {sorted(heavy)})")

    # If specific head requested, show detail
    if local_head_id is not None and local_head_id in by_head:
        print(f"\nDetail for head {local_head_id}:")
        for info in by_head[local_head_id]:
            print(
                f"  pos_in_head={info['pos_in_head']} -> q_chunk={info['q_chunk']} ({'HEAVY' if info['is_heavy'] else 'light'})"
            )

    return by_head


def analyze_ring_iteration_for_chunk(device, original_chunk):
    """
    Determine which ring iteration processes a given original chunk on a device.
    """
    from context import RING_ITERATIONS, DEVICE_CHUNKS

    print(f"\n{'=' * 60}")
    print(f"RING ITERATION ANALYSIS: {device}, original chunk {original_chunk}")
    print(f"{'=' * 60}")

    # What chunks does this device own locally?
    local_chunks = DEVICE_CHUNKS[device]
    print(f"{device} local chunks: {local_chunks}")

    # Find which iteration processes original_chunk
    for iteration in range(4):
        chunks_at_iter = RING_ITERATIONS.get((device, iteration))
        if chunks_at_iter and original_chunk in chunks_at_iter:
            print(f"Original chunk {original_chunk} is processed at iteration {iteration}")
            print(f"  Chunks at iter {iteration}: {chunks_at_iter}")

            # Is this local or received?
            if original_chunk in local_chunks:
                print(f"  Source: LOCAL (this device's own data)")
            else:
                # Find which device owns this chunk
                for d, chunks in DEVICE_CHUNKS.items():
                    if original_chunk in chunks:
                        print(f"  Source: RECEIVED from {d}")
                        break

            return iteration

    print(f"Chunk {original_chunk} not found in {device}'s iteration schedule!")
    return None


def main():
    """Main analysis entry point."""
    print("Loading diff_mask...")
    diff_mask = load_diff_mask()

    print("\n" + "=" * 60)
    print("STEP 1: DIFF MASK ANALYSIS")
    print("=" * 60)

    results = analyze_diff_mask(diff_mask)

    if results.get("affected_heads"):
        device_summary = analyze_affected_devices(results)

        # Store for further analysis
        results["device_summary"] = device_summary

        # Additional analysis for affected core
        print("\n" + "=" * 60)
        print("STEP 2: CORE AND RING ANALYSIS")
        print("=" * 60)

        # Analyze core 20's work (the affected core)
        analyze_core_work(20, local_head_id=7)

        # Analyze ring iteration for original chunk 6 on D2
        analyze_ring_iteration_for_chunk("D2", 6)

    return results


if __name__ == "__main__":
    results = main()
