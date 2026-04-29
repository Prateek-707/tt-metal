# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, fields

import torch

import ttnn


@dataclass
class DeepseekMetadata:
    FIELD_SIZE_BYTES = 4  # Each field is uint32_t

    tok0_id: int = 0
    tok0_type: int = 0
    tok0_pos: int = 0
    tok1_id: int = 0
    tok1_type: int = 0
    tok1_pos: int = 0
    slot_id: int = 0
    token_id: int = 0
    position_id: int = 0
    prefill_token_id: int = 0

    @classmethod
    def aligned_size_bytes(cls) -> int:
        alignment = 64
        unpadded_size = len(fields(cls)) * cls.FIELD_SIZE_BYTES
        return (unpadded_size + alignment - 1) // alignment * alignment

    def to_list(self) -> list[int]:
        # More advanced serialization could be added here for mixed types to align with data struct on device
        return [getattr(self, f.name) for f in fields(self)]


def metadata_to_bf16_tail(metadata: DeepseekMetadata) -> torch.Tensor:
    """Serialize ``metadata`` into a 1-D bf16 tensor matching the L1 tail layout.

    The decoder/attention input shard reserves ``aligned_size_bytes()`` bytes of
    metadata immediately after the activation data. The upstream socket writes
    that region in production; for unit tests without a socket we instead pack
    the same bytes into the padded torch tensor that backs the input shard.

    Returns a tensor of shape ``(aligned_size_bytes() // dtype_size(bf16),)``
    (currently 128 bf16 elements for 256 B of metadata) whose underlying bytes
    are bit-identical to the C++ ``DeepseekMetadata`` struct that the kernel
    reads.
    """
    aligned_words = DeepseekMetadata.aligned_size_bytes() // DeepseekMetadata.FIELD_SIZE_BYTES
    metadata_words = metadata.to_list()
    assert len(metadata_words) <= aligned_words, (
        f"DeepseekMetadata serialized to {len(metadata_words)} uint32 words, "
        f"but only {aligned_words} fit in aligned_size_bytes()={DeepseekMetadata.aligned_size_bytes()} B"
    )
    padded_words = metadata_words + [0] * (aligned_words - len(metadata_words))
    # Build an int32 tensor (bit pattern matches uint32 for the value ranges we
    # serialize) and reinterpret it as bf16 so the bytes land in the expected
    # locations when the resulting tensor is written into L1.
    metadata_int32 = torch.tensor(padded_words, dtype=torch.int32)
    return metadata_int32.view(torch.bfloat16).contiguous()


def create_metadata_tensor(
    mesh_device: ttnn.MeshDevice, grid: ttnn.CoreRangeSet, metadata: DeepseekMetadata
) -> ttnn.Tensor:
    # Pad each shard out to `aligned_size_bytes()` so that the L1 allocation
    # matches the size that downstream consumers (in-device metadata mcast,
    # pipeline page sizes, sockets) assume. Without this, the on-device
    # buffer is just `len(fields) * 4` bytes (e.g. 40 B), but consumers
    # write/read `aligned_size_bytes()` (e.g. 256 B) to/from it and clobber
    # whatever L1 region the allocator placed next.
    aligned_words = DeepseekMetadata.aligned_size_bytes() // DeepseekMetadata.FIELD_SIZE_BYTES
    metadata_words = metadata.to_list()
    assert len(metadata_words) <= aligned_words, (
        f"DeepseekMetadata serialized to {len(metadata_words)} uint32 words, "
        f"but only {aligned_words} fit in aligned_size_bytes()={DeepseekMetadata.aligned_size_bytes()} B"
    )
    padded_words = metadata_words + [0] * (aligned_words - len(metadata_words))
    torch_metadata = torch.tensor(padded_words, dtype=torch.uint32).repeat(grid.num_cores(), 1)
    metadata_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (1, torch_metadata.shape[-1]), ttnn.ShardOrientation.ROW_MAJOR),
    )
    ttnn_metadata = ttnn.from_torch(
        torch_metadata,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=metadata_mem_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return ttnn_metadata
