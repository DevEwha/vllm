# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Dict, Tuple

import torch


class HiddenStateCache:
    """
    Caches hidden states at layer boundaries for partial prefix caching.

    When partial prefix caching is enabled (some layers cache KV, others don't),
    this stores the intermediate hidden states at the split point between
    cached and non-cached layers. This allows:
    - Cached layers to skip prefix token computation
    - Non-cached layers to receive correct input (prefix + new tokens)

    Storage is organized in blocks similar to KV cache for efficient management.
    """

    def __init__(self, block_size: int):
        """
        Initialize the hidden state cache.

        Args:
            block_size: Number of tokens per block (should match KV cache block size)
        """
        self.block_size = block_size
        # (request_id, block_idx) -> Tensor[block_size, hidden_dim]
        self.cache: Dict[Tuple[str, int], torch.Tensor] = {}

    def store_blocks(
        self,
        request_id: str,
        hidden_states: torch.Tensor,
        start_pos: int,
        end_pos: int,
    ) -> None:
        """
        Store hidden states as blocks.

        Args:
            request_id: The request ID
            hidden_states: Tensor of shape [batch_size, seq_len, hidden_dim]
            start_pos: Starting token position (inclusive)
            end_pos: Ending token position (exclusive)
        """
        num_tokens = end_pos - start_pos
        num_blocks = (num_tokens + self.block_size - 1) // self.block_size

        # Handle both 2D [num_tokens, hidden_dim] and 3D [batch, num_tokens, hidden_dim]
        is_2d = len(hidden_states.shape) == 2

        for i in range(num_blocks):
            block_start = i * self.block_size
            block_end = min(block_start + self.block_size, num_tokens)

            if is_2d:
                # Decode mode: [num_tokens, hidden_dim]
                block_data = hidden_states[block_start:block_end, :].clone()
            else:
                # Prefill mode: [batch, num_tokens, hidden_dim]
                block_data = hidden_states[:, block_start:block_end, :].clone()

            block_idx = start_pos // self.block_size + i
            self.cache[(request_id, block_idx)] = block_data

    def load_blocks(
        self,
        request_id: str,
        start_pos: int,
        end_pos: int,
    ) -> torch.Tensor | None:
        """
        Load cached hidden states for the given range.

        Args:
            request_id: The request ID
            start_pos: Starting token position (inclusive)
            end_pos: Ending token position (exclusive)

        Returns:
            Tensor of shape [batch_size, seq_len, hidden_dim] or None if not found
        """
        num_tokens = end_pos - start_pos
        num_blocks = (num_tokens + self.block_size - 1) // self.block_size
        blocks = []

        for i in range(num_blocks):
            block_idx = start_pos // self.block_size + i
            block_data = self.cache.get((request_id, block_idx))
            if block_data is None:
                return None
            blocks.append(block_data)

        # Concatenate blocks and trim to exact length
        # Handle both 2D [num_tokens, hidden_dim] and 3D [batch, num_tokens, hidden_dim]
        is_2d = len(blocks[0].shape) == 2

        if is_2d:
            # Decode mode: concatenate along dim 0 (tokens)
            result = torch.cat(blocks, dim=0)
            return result[:num_tokens, :]
        else:
            # Prefill mode: concatenate along dim 1 (seq_len)
            result = torch.cat(blocks, dim=1)
            return result[:, :num_tokens, :]

    def free(self, request_id: str) -> None:
        """
        Free all blocks for a request.

        Args:
            request_id: The request ID to free
        """
        keys_to_remove = [k for k in self.cache.keys() if k[0] == request_id]
        for key in keys_to_remove:
            del self.cache[key]

    def get_cache_size(self) -> int:
        """
        Get the number of cached blocks.

        Returns:
            Number of blocks in cache
        """
        return len(self.cache)
