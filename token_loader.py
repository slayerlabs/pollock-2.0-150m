import math

import numpy as np
import torch


class SequentialTokenLoader:
    """Deterministic rank-sharded traversal of fixed windows in a token stream."""

    def __init__(self, path, batch_size, block_size, passes=1, rank=0,
                 world_size=1, device='cpu', pad_token_id=0, shuffle=False,
                 shuffle_seed=1337):
        if passes < 1:
            raise ValueError("passes must be at least one")
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        if not 0 <= shuffle_seed <= np.iinfo(np.uint32).max - passes + 1:
            raise ValueError("shuffle_seed is out of range for the requested passes")
        self.path = str(path)
        self.batch_size = batch_size
        self.block_size = block_size
        self.passes = passes
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.pad_token_id = pad_token_id
        self.shuffle = shuffle
        self.shuffle_seed = shuffle_seed
        self.data = np.memmap(self.path, dtype='<u2', mode='r')
        if len(self.data) < 2:
            raise ValueError("token stream must contain at least two tokens")
        self.transitions_per_pass = len(self.data) - 1
        self.samples_per_pass = math.ceil(self.transitions_per_pass / block_size)
        self.total_samples = self.samples_per_pass * passes
        self.global_sample_cursor = 0
        self._permutations = {}
        self._partial_sample_positions = {}

    @property
    def done(self):
        return self.global_sample_cursor >= self.total_samples

    @property
    def tokens_consumed(self):
        cursor = min(self.global_sample_cursor, self.total_samples)
        complete_passes, samples = divmod(cursor, self.samples_per_pass)
        tokens = complete_passes * self.transitions_per_pass + samples * self.block_size
        partial_tokens = self.transitions_per_pass % self.block_size
        if partial_tokens and samples:
            if self.shuffle:
                partial_position = self._partial_sample_position(complete_passes)
            else:
                partial_position = self.samples_per_pass - 1
            if samples > partial_position:
                tokens -= self.block_size - partial_tokens
        return tokens

    def _sample_in_pass(self, position):
        pass_index, position_in_pass = divmod(position, self.samples_per_pass)
        if not self.shuffle:
            return position_in_pass
        if pass_index not in self._permutations:
            random_state = np.random.RandomState(self.shuffle_seed + pass_index)
            self._permutations[pass_index] = random_state.permutation(
                self.samples_per_pass
            )
        return int(self._permutations[pass_index][position_in_pass])

    def _partial_sample_position(self, pass_index):
        if pass_index not in self._partial_sample_positions:
            permutation = self._permutations.get(pass_index)
            if permutation is None:
                self._sample_in_pass(pass_index * self.samples_per_pass)
                permutation = self._permutations[pass_index]
            positions = np.flatnonzero(permutation == self.samples_per_pass - 1)
            self._partial_sample_positions[pass_index] = int(positions[0])
        return self._partial_sample_positions[pass_index]

    def _valid_tokens(self, position):
        if position >= self.total_samples:
            return 0
        offset = self._sample_in_pass(position) * self.block_size
        return min(self.block_size, self.transitions_per_pass - offset)

    def planned_tokens(self, micro_batches):
        slots = micro_batches * self.batch_size * self.world_size
        end = min(self.global_sample_cursor + slots, self.total_samples)
        return sum(self._valid_tokens(i) for i in range(self.global_sample_cursor, end))

    def state_dict(self):
        return {
            'global_sample_cursor': self.global_sample_cursor,
            'dataset_tokens': len(self.data),
            'batch_size': self.batch_size,
            'block_size': self.block_size,
            'passes': self.passes,
            'world_size': self.world_size,
            'shuffle': self.shuffle,
            'shuffle_seed': self.shuffle_seed,
            'shuffle_algorithm': 'numpy_randomstate_per_pass_v1',
        }

    def load_state_dict(self, state):
        expected = {
            'dataset_tokens': len(self.data),
            'batch_size': self.batch_size,
            'block_size': self.block_size,
            'world_size': self.world_size,
            'shuffle': self.shuffle,
            'shuffle_seed': self.shuffle_seed,
            'shuffle_algorithm': 'numpy_randomstate_per_pass_v1',
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(
                    f"loader checkpoint mismatch for {key}: "
                    f"{state.get(key)!r} != {value!r}"
                )
        cursor = state['global_sample_cursor']
        saved_passes = state.get('passes')
        if saved_passes != self.passes:
            saved_total_samples = (
                self.samples_per_pass * saved_passes
                if isinstance(saved_passes, int) and saved_passes >= 1
                else None
            )
            if not (
                saved_total_samples is not None
                and saved_passes < self.passes
                and cursor == saved_total_samples
            ):
                raise ValueError(
                    f"loader checkpoint mismatch for passes: "
                    f"{saved_passes!r} != {self.passes!r}"
                )
        if not 0 <= cursor <= self.total_samples:
            raise ValueError("loader checkpoint cursor is out of range")
        self.global_sample_cursor = cursor

    def reset(self):
        self.global_sample_cursor = 0

    def next_batch(self):
        x = np.full(
            (self.batch_size, self.block_size),
            self.pad_token_id,
            dtype=np.int64,
        )
        y = np.full(
            (self.batch_size, self.block_size),
            -1,
            dtype=np.int64,
        )

        rank_start = self.global_sample_cursor + self.rank * self.batch_size
        valid_tokens = 0
        for row in range(self.batch_size):
            position = rank_start + row
            valid = self._valid_tokens(position)
            if valid == 0:
                continue
            offset = self._sample_in_pass(position) * self.block_size
            x[row, :valid] = self.data[offset:offset + valid]
            y[row, :valid] = self.data[offset + 1:offset + valid + 1]
            valid_tokens += valid

        self.global_sample_cursor = min(
            self.global_sample_cursor + self.batch_size * self.world_size,
            self.total_samples,
        )

        x = torch.from_numpy(x)
        y = torch.from_numpy(y)
        if 'cuda' in str(self.device):
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y, valid_tokens
