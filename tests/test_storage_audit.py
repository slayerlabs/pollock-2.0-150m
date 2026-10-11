import os
import tempfile
import unittest
from pathlib import Path

from tools.audit_storage import audit


class StorageAuditTests(unittest.TestCase):
    def test_counts_hardlinked_checkpoint_once_and_sizes_peak(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'out'
            output.mkdir()
            checkpoint = output / 'ckpt-latest.pt'
            checkpoint.write_bytes(b'x' * 4096)
            os.link(checkpoint, output / 'ckpt-best.pt')
            (root / 'data.bin').write_bytes(b'y' * 4096)
            result = audit(
                root,
                capacity_bytes=1_000_000,
                reserve_bytes=100_000,
                checkpoint_bytes=10_000,
                checkpoint_keep=0,
                active_seeds=4,
            )
            self.assertEqual(len(result['unique_checkpoints']), 1)
            self.assertEqual(result['transient_checkpoint_states_per_seed'], 3)
            self.assertEqual(result['active_checkpoint_peak_bytes'], 120_000)
            self.assertTrue(result['ready'])


if __name__ == '__main__':
    unittest.main()
