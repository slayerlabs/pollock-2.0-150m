import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import corpus_check


class CorpusCheckTests(unittest.TestCase):
    def write_bundle(self, root, train, val, tokenizer=b'{}'):
        train_path = root / 'train.bin'
        val_path = root / 'val.bin'
        tokenizer_path = root / 'tokenizer.json'
        np.asarray(train, dtype='<u2').tofile(train_path)
        np.asarray(val, dtype='<u2').tofile(val_path)
        tokenizer_path.write_bytes(tokenizer)
        manifest = {
            'train_bin_sha256': hashlib.sha256(train_path.read_bytes()).hexdigest(),
            'val_bin_sha256': hashlib.sha256(val_path.read_bytes()).hexdigest(),
            'prepared_tokenizer_sha256': hashlib.sha256(tokenizer).hexdigest(),
            'dataset_revision': 'rev1',
        }
        (root / 'manifest.json').write_text(json.dumps(manifest))
        return train_path, val_path, tokenizer_path, manifest

    def verify(self, root, manifest, **overrides):
        arguments = dict(
            train_path=root / 'train.bin',
            val_path=root / 'val.bin',
            tokenizer_path=root / 'tokenizer.json',
            manifest_path=root / 'manifest.json',
            expected_train_sha256=manifest['train_bin_sha256'],
            expected_val_sha256=manifest['val_bin_sha256'],
            expected_tokenizer_sha256=manifest['prepared_tokenizer_sha256'],
            dataset_revision='rev1',
        )
        arguments.update(overrides)
        corpus_check.verify_corpus(**arguments)

    def test_accepts_matching_bundle_and_rejects_each_kind_of_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, manifest = self.write_bundle(root, [1, 2, 3], [4, 5])
            self.verify(root, manifest)

            with self.assertRaises(ValueError):
                self.verify(root, manifest, expected_train_sha256='0' * 64)
            with self.assertRaises(ValueError):
                self.verify(root, manifest, dataset_revision='rev2')
            with self.assertRaises(FileNotFoundError):
                self.verify(root, manifest, manifest_path=root / 'absent.json')

            (root / 'val.bin').write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                self.verify(root, manifest)

    def test_empty_expectations_disable_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_bundle(root, [1], [2])
            corpus_check.verify_corpus(
                train_path=root / 'train.bin', val_path=root / 'val.bin'
            )

    def test_token_ids_must_fit_the_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, val, _, _ = self.write_bundle(root, [0, 9], [3])
            corpus_check.check_token_ids([train, val], 10)
            with self.assertRaises(ValueError):
                corpus_check.check_token_ids([train, val], 9)

    def test_bundle_paths_are_relative_to_data_dir_unless_absolute(self):
        self.assertEqual(
            corpus_check.bundle_path('/mnt/bundle', 'tokenizer/tokenizer.json'),
            '/mnt/bundle/tokenizer/tokenizer.json',
        )
        self.assertEqual(
            corpus_check.bundle_path('/mnt/bundle', '/elsewhere/t.json'),
            '/elsewhere/t.json',
        )


if __name__ == '__main__':
    unittest.main()
