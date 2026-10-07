import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'build_screening_bundle', ROOT / 'tools' / 'data_prep' / 'build_screening_bundle.py'
)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def tiny_tokenizer():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=['<|endoftext|>'],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(['hello world hello pollock'] * 20, trainer)
    return tokenizer


class BundleBuilderTests(unittest.TestCase):
    def test_documents_skip_empty_text_in_shard_then_row_order(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, rows in enumerate((['a', '', 'b'], ['c'])):
                path = Path(directory) / f'shard-{index}.parquet'
                pq.write_table(pa.table({'text': rows}), path)
                paths.append(path)
            self.assertEqual(list(builder.iter_documents(paths)), ['a', 'b', 'c'])

    def test_every_document_ends_with_eos_across_batch_boundaries(self):
        tokenizer = tiny_tokenizer()
        eos = tokenizer.token_to_id('<|endoftext|>')
        documents = ['hello world', 'pollock', 'hello'] * 3
        original = builder.BATCH_DOCUMENTS
        builder.BATCH_DOCUMENTS = 2
        try:
            tokens = np.concatenate(list(builder.encode_stream(documents, tokenizer, eos)))
        finally:
            builder.BATCH_DOCUMENTS = original
        expected = []
        for document in documents:
            expected.extend(tokenizer.encode(document, add_special_tokens=False).ids)
            expected.append(eos)
        self.assertEqual(tokens.tolist(), expected)
        self.assertEqual(tokens.dtype, np.dtype('<u2'))

    def test_limit_cuts_exactly_even_inside_a_document(self):
        tokenizer = tiny_tokenizer()
        eos = tokenizer.token_to_id('<|endoftext|>')
        documents = ['hello world hello pollock'] * 50
        full = np.concatenate(list(builder.encode_stream(documents, tokenizer, eos)))
        original = builder.BATCH_DOCUMENTS
        builder.BATCH_DOCUMENTS = 7
        try:
            for limit in (1, 13, len(full) - 1):
                with self.subTest(limit=limit):
                    cut = np.concatenate(
                        list(builder.encode_stream(documents, tokenizer, eos, limit))
                    )
                    self.assertEqual(cut.tolist(), full[:limit].tolist())
        finally:
            builder.BATCH_DOCUMENTS = original

    def test_write_tokens_reports_count_and_hash_of_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.bin'
            chunks = [np.arange(5, dtype='<u2'), np.arange(3, dtype='<u2')]
            count, digest = builder.write_tokens(path, chunks)
            self.assertEqual(count, 8)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(path.stat().st_size, 16)


if __name__ == '__main__':
    unittest.main()
