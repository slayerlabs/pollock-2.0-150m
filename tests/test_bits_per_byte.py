import math
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import bits_per_byte

TOKENIZER = Path(__file__).parents[1] / 'tokenizer' / 'gollem-v5-49152-v2' / 'tokenizer.json'


class TokenByteLengthTests(unittest.TestCase):
    def test_lengths_sum_to_utf8_bytes_and_skip_special_tokens(self):
        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        lengths = bits_per_byte.token_byte_lengths(TOKENIZER, tokenizer.get_vocab_size())
        text = 'Zażółć gęślą jaźń — 東京 ☃️ naïve café\n\tdef f(x): return x**2'
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        self.assertEqual(int(lengths[ids].sum()), len(text.encode('utf-8')))
        for special in ('<|endoftext|>', '<|im_start|>', '<|im_end|>'):
            self.assertEqual(int(lengths[tokenizer.token_to_id(special)]), 0)

    def test_non_byte_level_tokenizer_is_rejected(self):
        tokenizer = Tokenizer(WordLevel({'\u2581hello': 0, '[UNK]': 1}, unk_token='[UNK]'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tokenizer.json'
            tokenizer.save(str(path))
            with self.assertRaisesRegex(ValueError, 'ByteLevel'):
                bits_per_byte.token_byte_lengths(path, 2)


class TextLossAndBytesTests(unittest.TestCase):
    def test_special_and_ignored_targets_contribute_nothing(self):
        token_bytes = torch.tensor([0, 3, 5])  # ID 0 is a special token
        targets = torch.tensor([[1, 0, 2, -1]])  # -1 must not wrap to the last ID
        losses = torch.tensor([1.0, 10.0, 2.0, 7.0])
        nats, num_bytes = bits_per_byte.text_loss_and_bytes(losses, targets, token_bytes)
        self.assertEqual(float(nats), 3.0)
        self.assertEqual(int(num_bytes), 8)

    def test_one_bit_per_byte_of_loss_is_one_bpb(self):
        self.assertAlmostEqual(bits_per_byte.bits_per_byte(8 * math.log(2), 8), 1.0)


if __name__ == '__main__':
    unittest.main()
