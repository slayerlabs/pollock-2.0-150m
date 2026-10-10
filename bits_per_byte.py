"""Bits per byte: a validation metric that does not depend on the tokenizer.

Cross-entropy in nats per token depends on how much text each token covers, so
it only compares runs that share a tokenizer. Bits per byte divides the summed
loss by the UTF-8 byte length of the target text instead. Special tokens carry
no text: they count zero bytes and their loss is excluded.
"""

import math

import torch
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel


def token_byte_lengths(tokenizer_path, vocab_size):
    """Return an int64 tensor with the UTF-8 byte length of every token ID.

    Byte-level BPE stores each byte as one alphabet character, so a token's
    byte length is its string length. Special tokens and unused IDs map to 0.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    alphabet = set(ByteLevel.alphabet())
    lengths = torch.zeros(vocab_size, dtype=torch.int64)
    for token, token_id in tokenizer.get_vocab(with_added_tokens=False).items():
        if token_id >= vocab_size:
            raise ValueError(f"token ID {token_id} is outside vocab_size {vocab_size}")
        if not alphabet.issuperset(token):
            raise ValueError(
                f"token ID {token_id} is not byte-level BPE; "
                "bits per byte requires a ByteLevel tokenizer"
            )
        lengths[token_id] = len(token)
    for token_id, added in tokenizer.get_added_tokens_decoder().items():
        if token_id >= vocab_size:
            raise ValueError(f"token ID {token_id} is outside vocab_size {vocab_size}")
        lengths[token_id] = 0 if added.special else len(added.content.encode("utf-8"))
    return lengths


def text_loss_and_bytes(token_losses, targets, token_bytes):
    """Sum per-token losses and byte lengths over targets that carry text.

    Ignored targets (negative IDs) and special tokens contribute neither loss
    nor bytes.
    """
    targets = targets.reshape(-1)
    target_bytes = token_bytes[targets.clamp(min=0)] * (targets >= 0)
    nats = (token_losses.reshape(-1) * (target_bytes > 0)).sum()
    return nats, target_bytes.sum()


def bits_per_byte(nats, num_bytes):
    return nats / (math.log(2) * num_bytes)
