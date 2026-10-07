#!/usr/bin/env python3
"""Run lm-eval with causal token boundaries that support non-prefix tokenizers."""

import sys


def split_causal_tokens(context_tokens, whole_tokens, eot_token_id):
    """Split combined tokens at their stable prefix, leaving a scored suffix."""
    if not whole_tokens:
        raise ValueError("combined context and continuation encoded to no tokens")
    common = 0
    limit = min(len(context_tokens), len(whole_tokens))
    while common < limit and context_tokens[common] == whole_tokens[common]:
        common += 1
    split = min(common, len(whole_tokens) - 1)
    if split == 0:
        return [eot_token_id], list(whole_tokens)
    return list(whole_tokens[:split]), list(whole_tokens[split:])


def install_non_prefix_tokenizer_support():
    from lm_eval.models.huggingface import HFLM

    original = HFLM._encode_pair

    def encode_pair(self, context, continuation):
        if self.backend != "causal":
            return original(self, context, continuation)
        assert context, "Context cannot be empty!"
        trailing_spaces = len(context) - len(context.rstrip())
        if trailing_spaces:
            continuation = context[-trailing_spaces:] + continuation
            context = context[:-trailing_spaces]
        context_tokens = self.tok_encode(context)
        whole_tokens = self.tok_encode(context + continuation)
        return split_causal_tokens(context_tokens, whole_tokens, self.eot_token_id)

    HFLM._encode_pair = encode_pair


def main():
    install_non_prefix_tokenizer_support()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    sys.exit(main())
