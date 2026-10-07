import importlib.util
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch

from model import GPT, GPTConfig


TRANSFORMERS_AVAILABLE = importlib.util.find_spec('transformers') is not None


@unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'transformers is not installed')
class TransformersConversionTests(unittest.TestCase):
    def test_swiglu_checkpoint_round_trip_preserves_logits(self):
        from transformers import AutoModelForCausalLM

        from tools.convert_pollock_checkpoint import (
            build_transformers_model,
            copy_native_weights,
            verify_logits,
        )

        model_args = {
            'block_size': 8,
            'vocab_size': 32,
            'n_layer': 2,
            'n_head': 4,
            'n_kv_head': 2,
            'n_embd': 32,
            'n_inner': 48,
            'mlp_variant': 'swiglu',
            'rope_theta': 10000.0,
            'dropout': 0.0,
            'bias': False,
        }
        with redirect_stdout(StringIO()):
            native_model = GPT(GPTConfig(**model_args)).eval()
        converted_model = build_transformers_model(model_args)
        self.assertEqual(
            sum(parameter.numel() for parameter in native_model.parameters()),
            sum(parameter.numel() for parameter in converted_model.parameters()),
        )
        copy_native_weights(native_model.state_dict(), converted_model)
        input_ids, delta = verify_logits(
            native_model,
            converted_model,
            model_args['vocab_size'],
        )
        self.assertLessEqual(delta, 1e-4)

        prefix = input_ids[:, :-1]
        final_token = input_ids[:, -1:]
        with torch.inference_mode():
            full_logits = converted_model(input_ids, use_cache=False).logits
            prefix_output = converted_model(prefix, use_cache=True)
            cached_output = converted_model(
                final_token,
                attention_mask=torch.ones_like(input_ids),
                past_key_values=prefix_output.past_key_values,
                use_cache=True,
            )
        self.assertTrue(torch.allclose(
            full_logits[:, -1, :],
            cached_output.logits[:, -1, :],
            atol=1e-5,
            rtol=1e-5,
        ))
        first_key = cached_output.past_key_values[0][0]
        self.assertEqual(
            tuple(first_key.shape),
            (input_ids.size(0), 2, input_ids.size(1), 8),
        )

        with tempfile.TemporaryDirectory() as directory:
            converted_model.save_pretrained(directory, safe_serialization=True)
            loaded_model = AutoModelForCausalLM.from_pretrained(
                directory,
                trust_remote_code=True,
            ).eval()
            with torch.inference_mode():
                expected = converted_model(input_ids, use_cache=False).logits
                actual = loaded_model(input_ids, use_cache=False).logits
            self.assertTrue(torch.equal(expected, actual))
            prompt = input_ids[:, :2]
            generated = loaded_model.generate(
                prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=2,
            )
            self.assertEqual(tuple(generated.shape), (input_ids.size(0), 4))


@unittest.skipUnless(TRANSFORMERS_AVAILABLE, 'transformers is not installed')
class ModelCardTests(unittest.TestCase):
    def test_shipped_template_renders_with_exactly_the_converter_values(self):
        from tools.convert_pollock_checkpoint import (
            MODEL_CARD_TEMPLATE,
            render_model_card,
        )

        values = {
            'source_iteration': 1017,
            'tokens_processed': '499,875,840',
            'checkpoint_sha256': 'a' * 64,
            'model_sha256': 'b' * 64,
            'repo_id': 'org/pollock-test',
        }
        rendered = render_model_card(MODEL_CARD_TEMPLATE.read_text(encoding='utf-8'), values)
        self.assertNotIn('{{', rendered)
        self.assertIn('repo = "org/pollock-test"', rendered)
        self.assertIn('| Training step | 1017 |', rendered)
        # Dropping any value must fail rather than ship a literal placeholder.
        for name in values:
            partial = {key: value for key, value in values.items() if key != name}
            with self.subTest(missing=name):
                with self.assertRaises(KeyError):
                    render_model_card(
                        MODEL_CARD_TEMPLATE.read_text(encoding='utf-8'), partial
                    )



if __name__ == '__main__':
    unittest.main()
