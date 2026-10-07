import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.plot_training import parse_log, render_plot


class TrainingPlotTests(unittest.TestCase):
    def test_parse_and_render_training_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_path = root / 'train.log'
            log_path.write_text(
                '\n'.join([
                    'step 0: train loss 9.5000, val loss 9.6000 '
                    '(train eval 100 tokens, val 200 tokens)',
                    'iter 0: loss 9.4000, time 1.00ms, mfu -100.00%',
                    'iter 10: loss 8.1000, time 1.00ms, mfu 50.00%',
                    'step 250: train loss 4.7000, val loss 4.8000 '
                    '(train eval 100 tokens, val 200 tokens)',
                ]),
                encoding='utf-8',
            )

            training, train_eval, validation = parse_log(log_path)
            self.assertEqual(training, [(0, 9.4), (10, 8.1)])
            self.assertEqual(train_eval, [(0, 9.5), (250, 4.7)])
            self.assertEqual(validation, [(0, 9.6), (250, 4.8)])

            output_path = root / 'curves.png'
            render_plot(training, train_eval, validation, output_path)
            with Image.open(output_path) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.size, (1600, 900))

            diagnostic_path = root / 'curves-with-train-eval.png'
            render_plot(
                training,
                train_eval,
                validation,
                diagnostic_path,
                include_train_eval=True,
            )
            self.assertTrue(diagnostic_path.is_file())


if __name__ == '__main__':
    unittest.main()
