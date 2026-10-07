import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / 'tools' / 'with_fabryka_env.sh'
INSTALLER = ROOT / 'tools' / 'install_fabryka_env.sh'
TEST_VALUE = 'test-only-placeholder-not-a-credential'


class FabrykaEnvTests(unittest.TestCase):
    def write_env(self, root, content, mode=0o600):
        path = root / 'fabryka.env'
        path.write_text(content, encoding='utf-8')
        path.chmod(mode)
        return path

    def clean_environment(self, path):
        environment = os.environ.copy()
        environment.pop('FABRYKA_API_KEY', None)
        environment.pop('FABRYKA_API_URL', None)
        environment['FABRYKA_ENV_FILE'] = str(path)
        return environment

    def test_wrapper_loads_without_printing_value(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.write_env(
                root,
                'FABRYKA_API_URL=https://track.fabryka.ai\n'
                f'FABRYKA_API_KEY={TEST_VALUE}\n',
            )
            result = subprocess.run(
                [
                    str(WRAPPER),
                    sys.executable,
                    '-c',
                    'import os; assert os.environ.get("FABRYKA_API_KEY"); print("loaded")',
                ],
                env=self.clean_environment(path),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'loaded')
            self.assertNotIn(TEST_VALUE, result.stdout + result.stderr)

    def test_wrapper_rejects_open_permissions_and_unknown_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            open_path = self.write_env(
                root,
                f'FABRYKA_API_KEY={TEST_VALUE}\n',
                mode=0o644,
            )
            result = subprocess.run(
                [str(WRAPPER), 'true'],
                env=self.clean_environment(open_path),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('group or others', result.stderr)

            unknown_path = self.write_env(
                root,
                f'FABRYKA_API_KEY={TEST_VALUE}\nUNKNOWN=value\n',
            )
            result = subprocess.run(
                [str(WRAPPER), 'true'],
                env=self.clean_environment(unknown_path),
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unsupported Fabryka env key', result.stderr)
            self.assertNotIn(TEST_VALUE, result.stdout + result.stderr)

    def test_installer_writes_mode_0600(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.write_env(
                root,
                f'FABRYKA_API_KEY={TEST_VALUE}\n',
            )
            target = root / 'persistent' / 'fabryka.env'
            environment = self.clean_environment(source)
            environment['FABRYKA_ENV_PATH'] = str(target)
            result = subprocess.run(
                [str(INSTALLER), str(source)],
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(target.is_file())
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertNotIn(TEST_VALUE, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
