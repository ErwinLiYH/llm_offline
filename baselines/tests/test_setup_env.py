"""Check the Conda/pip installer without changing any real environment."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'setup_env.sh'


class SetupEnvironmentTest(unittest.TestCase):
    def test_create_and_update_use_conda_and_pip(self):
        for exists in (False, True):
            with self.subTest(environment_exists=exists), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                conda = root / 'conda'
                conda.write_text(
                    f'#!{sys.executable}\n'
                    'import json, os, sys\n'
                    'with open(os.environ["CONDA_TEST_LOG"], "a") as f:\n'
                    '    f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
                    'if sys.argv[1:] == ["env", "list"]:\n'
                    '    print("llm_offline_baselines /test/env" if os.environ["CONDA_TEST_EXISTS"] == "1" else "base /test/base")\n'
                )
                conda.chmod(0o755)
                log = root / 'calls.jsonl'
                env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                           CONDA_TEST_LOG=str(log), CONDA_TEST_EXISTS=str(int(exists)))
                subprocess.run(['/bin/bash', str(SCRIPT)], env=env, check=True,
                               capture_output=True, text=True)
                calls = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(calls[0], ['env', 'list'])
                self.assertEqual(calls[1][:2], ['env', 'update' if exists else 'create'])
                self.assertIn(str(SCRIPT.parent / 'environment.yaml'), calls[1])
                self.assertEqual(len(calls), 5)
                for call in calls[2:]:
                    self.assertEqual(call[:4], ['run', '--no-capture-output', '-n', 'llm_offline_baselines'])
                self.assertEqual(calls[2][4:], ['python', '-m', 'pip', 'install', '--no-deps', 'd3rlpy==2.8.1'])
                self.assertEqual(calls[3][4:9], ['python', '-m', 'pip', 'install', '--no-deps'])
                self.assertIn('-e', calls[3])
                self.assertIn('runtime_versions()', calls[4][-1])

    def test_missing_conda_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dirname').symlink_to(shutil.which('dirname'))
            result = subprocess.run(['/bin/bash', str(SCRIPT)],
                                    env=dict(os.environ, PATH=str(root)),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn('未找到 conda', result.stderr)
            self.assertIn('Miniconda/Miniforge', result.stderr)


if __name__ == '__main__':
    unittest.main()
