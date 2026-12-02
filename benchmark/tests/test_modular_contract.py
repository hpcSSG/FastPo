"""Regression contracts for the CLI/package boundary and resume safety."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ModularContractTest(unittest.TestCase):
    def process_module(self):
        try:
            return importlib.import_module('nptbench.process')
        except ModuleNotFoundError:
            self.fail('The process module has not been extracted')

    def test_cli_help_does_not_import_gpu_packages(self):
        code = '''import importlib.abc, runpy, sys
class BlockGPU(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('openmm', 'nv_openmm_plugin', 'numpy'):
            raise RuntimeError('GPU dependency imported by CLI: '+fullname)
sys.meta_path.insert(0, BlockGPU())
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
'''
        result = subprocess.run([sys.executable, '-c', code, str(ROOT/'benchmark.py')],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--near-oom-fraction', result.stdout)

    def test_backend_module_edits_invalidate_resume_fingerprint(self):
        process = self.process_module()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('benchmark.py', 'profile_case.py', 'trace_summary.py'):
                (root/name).write_text('# entry\n')
            (root/'nptbench').mkdir()
            backend = root/'nptbench/backends.py'
            backend.write_text('VERSION = 1\n')
            args = argparse.Namespace(minimize=False, timestep_fs=2, gpu=4)
            with patch.object(process, 'BENCHMARK_ROOT', root):
                first = process.experiment_fingerprint(args)
                backend.write_text('VERSION = 2\n')
                self.assertNotEqual(first, process.experiment_fingerprint(args))

    def test_case_executes_root_entry_point_from_another_directory(self):
        process = self.process_module()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'benchmark.py').write_text('import json; print(json.dumps({"status":"ok","entry":"root"}))')
            for name in ('profile_case.py', 'trace_summary.py'):
                (root/name).write_text('# fixture\n')
            (root/'output').mkdir()
            args = argparse.Namespace(data=str(root/'data'), output=str(root/'output'),
                steps=1, warmup=0, repeats=1, timestep_fs=2, minimize=False,
                gpu=4, resume=False, timeout=10)
            with patch.object(process, 'BENCHMARK_ROOT', root):
                result = process.run_case(args, 'dhfr', 'openmm', 8, 'npt')
            self.assertEqual(result['status'], 'ok', result)
            self.assertEqual(result['entry'], 'root')
            saved=json.loads((root/'output/dhfr-openmm-8-npt.json').read_text())
            self.assertEqual(saved['entry'], 'root')


if __name__ == '__main__':
    unittest.main()
