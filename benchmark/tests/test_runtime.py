from pathlib import Path
import tempfile
import unittest
from nptbench.runtime import cuda_runtime_path

class RuntimeTest(unittest.TestCase):
    def test_supports_both_runtime_majors(self):
        for major in (12,13):
            with tempfile.TemporaryDirectory() as folder:
                lib=Path(folder)/'lib';lib.mkdir()
                expected=lib/f'libcudart.so.{major}'
                expected.touch()
                self.assertEqual(cuda_runtime_path(folder),expected)
                preferred=lib/'libcudart.so';preferred.touch()
                self.assertEqual(cuda_runtime_path(folder),preferred)

    def test_missing_runtime_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):cuda_runtime_path(folder)

if __name__=='__main__':unittest.main()
