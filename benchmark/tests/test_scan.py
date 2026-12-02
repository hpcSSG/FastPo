import argparse
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from nptbench.scan import scan
from nptbench.scaling import admissible_cells

class ScanTest(unittest.TestCase):
    def execute(self,threshold=None,memory_target=None):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'data/1aki').mkdir(parents=True)
            with gzip.open(root/'data/1aki/input.pdb.gz','wt') as f:f.write('ATOM  dummy\n')
            args=argparse.Namespace(data=str(root/'data'),output=str(root/'results'),
                scenarios=['1aki'],backends=['openmm'],start_atoms=8,max_atoms=1000,
                components=False,profile=False)
            args.near_oom_fraction=memory_target or .9
            args.gpu_memory_mib=1000 if memory_target else 0
            seen=[]
            def worker(args,scenario,backend,cells,mode):
                seen.append(cells)
                return {'status':'gpu_oom' if threshold and cells>=threshold else 'ok',
                        'peak_gpu_memory_mib_sampled':cells}
            with patch('nptbench.scan.run_case',side_effect=worker):scan(args)
            return seen,json.loads((root/'results/1aki-openmm-boundary.json').read_text())

    def test_attempts_upper_limit_before_stopping(self):
        seen,boundary=self.execute()
        self.assertEqual(max(seen),admissible_cells(1000)[-1])
        self.assertFalse(boundary['boundary_confirmed'])
        self.assertEqual(boundary['stop_reason'],'max_atoms_limit')

    def test_refines_real_oom_bracket(self):
        seen,boundary=self.execute(100)
        values=[n for n in admissible_cells(1000) if n>=8]
        low=boundary['largest_success_cells'];high=boundary['first_oom_cells']
        self.assertLess(low,100);self.assertGreaterEqual(high,100)
        self.assertEqual(values.index(high)-values.index(low),1)
        self.assertTrue(boundary['boundary_confirmed'])

    def test_stops_at_observed_memory_headroom_goal(self):
        seen,boundary=self.execute(memory_target=.8)
        self.assertGreaterEqual(boundary['largest_success_cells'],800)
        self.assertTrue(boundary['near_oom_target_reached'])
        self.assertEqual(boundary['stop_reason'],'memory_headroom_target')
        self.assertIsNone(boundary['first_oom_cells'])

    def test_oom_at_start_has_no_success_bracket(self):
        seen,boundary=self.execute(1)
        self.assertEqual(len(seen),1)
        self.assertEqual(boundary['largest_success_atoms'],0)
        self.assertFalse(boundary['boundary_confirmed'])
        self.assertEqual(boundary['stop_reason'],'gpu_oom_at_start')

if __name__=='__main__':unittest.main()
