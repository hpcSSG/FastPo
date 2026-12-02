import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from nptbench.process import run_with_timeout, worker_arguments, experiment_fingerprint

class ProcessTest(unittest.TestCase):
    def test_fingerprint_changes_with_minimization_and_gpu(self):
        args=argparse.Namespace(minimize=False,timestep_fs=2,gpu=4)
        first=experiment_fingerprint(args)
        self.assertEqual(first,experiment_fingerprint(args))
        args.minimize=True
        self.assertNotEqual(first,experiment_fingerprint(args))
        args.minimize=False;args.gpu=7
        self.assertNotEqual(first,experiment_fingerprint(args))
        args.gpu=4;args.com_frequency=0
        self.assertNotEqual(first,experiment_fingerprint(args))
    def test_worker_arguments_share_settings(self):
        args=argparse.Namespace(data='inputs',steps=25,warmup=50,repeats=3,timestep_fs=2,
                                minimize=True,gpu=4)
        values=worker_arguments(args,'dhfr','openmm',8,'npt','fingerprint')
        self.assertIn('--minimize',values)
        self.assertEqual(values[values.index('--gpu')+1],'4')
        self.assertEqual(values[values.index('--experiment-fingerprint')+1],'fingerprint')
        self.assertEqual(values[values.index('--com-frequency')+1],'1')

    @unittest.skipUnless(os.name=='posix','Remote Linux process-group cleanup')
    def test_timeout_kills_grandchild(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'pid'
            code=('import subprocess,sys,time,pathlib; '
                  'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
                  'pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(30)')
            with self.assertRaises(subprocess.TimeoutExpired):
                run_with_timeout([sys.executable,'-c',code,str(path)],timeout=1)
            pid=int(path.read_text())
            for _ in range(20):
                status=Path(f'/proc/{pid}/status')
                try:
                    if '\nState:\tZ' in status.read_text():break
                except (FileNotFoundError,ProcessLookupError):break
                time.sleep(.05)
            else:self.fail('Grandchild survived timeout')

if __name__=='__main__':unittest.main()
