import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from openmm_optimization.retry import compatible,run_checked


class OptimizationRetryTest(unittest.TestCase):
    def data(self):
        return {'engine':'cupo','profiled':False,'calls':2,'gpu_identity':'GPU-A',
                'post_accuracy':{'nrmse':0},'samples_ms':[1,1]}

    def test_external_work_rejects_attempt_and_cannot_reuse_old_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'case';data=self.data()
            target.with_suffix('.json').write_text(json.dumps(dict(data,gpu_identity='GPU-B')))
            target.with_suffix('.complete').write_text('stale')
            calls=[]
            def run(*args,**kwargs):
                self.assertFalse(target.with_suffix('.complete').exists())
                calls.append(1);target.with_suffix('.json').write_text(json.dumps(data))
                return type('Result',(),{'returncode':0})()
            with patch('openmm_optimization.retry.ensure_idle',side_effect=[None,RuntimeError('busy'),None,None]),patch('openmm_optimization.retry.subprocess.run',side_effect=run):
                run_checked(['fake'],{},target,'0',(),{'engine':'cupo','gpu_identity':'GPU-A','calls':2})
            self.assertEqual(len(calls),2)
            self.assertEqual(len(list((Path(directory)/'rejected').glob('*.json'))),1)
            self.assertTrue(compatible(target,{'gpu_identity':'GPU-A'}))

    def test_nonfinite_or_changed_build_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'case';data=self.data()
            data['library_sha256']={'/libOpenMMCUDA.so':'build-A'}
            target.with_suffix('.complete').write_text('complete')
            target.with_suffix('.json').write_text(json.dumps(data))
            self.assertFalse(compatible(target,{'plugin_sha256':'build-B'}))
            data['post_accuracy']['nrmse']=float('nan')
            target.with_suffix('.json').write_text(json.dumps(data))
            self.assertFalse(compatible(target,{'plugin_sha256':'build-A'}))
