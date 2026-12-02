import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from openmm_optimization.summarize import summarize


class OptimizationSummaryTest(unittest.TestCase):
    def fixture(self,root,name,fingerprint='same',plugin='build-A',launches=2):
        record={'profiled':True,'post_accuracy':{'nrmse':0},'fixture_sha256':fingerprint,
                'atoms':16,'output_shape':[16,3],'output_dtype':'float64','calls':2,
                'library_sha256':{'/libOpenMMCUDA.so':plugin}}
        (root/(name+'.json')).write_text(json.dumps(record))
        (root/(name+'.complete')).write_text('complete')
        with sqlite3.connect(root/(name+'.sqlite')) as db:
            db.execute('CREATE TABLE StringIds (id INTEGER,value TEXT)')
            db.execute("INSERT INTO StringIds VALUES(1,'computeNonbonded')")
            db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER,end INTEGER,demangledName INTEGER,gridX INTEGER,blockX INTEGER,registersPerThread INTEGER,staticSharedMemory INTEGER,dynamicSharedMemory INTEGER)')
            for i in range(launches):db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0,1000000,1,528,256,56,1024,0)')

    def test_rank_only_matching_build_input_and_complete_capture(self):
        for mismatch in ('input','build','launches'):
            with self.subTest(mismatch=mismatch),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);self.fixture(root,'baseline')
                self.fixture(root,'candidate',fingerprint='different' if mismatch=='input' else 'same',
                             plugin='build-B' if mismatch=='build' else 'build-A',launches=1 if mismatch=='launches' else 2)
                with self.assertRaises(ValueError):summarize(root)

    def test_complete_matching_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.fixture(root,'baseline');result=summarize(root)
            self.assertEqual(result[0]['pair_median_ms'],1)
            self.assertEqual(result[0]['kernel_work_ms'],1)
