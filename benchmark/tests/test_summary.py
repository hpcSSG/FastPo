import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from summarize import summarize

class SummaryTest(unittest.TestCase):
    def test_joins_only_matching_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'profiles').mkdir()
            npt={'status':'ok','scenario':'dhfr','backend':'openmm','cells':8,'atoms':188464,
                 'mode':'npt','step':{'median_ms':1},'peak_gpu_memory_mib_sampled':1000,
                 'experiment_fingerprint':'a'}
            (root/'dhfr-openmm-8-npt.json').write_text(json.dumps(npt))
            profile=root/'profiles/dhfr-openmm-8-operators.json'
            record={'status':'ok','experiment_fingerprint':'a',
                    'operator_ms_per_step':{'nonbonded':.8,'bonded':.1,'integrator':.05,'barostat':.01,'other':.02}}
            profile.write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()):summarize(root)
            with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
            self.assertEqual(float(row['nonbonded_gpu_trace_ms']),.8)
            record['experiment_fingerprint']='b';profile.write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()):summarize(root)
            with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
            self.assertNotIn('nonbonded_gpu_trace_ms',row)

if __name__=='__main__':unittest.main()
