import json
from pathlib import Path
import tempfile
import unittest
from plot_results import operator_points


class PlotInputTest(unittest.TestCase):
    def test_operator_plot_rejects_stale_trace_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'profiles').mkdir()
            npt={'status':'ok','scenario':'dhfr','backend':'openmm','cells':8,'atoms':188464,
                 'experiment_fingerprint':'a','input_sha256':'input','provenance_sha256':'meta',
                 'steps':50,'warmup':50,'repeats':3}
            trace=dict(npt,operator_ms_per_step={'nonbonded':.8})
            path=root/'dhfr-openmm-8-npt.json'
            path.write_text(json.dumps(npt))
            profile=root/'profiles/dhfr-openmm-8-operators.json'
            profile.write_text(json.dumps(trace))
            self.assertEqual(operator_points([root],'dhfr','openmm','nonbonded'),[(188464,.8)])
            for key,value in [('input_sha256','new'),('provenance_sha256','new'),('steps',100),
                              ('warmup',0),('repeats',1),('experiment_fingerprint','old'),('status','error')]:
                with self.subTest(key=key):
                    profile.write_text(json.dumps(dict(trace,**{key:value})))
                    self.assertEqual(operator_points([root],'dhfr','openmm','nonbonded'),[])
