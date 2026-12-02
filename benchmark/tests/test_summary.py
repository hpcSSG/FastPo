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
                 'experiment_fingerprint':'a','input_sha256':'input','provenance_sha256':'metadata',
                 'steps':50,'warmup':50,'repeats':3}
            (root/'dhfr-openmm-8-npt.json').write_text(json.dumps(npt))
            profile=root/'profiles/dhfr-openmm-8-operators.json'
            record={key:npt[key] for key in ('status','scenario','backend','cells','experiment_fingerprint',
                    'input_sha256','provenance_sha256','steps','warmup','repeats')}
            record.update({
                    'operator_ms_per_step':{'nonbonded':.8,'bonded':.1,'integrator':.05,'barostat':.01,'other':.02}}
            )
            profile.write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()):summarize(root)
            with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
            self.assertEqual(float(row['nonbonded_gpu_trace_ms']),.8)
            record['experiment_fingerprint']='b';profile.write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()):summarize(root)
            with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
            self.assertNotIn('nonbonded_gpu_trace_ms',row)

    def test_old_trace_is_rejected_after_input_or_sampling_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'profiles').mkdir()
            npt={'status':'ok','scenario':'dhfr','backend':'openmm','cells':8,'atoms':188464,
                 'mode':'npt','step':{'median_ms':1},'peak_gpu_memory_mib_sampled':1000,
                 'experiment_fingerprint':'a','input_sha256':'input','provenance_sha256':'metadata',
                 'steps':50,'warmup':50,'repeats':3}
            trace=dict(npt,operator_ms_per_step={'nonbonded':.8})
            (root/'profiles/dhfr-openmm-8-operators.json').write_text(json.dumps(trace))
            # A failed new capture can leave a successful old trace behind.
            (root/'profiles/dhfr-openmm-8-error.json').write_text('{"status":"profile_error"}')
            for key,value in [('input_sha256','new-input'),('provenance_sha256','new-metadata'),
                              ('steps',100),('warmup',100),('repeats',5)]:
                with self.subTest(key=key):
                    (root/'dhfr-openmm-8-npt.json').write_text(json.dumps(dict(npt,**{key:value})))
                    with contextlib.redirect_stdout(io.StringIO()):summarize(root)
                    with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
                    self.assertNotIn('nonbonded_gpu_trace_ms',row)

    def test_incompatible_components_are_not_joined_to_new_npt(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            npt={'status':'ok','scenario':'dhfr','backend':'openmm','cells':8,'atoms':188464,
                 'mode':'npt','step':{'median_ms':1},'peak_gpu_memory_mib_sampled':1000,
                 'experiment_fingerprint':'a','input_sha256':'input','provenance_sha256':'metadata',
                 'steps':50,'warmup':50,'repeats':3}
            (root/'dhfr-openmm-8-npt.json').write_text(json.dumps(npt))
            for key,value in [('experiment_fingerprint','old-code'),('input_sha256','old-input'),
                              ('provenance_sha256','old-metadata'),('steps',100),('warmup',0),('repeats',5)]:
                for mode in ('nvt','integrator','forces'):
                    record=dict(npt,mode=mode,**{key:value})
                    record['step']={'median_ms':1.2 if mode=='nvt' else .25}
                    record.update(nonbonded={'median_ms':.4},bonded={'median_ms':.3})
                    (root/f'dhfr-openmm-8-{mode}.json').write_text(json.dumps(record))
                with self.subTest(key=key),contextlib.redirect_stdout(io.StringIO()):
                    summarize(root)
                with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
                for field in ('barostat_incremental_ms','integrator_force_free_ms',
                              'nonbonded_diagnostic_ms','bonded_diagnostic_ms'):
                    self.assertNotIn(field,row)
            # Compatible diagnostics still retain noisy negative barostat differences.
            for mode in ('nvt','integrator','forces'):
                record=dict(npt,mode=mode,step={'median_ms':1.2 if mode=='nvt' else .25},
                            nonbonded={'median_ms':.4},bonded={'median_ms':.3})
                (root/f'dhfr-openmm-8-{mode}.json').write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()):summarize(root)
            with open(root/'summary.csv') as f:row=next(csv.DictReader(f))
            self.assertAlmostEqual(float(row['barostat_incremental_ms']),-.2)
            self.assertEqual(float(row['integrator_force_free_ms']),.25)
            self.assertEqual(float(row['nonbonded_diagnostic_ms']),.4)

if __name__=='__main__':unittest.main()
