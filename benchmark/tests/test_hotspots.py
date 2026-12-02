import unittest
import json
from pathlib import Path
import sqlite3
import tempfile
from contextlib import closing


class HotspotTest(unittest.TestCase):
    def analysis(self):
        try:
            from profiling_tools.hotspots import aggregate, semantic_group
        except ModuleNotFoundError:
            self.fail('Hotspot analysis module is not implemented')
        return aggregate,semantic_group

    def test_pair_force_and_neighbor_update_are_distinct_from_reciprocal(self):
        _,group=self.analysis()
        self.assertEqual(group('ca_piece_352_force::piece_list_force<CaProlate>'),'direct_pair')
        self.assertEqual(group('ca_piece_352_energy::piece_list_energy<CaProlate>'),'direct_pair')
        self.assertEqual(group('cuda_matrix_rowsort<T>'),'cell_list_update')
        self.assertEqual(group('cuda_matrix_migrate<T>'),'cell_list_update')
        self.assertEqual(group('cuda_force_interpolate<T>'),'reciprocal')
        self.assertEqual(group('cuda_charge2grid_per_cell_o4<T>'),'reciprocal')
        self.assertEqual(group('unknown'),'other_nonbonded')

    def test_call_counts_and_nonbonded_denominator_do_not_include_integrator(self):
        aggregate,_=self.analysis()
        rows=[dict(category='nonbonded',kernel='piece_list_force',total_ns='100000',launches='2'),
              dict(category='nonbonded',kernel='cuda_force_interpolate',total_ns='40000',launches='4'),
              dict(category='nonbonded',kernel='cuda_matrix_rowsort',total_ns='30000',launches='3'),
              dict(category='integrator',kernel='langevin',total_ns='900000',launches='10')]
        report=aggregate(rows,steps=10)
        self.assertEqual(report['nonbonded_total_ms'],.17)
        self.assertEqual(report['kernels'][0]['calls_per_step'],.2)
        self.assertEqual(report['kernels'][0]['mean_us'],50)
        self.assertAlmostEqual(report['kernels'][0]['nonbonded_percent'],100/170*100)
        self.assertEqual(report['groups'][1]['group'],'reciprocal')
        self.assertEqual(report['groups'][2]['group'],'cell_list_update')

    def test_unknown_work_is_kept_and_group_totals_are_conserved(self):
        aggregate,_=self.analysis()
        rows=[dict(category='nonbonded',kernel='unknown',total_ns='2500',launches='1')]
        report=aggregate(rows,steps=5)
        self.assertEqual(report['groups'][0]['group'],'other_nonbonded')
        self.assertEqual(report['groups'][0]['nonbonded_percent'],100)
        with self.assertRaises(ValueError):aggregate(rows,steps=0)
        with self.assertRaises(ValueError):aggregate([],steps=5)

    def test_sqlite_distribution_requires_matching_capture_and_sampling(self):
        from profiling_tools.hotspots import load_capture
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'profiles').mkdir();stem='dhfr-cupotential-8'
            identity=dict(status='ok',scenario='dhfr',backend='cupotential',cells=8,atoms=188464,
                          input_sha256='input',provenance_sha256='metadata',steps=5,warmup=50,
                          repeats=2,experiment_fingerprint='version')
            (root/(stem+'-npt.json')).write_text(json.dumps(identity))
            profile=root/'profiles'/(stem+'-operators.json');profile.write_text(json.dumps(identity))
            csv=root/'profiles'/(stem+'-kernels.csv')
            csv.write_text('category,kernel,total_ns,launches\nnonbonded,piece_list_force,4000,2\n')
            with closing(sqlite3.connect(root/'profiles'/(stem+'.sqlite'))) as db:
                db.executescript('CREATE TABLE StringIds(id,value); INSERT INTO StringIds VALUES(1,"piece_list_force"); '
                                 'CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(demangledName,start,end); '
                                 'INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1,0,1000),(1,2000,5000);')
            report=load_capture(root,stem)
            row=report['kernels'][0]
            self.assertEqual(report['capture_steps'],10)
            self.assertEqual(row['median_us'],2)
            self.assertEqual(row['p95_us'],3)
            csv.write_text('category,kernel,total_ns,launches\nnonbonded,piece_list_force,4000,3\n')
            with self.assertRaisesRegex(ValueError,'SQLite/CSV'):load_capture(root,stem)
            profile.write_text(json.dumps(dict(identity,repeats=5)))
            with self.assertRaisesRegex(ValueError,'Mismatched'):load_capture(root,stem)
