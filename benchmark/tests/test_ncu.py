import tempfile
from pathlib import Path
import unittest


class NcuCsvTest(unittest.TestCase):
    def parse(self,text):
        try:
            from profiling_tools.ncu import read_ncu_csv
        except ModuleNotFoundError:self.fail('NCU CSV adapter is missing')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ncu.csv';path.write_text(text)
            return read_ncu_csv(path)

    def test_wide_raw_export_skips_unit_row_and_preserves_launch_dimensions(self):
        rows=self.parse('"ID","Kernel Name","Block Size","Grid Size","gpu__time_duration.sum","launch__registers_per_thread"\n'
                        '"","","","","ns","register/thread"\n'
                        '"0","pair","(512, 1, 1)","(20631, 1, 1)","1,042,688","64"\n')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['block'],'(512, 1, 1)')
        self.assertEqual(rows[0]['metrics']['gpu__time_duration.sum'],1042688)
        self.assertEqual(rows[0]['metrics']['launch__registers_per_thread'],64)

    def test_vertical_export_groups_metrics_by_launch(self):
        rows=self.parse('"ID","Kernel Name","Block Size","Grid Size","Metric Name","Metric Unit","Metric Value"\n'
                        '"0","pair","(64, 1, 1)","(100, 1, 1)","Duration","ns","1000"\n'
                        '"0","pair","(64, 1, 1)","(100, 1, 1)","Compute (SM) Throughput","%","75.25"\n')
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['metrics']['Compute (SM) Throughput'],75.25)

    def test_compact_metrics_keep_dram_distinct_from_memory_hierarchy(self):
        from profiling_tools.ncu import compact_launches
        text=('"ID","Kernel Name","Block Size","Grid Size","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"\n'
              '"","","","","%","%"\n'
              '"0","pair","(512,1,1)","(10,1,1)","1.41","75.28"\n')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ncu.csv';path.write_text(text)
            row=compact_launches(path)[0]
        self.assertEqual(row['dram_util_percent'],1.41)
        self.assertEqual(row['memory_util_percent'],75.28)

    def test_compact_export_rejects_scaled_units_instead_of_mislabeling_ns(self):
        from profiling_tools.ncu import compact_launches
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'ncu.csv'
            path.write_text('"ID","Kernel Name","gpu__time_duration.sum"\n'
                            '"","","msecond"\n"0","pair","1.04"\n')
            with self.assertRaisesRegex(ValueError,'print-units base'):compact_launches(path)
