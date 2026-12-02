from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import profile_case

class ProfileTest(unittest.TestCase):
    def test_stats_reads_explicit_sqlite_export(self):
        with tempfile.TemporaryDirectory() as folder:
            output=str(Path(folder)/'case')
            with patch('sys.argv',['profile_case.py','--output',output,'--gpu','7']),patch('subprocess.run') as run:
                profile_case.main()
            calls=[call.args[0] for call in run.call_args_list]
            stats=next(cmd for cmd in calls if 'stats' in cmd)
            self.assertEqual(Path(stats[-1]),Path(output+'.sqlite').resolve())

if __name__=='__main__':unittest.main()
