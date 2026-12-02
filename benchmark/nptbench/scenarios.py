"""Scenario inputs and content digests."""
import hashlib
from pathlib import Path

SCENARIOS = ('1aki', 'dhfr', 'bace', 'apoa1')

def read_input(root, scenario):
    import gzip
    from openmm import app
    path = Path(root)/scenario/'input.pdb.gz'
    with gzip.open(path,'rt') as stream:
        pdb = app.PDBFile(stream)
    return pdb, hashlib.sha256(path.read_bytes()).hexdigest()
