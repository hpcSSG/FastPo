"""Attach audited run identity to unmodified CUDA sample/validation arrays."""
import hashlib
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
metadata = json.loads((folder / 'cuda_metadata.json').read_text())
metadata['run_command'] = ('CUDA_VISIBLE_DEVICES=3 ./dhfr_pair '
    '/public-data/malixian/npt-benchmark/dhfr-matched/final/dhfr-REPLICATION.bin 0 '
    '> cuda-dhfr-REPLICATION.json')
metadata['input_directory'] = '/public-data/malixian/npt-benchmark/dhfr-matched/final'
metadata['same_physical_gpu_as_final_vendor_profiles'] = True
assert hashlib.sha256((folder / 'dhfr_pair.cu').read_bytes()).hexdigest() == metadata['source_sha256']
hashes = {
    1: 'f19dc3f19e29089d570f46b1a7f913728caf1a07aa737d4297ce0cf8be891769',
    45: 'ee7251a8e602f29918d3cb1a86f92cfa3e7b229df549f832118317b3794a538d',
    90: '0ce1be260b86f73bd677f7a943cc8389950d7e43d188fed833ac8b36c44df843',
}
for replication, digest in hashes.items():
    filename = folder / f'cuda-dhfr-{replication}.json'
    data = json.loads(filename.read_text())
    assert data['id_coverage_bijection']
    for variant in data['variants']:
        assert variant['nonfinite'] == 0
        assert variant['compared_components'] == 3*data['n']
        assert all(len(variant[k]) == 21 for k in ('pair_ms', 'exception_scatter_ms', 'total_ms'))
    data['metadata'] = dict(metadata,
        input_path=f"{metadata['input_directory']}/dhfr-{replication}.bin",
        input_sha256=digest,
        input_sha256_verified_on_remote=True)
    with filename.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(data, indent=2)+'\n')
with (folder / 'cuda_metadata.json').open('w', encoding='utf-8', newline='\n') as stream:
    stream.write(json.dumps(metadata, indent=2)+'\n')
