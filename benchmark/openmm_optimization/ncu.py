"""Capture three diagnostic native-kernel launches per isolated source recipe.

Run from benchmark with ``python -m openmm_optimization.ncu --help``.
NCU itself uses the system driver; only its target preloads the compatibility
driver. Profiled API wall times must never be used to rank configurations.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from profiling_tools.ncu import METRICS, read_ncu_csv
from .reservation import Reservation
from .sweep import ensure_idle


TMPDIR = '/public-data/malixian/npt-benchmark/cupo-hotspots/ncu-tmp'
EXTRA_METRICS = {
    'dram_read_bytes': 'dram__bytes_read.sum',
    'dram_write_bytes': 'dram__bytes_write.sum',
    'l2_traffic_bytes': 'lts__t_bytes.sum',
    'global_reduction_sectors': 'l1tex__t_sectors_pipe_lsu_mem_global_op_red.sum',
    'global_atomic_sectors': 'l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum',
}
CONFIGS = [
    ('default', {}),
    ('best', {'CACHE_CONFIG': 'l1', 'BLOCK_SIZE': '512'}),
    ('aggregate', {'CACHE_CONFIG': 'l1', 'BLOCK_SIZE': '512', 'ACCUMULATE_TARGET': '1'}),
]
WRAPPER = 'export LD_PRELOAD="$1${LD_PRELOAD:+:$LD_PRELOAD}"; shift; exec "$@"'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_identity(plugin, source_root=None):
    """Record helper/patch hashes and actual build sources when discoverable."""
    here = Path(__file__).resolve().parent
    result = {'helper_and_patch_sha256': {
        name: sha256(here/name) for name in
        ('ncu.py', 'case.py', 'openmm.patch', 'target_accum.patch')
    }}
    if source_root is None:
        cache = Path(plugin).resolve().parent/'CMakeCache.txt'
        if cache.exists():
            for line in cache.read_text().splitlines():
                if line.startswith('CMAKE_HOME_DIRECTORY:INTERNAL='):
                    source_root = line.split('=', 1)[1]
                    break
    if source_root is None:
        raise ValueError('Cannot locate build sources; provide --source-root')
    root = Path(source_root).resolve()
    names = ('platforms/cuda/src/CudaNonbondedUtilities.cpp',
             'platforms/cuda/src/kernels/nonbonded.cu')
    result.update(source_root=str(root), source_sha256={name: sha256(root/name) for name in names})
    return result


def summarize(path):
    rows = read_ncu_csv(path)
    if len(rows) != 3 or any(row['kernel'] != 'computeNonbonded' for row in rows):
        raise RuntimeError('Expected exactly three computeNonbonded launches')
    aliases = dict(METRICS, **EXTRA_METRICS)
    samples = []
    for row in rows:
        sample = dict(row, **{key: row['metrics'].get(metric) for key, metric in aliases.items()})
        required = ('sm_util_percent', 'memory_util_percent', 'dram_util_percent',
                    'achieved_occupancy_percent', *EXTRA_METRICS)
        if any(sample[key] is None for key in required):
            raise RuntimeError('Missing required NCU metric in launch '+str(row['id']))
        samples.append(sample)
    medians = {key: statistics.median(row[key] for row in samples)
               for key in aliases if all(row[key] is not None for row in samples)}
    return {'samples': samples, 'medians': medians, 'csv_sha256': sha256(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'output', 'plugin', 'driver'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--gpu', default='2')
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--ncu', default='/usr/local/cuda-12.8/bin/ncu')
    p.add_argument('--source-root')
    a = p.parse_args()
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    plugin = str(Path(a.plugin).absolute())
    driver = str(Path(a.driver).resolve())
    fixture = Path(a.data_root).resolve()/'dhfr-90.bin'
    fixture_metadata = json.loads(fixture.with_suffix('.json').read_text())
    fixture_hash = sha256(fixture)
    if fixture_metadata['fixture_sha256'] != fixture_hash or fixture_metadata['atoms'] != 2120220:
        raise ValueError('Expected matching 2,120,220-atom fixture metadata')
    sources = source_identity(plugin, a.source_root)
    # Preserve caller PYTHONPATH, but never inject the private driver into NCU.
    tool_env = {k: v for k, v in os.environ.items()
                if not k.startswith('FASTPO_') and k not in ('LD_PRELOAD', 'OPENMM_PLUGIN_DIR')}
    tool_env.update(CUDA_VISIBLE_DEVICES=a.gpu, TMPDIR=TMPDIR,
                    LC_ALL='C.UTF-8', LANG='C.UTF-8', PYTHONUTF8='1')
    prefix = Path(a.python).absolute().parent.parent
    gconv = prefix/'x86_64-conda-linux-gnu/sysroot/lib64/gconv'
    if gconv.is_dir(): tool_env['GCONV_PATH'] = str(gconv)
    Path(TMPDIR).mkdir(parents=True, exist_ok=True)
    policy = dict(profiled=True, diagnostic_only=True, replay='kernel', cache_control='all',
                  clock_control='none', launch_skip=2, launch_count=3, warmup=30, calls=8,
                  kernel='computeNonbonded', sections=['SpeedOfLight', 'LaunchStats', 'Occupancy'],
                  extra_metrics=EXTRA_METRICS, plugin=plugin, plugin_sha256=sha256(plugin),
                  compatibility_driver=driver, compatibility_driver_sha256=sha256(driver),
                  fixture_sha256=fixture_hash, fixture_metadata=fixture_metadata, **sources)
    policy['ncu_version'] = subprocess.check_output([a.ncu, '--version'], env=tool_env, text=True)
    policy['gpu_identity'] = subprocess.check_output(['nvidia-smi', '--id='+a.gpu,
        '--query-gpu=uuid,name,driver_version', '--format=csv,noheader'], env=tool_env, text=True).strip()
    (out/'capture-policy.json').write_text(json.dumps(policy, indent=2)+'\n')
    records = []
    with Reservation(a.gpu, driver):
        owner = (os.getpid(),)
        for name, settings in CONFIGS:
            target = out/name
            complete = target.with_suffix('.complete'); complete.unlink(missing_ok=True)
            ensure_idle(a.gpu, owner)
            env = dict(tool_env, OPENMM_PLUGIN_DIR=str(Path(plugin).parent))
            env.update({'FASTPO_FORCE_'+key: value for key, value in settings.items()})
            command = [a.ncu, '--target-processes', 'all', '--profile-from-start', 'off',
                '--kernel-name-base', 'function', '--kernel-name', 'computeNonbonded',
                '--launch-skip', '2', '--launch-count', '3', '--replay-mode', 'kernel',
                '--cache-control', 'all', '--clock-control', 'none',
                '--section', 'SpeedOfLight', '--section', 'LaunchStats', '--section', 'Occupancy',
                '--metrics', ','.join(EXTRA_METRICS.values()), '--force-overwrite', '--export', str(target),
                '/bin/sh', '-c', WRAPPER, 'sh', driver, a.python,
                '-m', 'openmm_optimization.case', str(fixture), '--output', str(target)+'.json',
                '--profile', '--warmup', '30', '--calls', '8', '--expected-plugin', plugin]
            with target.with_suffix('.log').open('w') as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            # Never accept a capture after another owner appeared, even on tool failure.
            ensure_idle(a.gpu, owner)
            result.check_returncode()
            with target.with_suffix('.csv').open('w') as stream:
                subprocess.run([a.ncu, '--import', str(target)+'.ncu-rep', '--page', 'raw',
                    '--csv', '--print-units', 'base'], env=tool_env, stdout=stream, check=True)
            record = summarize(target.with_suffix('.csv'))
            case = json.loads(target.with_suffix('.json').read_text())
            expected_settings = {'FASTPO_FORCE_'+key: value for key, value in settings.items()}
            if (case['settings'] != expected_settings or case['fixture_sha256'] != fixture_hash
                    or not case['profiled'] or case['calls'] != 8 or case['warmup'] != 30
                    or not math.isfinite(case['post_accuracy']['nrmse'])
                    or case['post_accuracy']['nrmse'] > 1e-4
                    or case['library_sha256'].get(str(Path(plugin).resolve())) != policy['plugin_sha256']):
                raise RuntimeError('Profiled case metadata does not match recipe')
            record.update(name=name, settings=expected_settings, profile_policy=policy)
            ensure_idle(a.gpu, owner)
            records.append(record)
            (out/'metrics.json').write_text(json.dumps(records, indent=2)+'\n')
            complete.write_text('Three diagnostic launches; owner-only GPU checks passed before/after\n')
            print('NCU COMPLETED', name, flush=True)


if __name__ == '__main__':
    main()
