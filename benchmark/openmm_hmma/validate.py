"""Same-plugin off/scalar/HMMA full-output validation, including neighbor rebuilds."""
import argparse
import json
import math
import hashlib
import os
from pathlib import Path
import subprocess
import sys


def compare_forces(value, expected):
    import numpy as np
    if value.shape != expected.shape or not np.isfinite(value).all() or not np.array_equal(value, expected):
        raise ValueError('Prefilter force differs from same-plugin off reference')
    return {'exact_components':value.size, 'components':value.size, 'max_abs':0.0}


def main():
    import numpy as np
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--plugin', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--scales', nargs='+', type=int, default=[45, 90])
    p.add_argument('--audit-only', action='store_true', help='Recheck saved JSON and force arrays without GPU execution')
    a = p.parse_args()
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    plugin = Path(a.plugin).resolve()
    records = []
    for scale in a.scales:
        base = root/f'off-{scale}.json'
        for mode in ('off', 'scalar', 'hmma'):
            output = root/f'{mode}-{scale}.json'
            env = {k:v for k,v in os.environ.items() if not k.startswith('FASTPO_')}
            env.update(OPENMM_PLUGIN_DIR=str(Path(a.plugin).absolute().parent), FASTPO_FORCE_PREFILTER=mode)
            # plugin.parent must contain only the intended CUDA plugin (usually plugins/ symlink).
            command = [sys.executable, '-m', 'openmm_optimization.case',
                       str(Path(a.data_root)/f'dhfr-{scale}.bin'), '--output', str(output),
                       '--validation-only', '--warmup', '2', '--expected-plugin', str(plugin)]
            command += ['--emit-rebuild-reference'] if mode == 'off' else ['--rebuild-reference', str(base)]
            if not a.audit_only:
                with output.with_suffix('.log').open('w') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            item = json.loads(output.read_text())
            gold = json.loads(base.read_text())
            if item['fixture_sha256'] != gold['fixture_sha256'] or item['library_sha256'] != gold['library_sha256']:
                raise ValueError('Fixture or plugin differs between modes')
            if item['settings'] != {'FASTPO_FORCE_PREFILTER':mode}:
                raise ValueError('Unexpected validation settings')
            if item['library_sha256'][str(plugin)] != hashlib.sha256(plugin.read_bytes()).hexdigest():
                raise ValueError('Plugin file differs from recorded plugin')
            pairs = [('initial', output.with_suffix('.forces.npy'), base.with_suffix('.forces.npy'))]
            pairs += [(name, output.with_suffix('.'+name+'.npy'), base.with_suffix('.'+name+'.npy'))
                      for name in ('translated', 'jittered', 'restored')]
            checks = []
            for name, actual, target in pairs:
                value, expected = np.load(actual), np.load(target)
                checks.append(dict(snapshot=name, **compare_forces(value, expected)))
            energy_error = abs(item['direct_energy_kjmol']-gold['direct_energy_kjmol'])/max(1,abs(gold['direct_energy_kjmol']))
            if not math.isfinite(energy_error) or energy_error > 1.e-5:
                raise RuntimeError('Initial energy mismatch')
            records.append({'mode':mode, 'scale':scale, 'forces':checks, 'energy_relative_error':energy_error,
                            'fixture_sha256':item['fixture_sha256'], 'plugin_sha256':item['library_sha256'][str(plugin)]})
            print(json.dumps(records[-1]), flush=True)
    (root/'summary.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()
