"""CPU-only reproduction of the target-aggregation patch checks.

Example on the benchmark host:
  python3 verify_patch.py --source-root /path/to/official-openmm-checkout \
      --patched-root /path/to/openmm-accum-src

Reads the clean 8.4.0 Git object, applies the two actual local patch files to
temporary copies of only their affected files, and invokes a C++ preprocessor.
No source checkout is changed, no compilation/linking occurs, and CUDA is unused.
Without --source-root only the arithmetic model runs; that mode explicitly does
not claim patch or source verification.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import tempfile

BASE_REVISION = '47684368dbbe4185d068be77d32a962059cfc37c'
FILES = ('platforms/cuda/src/CudaNonbondedUtilities.cpp',
         'platforms/cuda/src/kernels/nonbonded.cu')
MASK = (1 << 64)-1


def command(arguments, cwd=None):
    return subprocess.check_output(arguments, cwd=cwd, stderr=subprocess.STDOUT)


def original_updates(events, count):
    result = [[0, 0, 0] for _ in range(count)]
    for target, value in events:
        if target < count:
            result[target] = [(a+b) & MASK for a, b in zip(result[target], value)]
    return result


def segmented_updates(events, count):
    result = [[0, 0, 0] for _ in range(count)]
    pending = None
    sums = [0, 0, 0]

    def flush():
        if pending is not None and pending < count:
            result[pending] = [(a+b) & MASK for a, b in zip(result[pending], sums)]

    for target, value in events:
        if pending != target:
            flush()
            pending = target
            sums = [0, 0, 0]
        sums = [(a+b) & MASK for a, b in zip(sums, value)]
    flush()
    return result


def verify_model(trials=10000):
    # Values are the signed results of EACH tile's existing realToFixedPoint,
    # not floating forces summed across tiles. Conversion remains in the kernel.
    extremes = [-(1 << 63), -1, 0, 1, (1 << 63)-1]
    cases = [[], [(0, (1, -1, 0))],
             [(0, (x, y, z)) for x, y, z in itertools.product(extremes, repeat=3)],
             [(0, (1, 2, 3)), (1, (-4, -5, -6)), (0, (7, 8, 9))],
             [(3, (1, 2, 3)), (0, (4, 5, 6)), (3, (7, 8, 9))]]
    for events in cases:
        assert original_updates(events, 3) == segmented_updates(events, 3)
    rng = random.Random(20261203)
    for trial in range(trials):
        count = rng.randrange(1, 80)
        events = []
        for _ in range(rng.randrange(0, 35)):
            target = rng.randrange(count+8)
            for _ in range(rng.randrange(1, 18)):
                value = tuple(rng.randrange(-(1 << 63), 1 << 63) for _ in range(3))
                events.append((target, value))
        expected = original_updates(events, count)
        assert expected == segmented_updates(events, count), trial
        # A warp may begin/end in the middle of a same-target run. Separate
        # partial sums from the two warps must still equal all per-tile updates.
        boundary = rng.randrange(len(events)+1)
        left = segmented_updates(events[:boundary], count)
        right = segmented_updates(events[boundary:], count)
        combined = [[(a+b) & MASK for a, b in zip(x, y)] for x, y in zip(left, right)]
        assert expected == combined, ('split', trial, boundary)
    return {'randomized_cases': trials, 'deterministic_cases': len(cases),
            'warp_boundary_splits_checked': trials, 'status': 'equal'}


def preprocess(compiler, filename, neighbor, forces, energy, enabled=False):
    arguments = [compiler, '-E', '-P', '-x', 'c++']
    for active, macro in ((neighbor, 'USE_NEIGHBOR_LIST'),
                          (forces, 'INCLUDE_FORCES'), (energy, 'INCLUDE_ENERGY'),
                          (enabled, 'FASTPO_FORCE_ACCUMULATE_TARGET')):
        if active:
            arguments.append('-D'+macro+'=1')
    arguments.append(str(filename))
    return command(arguments).decode().split()


def verify_source(source_root, patch_directory, compiler, patched_root=None):
    source_root = source_root.resolve()
    pristine = {name: command(['git', '-C', str(source_root), 'show',
                               BASE_REVISION+':'+name]) for name in FILES}
    identities = {}
    with tempfile.TemporaryDirectory(prefix='fastpo-patch-verify-') as temporary:
        working = Path(temporary)
        clean_kernel = working/'original_nonbonded.cu'
        clean_kernel.write_bytes(pristine[FILES[1]])
        for name, content in pristine.items():
            destination = working/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
        for patch_name in ('openmm.patch', 'target_accum.patch'):
            patch = (patch_directory/patch_name).resolve()
            identities[patch_name] = hashlib.sha256(patch.read_bytes()).hexdigest()
            command(['git', 'apply', '--check', str(patch)], cwd=working)
            command(['git', 'apply', str(patch)], cwd=working)
        for name in FILES:
            content = (working/name).read_bytes()
            identities[name] = hashlib.sha256(content).hexdigest()
            if patched_root is not None:
                assert (patched_root/name).read_bytes() == content, ('patched-file mismatch', name)
        kernel = working/FILES[1]
        text = kernel.read_text()
        # Tie the arithmetic model to the actual applied kernel statements.
        for axis in 'XYZ':
            assert text.count('targetForce'+axis+' += static_cast<unsigned long long>'
                              '(realToFixedPoint(force.'+axis.lower()+'));') == 1
        assert text.count('if (accumulatedTarget < NUM_ATOMS) {') == 2
        assert 'unsigned int accumulatedTarget = 0xFFFFFFFFu;' in text
        assert 'targetForceX = targetForceY = targetForceZ = 0;' in text
        assert 'accumulatedTarget = atom1;' in text
        off_count = inactive_count = 0
        for neighbor, forces, energy in itertools.product((False, True), repeat=3):
            original = preprocess(compiler, clean_kernel, neighbor, forces, energy)
            assert original == preprocess(compiler, kernel, neighbor, forces, energy), (
                'macro-off mismatch', neighbor, forces, energy)
            off_count += 1
            if not (neighbor and forces):
                assert original == preprocess(compiler, kernel, neighbor, forces, energy, True), (
                    'inactive macro-on mismatch', neighbor, forces, energy)
                inactive_count += 1
    return {'base_revision': BASE_REVISION, 'patches_applied': True,
            'macro_off_equal_combinations': off_count,
            'macro_on_inactive_equal_combinations': inactive_count,
            'patched_tree_byte_match': patched_root is not None, 'sha256': identities}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--patched-root', type=Path)
    parser.add_argument('--patch-directory', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--compiler', default='g++')
    arguments = parser.parse_args()
    if arguments.patched_root and not arguments.source_root:
        parser.error('--patched-root requires --source-root')
    result = {'arithmetic_model': verify_model()}
    if arguments.source_root:
        result['actual_patch_and_source'] = verify_source(arguments.source_root,
            arguments.patch_directory, arguments.compiler, arguments.patched_root)
    else:
        result['actual_patch_and_source'] = 'NOT CHECKED: provide --source-root'
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
