"""Reject incompatible evidence before comparing matched prescreen timings."""
import json
import math
from pathlib import Path
from statistics import median


def compare(measured, capture, original):
    if capture['fixture_sha256'] != original['fixture_sha256']:
        raise ValueError('Physical input identity mismatch')
    blocks = measured['blocks']
    if capture['blocks'] != blocks or capture['status'] != [blocks, 0, 0, blocks]:
        raise ValueError('Uncovered launch or unsupported general/fallback path')
    if capture['different_force_components'] or capture['force_error']['max_abs'] != 0:
        raise ValueError('Capture changed original forces')
    values = measured['validation']
    if len(values) != 16 or any(values[i] for i in [0, 1, 2, 3, 4, 5, 12, 13, 14, 15]):
        raise ValueError('Mask bits, source features or threshold mismatch')
    if measured['summary_mismatches'] != [0, 0]:
        raise ValueError('Timed output contract mismatch')
    counters = original['records'][0]['counters']
    expected = [counters['fast_raw_geometry'], counters['fast_retained']]
    if values[6:8] != expected or values[8:10] != expected or values[10:12] != expected:
        raise ValueError('Capture and original cuPo queue counts differ')
    if measured['mask_words'] != blocks*736*22 or measured['block'] != 512:
        raise ValueError('Input/output dimension mismatch')
    if 'before/after each accepted timing round' not in measured['resource_policy']:
        raise ValueError('Missing resource checks')
    times = {}
    for key in ['own_ms', 'vendor_replay_ms', 'own_source_prepare_ms']:
        samples = measured[key]
        if len(samples) != 7 or any(not math.isfinite(x) or x <= 0 for x in samples):
            raise ValueError('Invalid timing samples')
        times[key] = median(samples)
    if measured['calls_per_sample'] != 50 or measured['warmup'] != 20:
        raise ValueError('Different timing recipe')
    return dict(atoms=capture['atoms'], blocks=blocks, geometric_pairs=expected[0],
                retained_pairs=expected[1], own_ms=times['own_ms'],
                vendor_extracted_replay_ms=times['vendor_replay_ms'],
                replay_speedup=times['vendor_replay_ms']/times['own_ms'],
                replay_time_reduction_percent=100*(1-times['own_ms']/times['vendor_replay_ms']),
                own_source_prepare_separate_ms=times['own_source_prepare_ms'],
                masks_bitwise_equal=True, integrated_force_speedup_measured=False)


def main():
    root = Path(__file__).resolve().parents[1]
    folder = Path(__file__).resolve().parent/'results'
    result = dict(boundary='captured cached source features and target coordinates -> masks/count/hash summaries; includes staging and target encoding; excludes source encoding, cell construction, queue compaction and forces',
                  aggregation='median of seven CUDA-event batch means, fifty calls per batch; alternating implementation order',
                  source_encoding='validated bitwise against original captured features; timed separately without vendor counterpart',
                  cases=[])
    for scale in [45, 90]:
        load = lambda name: json.loads((folder/name).read_text())
        original = json.loads((root/f'cupo_counts/results/count-{scale}.json').read_text())
        result['cases'].append(compare(load(f'final-{scale}.json'), load(f'capture-{scale}.json'), original))
    (folder/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
