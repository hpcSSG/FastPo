"""Build shared cell candidates for the extracted DHFR screening microbenchmark.

This is a common cell-based candidate input, not cuPo's private piece list or
OpenMM's optimized neighbor list. Original atom order is retained. Periodic
cells have nominal width cutoff: floor(box/cutoff) cells tile each axis, so
their actual widths are >= cutoff and the neighboring 27 cells are sufficient.
Each occupied cell is split into pieces of at most 64 target atoms; each piece
screens all atoms in those neighboring cells (including itself). No exclusions,
distance filtering, force calculation, or GPU execution is performed here.

Example (run on the host holding the real fixtures)::

    python benchmark/screening/prepare.py --input \
      /public-data/malixian/npt-benchmark/dhfr-matched/final/dhfr-45.bin \
      --output dhfr-45-screen.bin

Binary layout, little endian: <8sQQQ4fQ header (magic SCRN0001, N, M, L,
cutoff, lx, ly, lz, totalMasks), float32[N,4] positions (w=0), int32[M,64]
targets (-1 padding), uint64[M+1] neighbor offsets, int32[L] neighbors (-1
padding to 32 per piece), uint64[M+1] mask offsets. Each mask group reserves
64 uint32 masks, one per target row, including padded target rows.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import struct
import sys

import numpy as np

# Support both direct script execution and import from benchmark's module root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dhfr_matched.fixture import read_fixture


HEADER = struct.Struct('<8sQQQ4fQ')


def build_candidates(xyz, cutoff, box):
    """Return binary arrays and statistics, using O(N log N) spatial sorting."""
    xyz = np.asarray(xyz, dtype=np.float32)
    box = np.asarray(box, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Positions must be finite N x 3 coordinates')
    if (box.shape != (3,) or not np.isfinite(box).all() or
            np.any(box <= 0) or not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError('Positive finite cutoff and orthorhombic box required')
    n = len(xyz)
    if n > np.iinfo(np.int32).max:
        raise ValueError('Original atom indices must fit int32')
    grid = np.maximum(1, np.floor(box / cutoff)).astype(np.int64)
    # Python integer cell keys avoid overflow and avoid allocating a dense grid.
    coords = np.floor(np.remainder(xyz.astype(np.float64), box) / (box/grid)).astype(np.int64)
    coords = np.minimum(coords, grid-1)
    order = np.lexsort((np.arange(n), coords[:, 2], coords[:, 1], coords[:, 0]))
    sorted_coords = coords[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(sorted_coords[1:] != sorted_coords[:-1], axis=1)), n]
    cells = {}
    if n:
        for a, b in zip(starts[:-1], starts[1:]):
            cells[tuple(sorted_coords[a])] = order[a:b].astype('<i4')
    pieces = sum((len(atoms)+63)//64 for atoms in cells.values())
    positions = np.zeros((n, 4), dtype='<f4')
    positions[:, :3] = xyz
    targets = np.full((pieces, 64), -1, dtype='<i4')
    offsets = np.zeros(pieces+1, dtype='<u8')
    mask_offsets = np.zeros(pieces+1, dtype='<u8')
    chunks = []
    logical_pairs = 0
    neighbor_counts = []
    p = 0
    for cell, atoms in cells.items():
        keys = sorted({tuple((int(cell[d])+delta[d]) % int(grid[d]) for d in range(3))
                       for delta in itertools.product((-1, 0, 1), repeat=3)})
        adjacent = [cells[key] for key in keys if key in cells]
        neighbors = np.concatenate(adjacent)
        count = len(neighbors)
        padded = np.full((count+31)//32*32, -1, dtype='<i4')
        padded[:count] = neighbors
        for a in range(0, len(atoms), 64):
            target = atoms[a:a+64]
            targets[p, :len(target)] = target
            chunks.append(padded)
            offsets[p+1] = int(offsets[p])+len(padded)
            mask_offsets[p+1] = int(mask_offsets[p])+64*(len(padded)//32)
            logical_pairs += len(target)*count
            neighbor_counts.append(count)
            p += 1
    neighbors = np.concatenate(chunks) if chunks else np.empty(0, dtype='<i4')
    occupancy = [len(atoms) for atoms in cells.values()]
    stats = dict(atoms=n, pieces=pieces, neighbor_entries=len(neighbors),
                 total_masks=int(mask_offsets[-1]), logical_candidate_pairs=logical_pairs,
                 padded_candidate_pairs=64*len(neighbors),
                 target_occupancy=n/(64*pieces) if pieces else 0.0,
                 neighbor_occupancy=sum(neighbor_counts)/len(neighbors) if len(neighbors) else 0.0,
                 grid_shape=grid.tolist(), cell_widths=(box/grid).tolist(),
                 occupied_cells=len(cells), cell_population_min=min(occupancy, default=0),
                 cell_population_max=max(occupancy, default=0),
                 cell_population_mean=float(np.mean(occupancy)) if occupancy else 0.0,
                 neighbors_per_piece_min=min(neighbor_counts, default=0),
                 neighbors_per_piece_max=max(neighbor_counts, default=0))
    return (positions, targets, offsets, neighbors, mask_offsets), stats


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(input_path, output_path):
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Output must differ from the source DHFR fixture')
    particles, _, _, constants = read_fixture(input_path)
    cutoff, _, *box = constants
    arrays, stats = build_candidates(particles[:, :3], cutoff, box)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as stream:
        stream.write(HEADER.pack(b'SCRN0001', stats['atoms'], stats['pieces'],
                                 stats['neighbor_entries'], cutoff, *box, stats['total_masks']))
        for array in arrays:
            array.tofile(stream)
    metadata = dict(schema='SCRN0001', input=str(input_path), output=str(output_path),
                    input_sha256=sha256(input_path), output_sha256=sha256(output_path),
                    output_bytes=output_path.stat().st_size, cutoff=cutoff, box=box,
                    candidate_semantics='All original atoms in unique neighboring periodic cells; self pairs included; no exclusions or distance filtering',
                    provenance='Shared cell candidate list, not private cuPo or optimized OpenMM neighbor list',
                    **stats)
    output_path.with_suffix(output_path.suffix+'.json').write_text(
        json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Existing real DHFR binary fixture')
    parser.add_argument('--output', required=True, help='SCRN0001 binary output')
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output), indent=2))


if __name__ == '__main__':
    main()
