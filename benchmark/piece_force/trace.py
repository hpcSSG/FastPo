"""Read actual GPU body durations, rejecting wrong variants or launch coverage."""
import sqlite3
from contextlib import closing
from statistics import median


def read_trace(path, calls, expected_grid):
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute('SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start').fetchall()
    pieces = [row for row in rows if 'piece_list_force' in row[0]]
    if any('ca_piece_352_force::piece_list_force' not in row[0] for row in pieces):
        raise ValueError('Different tuned piece variant')
    if len(pieces) != calls:
        raise ValueError('Incomplete piece launch coverage')
    dimensions = (expected_grid, 1, 1, 512, 1, 1)
    if any(tuple(row[3:9]) != dimensions for row in pieces):
        raise ValueError('Different grid/block dimensions')
    samples = [(row[2]-row[1])/1e6 for row in pieces]
    if any(x <= 0 for x in samples):
        raise ValueError('Nonpositive kernel duration')
    return dict(kernel=pieces[0][0], calls=calls, samples_ms=samples,
                median_ms=median(samples), grid=list(dimensions[:3]), block=list(dimensions[3:]),
                registers_per_thread=sorted(set(row[9] for row in pieces)),
                static_shared_bytes=sorted(set(row[10] for row in pieces)),
                dynamic_shared_bytes=sorted(set(row[11] for row in pieces)),
                timing='Nsight Systems actual GPU kernel body duration')
