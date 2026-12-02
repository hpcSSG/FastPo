"""Runtime library and script paths."""
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]

def cuda_runtime_path(prefix):
    lib=Path(prefix)/'lib'
    candidates=[lib/'libcudart.so']+sorted(lib.glob('libcudart.so.*'))
    for path in candidates:
        if path.is_file():return path
    raise FileNotFoundError('CUDA runtime library not found in '+str(lib))
