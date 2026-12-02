"""Portable, unpadded real-system input shared by CUDA and vendor runners."""
import struct
from pathlib import Path


def write_fixture(path, particles, exceptions, forces, constants):
    if not particles or len(forces) != len(particles):
        raise ValueError('One reference force is required per particle')
    if len(constants) != 5 or any(len(x) != 6 for x in particles) or any(len(x) != 3 for x in forces):
        raise ValueError('Invalid fixture dimensions')
    with Path(path).open('wb') as out:
        out.write(struct.pack('<III5f', 0x44484652, len(particles), len(exceptions), *constants))
        for row in particles: out.write(struct.pack('<6f', *row))
        for row in exceptions: out.write(struct.pack('<ii3f', *row))
        for row in forces: out.write(struct.pack('<3d', *row))


def read_fixture(path):
    import numpy as np
    with Path(path).open('rb') as stream:
        magic, n, ne, *constants = struct.unpack('<III5f', stream.read(32))
        if magic != 0x44484652: raise ValueError('Invalid fixture magic')
        particles = np.frombuffer(stream.read(n*24), dtype='<f4').reshape(n,6).copy()
        exdtype = np.dtype([('i','<i4'),('j','<i4'),('q','<f4'),('s','<f4'),('e','<f4')])
        exceptions = np.frombuffer(stream.read(ne*20),dtype=exdtype).copy()
        forces = np.frombuffer(stream.read(n*24),dtype='<f8').reshape(n,3).copy()
        if stream.read(1): raise ValueError('Unexpected trailing fixture data')
    return particles, exceptions, forces, constants
