"""Queue and native integer-reduction contracts, independent of CUDA."""


def pack_record(atom, chunk, prefix):
    if not 0 <= atom < 1024 or not 0 <= chunk < 11 or not 0 <= prefix < 262144:
        raise ValueError('Packed record field overflow')
    return (prefix << 14) | (chunk << 10) | atom


def unpack_record(header):
    return header & 1023, (header >> 10) & 15, header >> 14


def queue_slot(record, lj):
    if not 0 <= record < 2048:
        raise ValueError('Queue capacity exceeded')
    return 2047-record if lj else record


def pair_owner(records, ordinal):
    if ordinal < 0:
        raise ValueError('Negative pair ordinal')
    for index, (prefix, mask) in enumerate(records):
        bits = [bit for bit in range(32) if mask >> bit & 1]
        if prefix <= ordinal < prefix+len(bits):
            return index, bits[ordinal-prefix]
    raise ValueError('Pair outside queue')


def native_pair_sum(values):
    return sum(values) & 0xffffffff
