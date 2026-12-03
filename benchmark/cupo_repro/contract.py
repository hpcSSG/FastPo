"""Shared capture dimensions and independently checkable summary semantics."""
SNAPSHOT_WORDS = 8128
MAX_TARGETS = 736
CHUNKS = 11


def logical_targets(center, plane):
    if not 0 <= center <= 352 or not 0 <= plane <= 384:
        raise ValueError('Unsupported fast target counts')
    return range(center+plane)


def summary(raw, final):
    if len(raw) != 11 or len(final) != 11:
        raise ValueError('Expected eleven masks')
    values = []
    for masks in (raw, final):
        values.append(sum(bin(int(x)).count('1') for x in masks))
    for masks in (raw, final):
        checksum = 0
        for j, mask in enumerate(masks):
            shift = 3*j % 32
            checksum ^= ((mask << shift) | (mask >> ((32-shift) % 32))) & 0xffffffff
        values.append(checksum)
    return values
