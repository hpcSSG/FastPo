"""Bind independent kernel entry to the observed native ABI for launch testing."""
import argparse
import hashlib
import json
from pathlib import Path
from cupo_counts.instrument import SYMBOL


def bind(text):
    original='.visible .entry fastpo_piece_force('
    if text.count(original)!=1 or not any(x in text for x in ['fastpo_counts[32]', 'fastpo_counts[256]']):
        raise ValueError('Unexpected independent kernel module')
    return text.replace(original,'.visible .entry '+SYMBOL+'(',1)


def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args()
    data=bind(Path(a.input).read_text()).encode()
    Path(a.output).write_bytes(data)
    meta=dict(entry=SYMBOL,sha256=hashlib.sha256(data).hexdigest(),vendor_instructions_included=False)
    Path(a.output+'.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))


if __name__=='__main__':main()
