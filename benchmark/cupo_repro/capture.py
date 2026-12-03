"""Fail-closed observational PTX capture for the fingerprinted fast prescreen.

Pointers are set by the launch hook. Both buffers must be zeroed before launch.
No vendor PTX is stored in this package; capture changes are not timed kernels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from cupo_counts.instrument import BASE, DYN, SOURCE_SHA, once, thread0

SNAPSHOT_WORDS = 8128
MAX_TARGETS = 736
CHUNKS = 11
MASK_WORDS = MAX_TARGETS * CHUNKS * 2


def _status(index):
    return thread0(f'atom.global.add.u64 %cap_ignored,[fastpo_status+{8*index}],1;\n')


def _snapshot():
    # Uniform CTA point. No original register is changed and no new barrier is
    # introduced. Later writes below byte32256 follow the existing BB157 barrier.
    code = '''{
.reg .u32 i,v,sa,n;
.reg .u64 base,off,addr;
ld.global.u64 base,[fastpo_snapshot_ptr];
mul.wide.u32 off,%r5,32512;
add.u64 base,base,off;
'''
    vals = ['%r30','%r31','%r32','%r33','%r75','n','%r1','%r57',
            '%f353','%f354','%f355','%f356','%r29','%f1']
    body = 'add.u32 n,%r75,%r33;\n'
    for i, value in enumerate(vals):
        body += f'mov.b32 v,{value};\nst.global.u32 [base+{4*i}],v;\n'
    # Host memset supplies the explicit padding words.
    code += thread0(body)
    for name, size, dest in [('s_bg',16,16),('s_qm',11,32),('s_em',11,43)]:
        # s_bg carries a different mangled suffix than ordinary arrays.
        suffix = {'s_bg':'4s_bg','s_qm':'4s_qm','s_em':'4s_em'}[name]
        label = 'CAP_'+name.upper()
        code += f'''mov.u32 i,%tid.x;
setp.ge.u32 %cap_skip,i,{size};
@%cap_skip bra {label}_DONE;
mul.lo.u32 sa,i,4;
mov.u32 v,{BASE}{suffix};
add.u32 sa,sa,v;
ld.shared.u32 v,[sa];
mul.wide.u32 off,i,4;
add.u64 addr,base,off;
st.global.u32 [addr+{dest*4}],v;
{label}_DONE:
'''
    code += f'''mov.u32 i,%tid.x;
CAP_DYNAMIC_LOOP:
mul.lo.u32 sa,i,4;
mov.u32 v,{DYN};
add.u32 sa,sa,v;
ld.shared.u32 v,[sa];
mul.wide.u32 off,i,4;
add.u64 addr,base,off;
st.global.u32 [addr+256],v;
add.u32 i,i,512;
setp.lt.u32 %cap_skip,i,8064;
@%cap_skip bra CAP_DYNAMIC_LOOP;
}}
'''
    return code


def _mask_store(reg, chunk, stage):
    return f'''{{
.reg .u32 idx;
.reg .u64 base,off;
setp.ge.u32 %cap_skip,%r84,736;
@%cap_skip bra CAP_MASK_{chunk}_{stage}_DONE;
ld.global.u64 base,[fastpo_masks_ptr];
mad.lo.u32 idx,%r5,736,%r84;
mad.lo.u32 idx,idx,22,{2*chunk+stage};
mul.wide.u32 off,idx,4;
add.u64 base,base,off;
st.global.u32 [base],{reg};
CAP_MASK_{chunk}_{stage}_DONE:
}}
'''


def generate(entry):
    if hashlib.sha256(entry.encode()).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected PTX identity')
    prefix = ('.version 9.4\n.target sm_90\n.address_size 64\n'
              f'.extern .shared .align 16 .b8 {DYN}[];\n'
              '.visible .global .align 8 .u64 fastpo_snapshot_ptr;\n'
              '.visible .global .align 8 .u64 fastpo_masks_ptr;\n'
              '.visible .global .align 8 .u64 fastpo_counts[32];\n'
              '.visible .global .align 8 .u64 fastpo_status[4];\n')
    entry = once(entry,'.reg .b64 %rd<159>;',
                 '.reg .b64 %rd<159>;\n.reg .pred %cap_skip;\n.reg .u64 %cap_ignored;')
    entry = once(entry,'ld.param.s8 %rs11,',_status(3)+'ld.param.s8 %rs11,')
    anchor = f'ld.shared.u32 %r75, [{BASE}8s_nplate];'
    entry = once(entry,anchor,anchor+'\n'+_snapshot())
    pattern = re.compile(r'prmt\.b32\s+(%r\d+),[^;]+;\s*not\.b32\s+(%r\d+),\s*\1;\s*selp\.b32\s+(%r\d+),\s*\2,\s*0,\s*(%p\d+);')
    matches = list(pattern.finditer(entry))
    if len(matches) != 22:
        raise ValueError('Expected two groups of eleven geometric masks')
    edits = []
    for chunk,m in enumerate(matches[:11]):
        tail = entry[m.end():matches[chunk+1].start()]
        pop = re.search(r'popc\.b32\s+%r\d+,\s*'+re.escape(m[3])+r';',tail)
        if not pop:
            raise ValueError(f'Missing final mask popcount {chunk}')
        edits += [(m.end(), '\n'+_mask_store(m[3],chunk,0)),
                  (m.end()+pop.end(), '\n'+_mask_store(m[3],chunk,1))]
    for at,code in sorted(edits,reverse=True):
        entry = entry[:at]+code+entry[at:]
    entry = once(entry,'shr.u32 %r764, %r763, 18;',
                 'shr.u32 %r764, %r763, 18;\n'+_status(0))
    entry = once(entry,'$L__BB75_158:\nbar.sync 0;',
                 '$L__BB75_158:\nbar.sync 0;\n'+_status(1))
    entry = once(entry,'$L__BB75_159:', '$L__BB75_159:\n'+_status(2))
    output = prefix+entry
    return output, dict(source_sha256=SOURCE_SHA,
                        output_sha256=hashlib.sha256(output.encode()).hexdigest(),
                        snapshot_words=SNAPSHOT_WORDS, max_targets=MAX_TARGETS,
                        chunks=CHUNKS, mask_words=MASK_WORDS,
                        mask_stages=['raw_geometry_with_target_valid','final_retained'],
                        status_names=['fast_commits','fast_fallbacks','general_ctas','entry_ctas'],
                        captures_fast_attempts=True, requires_zeroed_buffers=True,
                        snapshot_includes_unused_shared_bytes=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    output,metadata = generate(Path(args.input).read_text())
    Path(args.output).write_text(output)
    Path(args.output+'.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
