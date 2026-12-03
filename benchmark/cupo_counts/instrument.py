"""Generate an instrumented copy of one exact PTX entry, never edit libcupo.

Only accepts the previously fingerprinted entry. Vendor PTX remains outside Git.
Counters are observational; runtime force and launch-coverage validation required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

SOURCE_SHA='301ee4e61617d06ef6b78759288352be9521ee5a587d00d6236e64de846fc0af'
SYMBOL='_ZN18ca_piece_352_force16piece_list_forceI7CaEwald6DsGeomIN4cupo12OrthoLatticeEELi0ELi64EEEviPKfPK6float4PKN13CaPieceTraitsIT_E6SourceENSC_5SplitEPKjPNSD_5ForceEbi'
BASE='_ZZ'+SYMBOL[2:]+'E'
DYN='_ZN18ca_piece_352_force5s_dynE'
NAMES=['fast_commits','general_batch_commits','fast_raw_geometry','general_raw_geometry',
       'fast_geometry_owned','general_geometry_owned','fast_retained','general_retained',
       'fast_zero_class','general_zero_class','fast_lj_class','general_lj_class',
       'fast_nonempty_records','general_nonempty_records','fast_distance_passes','general_distance_passes',
       'fast_fallbacks','entry_ctas','general_ctas']

def once(text,old,new):
    if text.count(old)!=1:raise ValueError('PTX anchor mismatch: '+old[:100])
    return text.replace(old,new,1)

def add_global(index,value):
    return f'cvt.u64.u32 %fp_u64, {value};\natom.global.add.u64 %fp_ignored, [fastpo_counts+{index*8}], %fp_u64;\n'

def thread0(code):
    # A predicated guard avoids warp-wide synchronization inside divergent code.
    done='FP_DONE_'+hashlib.sha256(code.encode()).hexdigest()[:12]
    return '{\n.reg .pred pskip;\n.reg .u32 tid;\nmov.u32 tid,%tid.x;\nsetp.ne.u32 pskip,tid,0;\n@pskip bra '+done+';\n'+code+done+':\n}\n'

def commit(code,fast):
    reserve='%r238' if fast else '%r6272';zero='%r760' if fast else '%r547';lj='%r763' if fast else '%r550'
    offset=0 if fast else 1
    body=add_global(offset,1)
    for raw,index in [('raw',2),('owned',4)]:
        body+=f'ld.shared.u32 %fp_value,[fastpo_{raw}_{offset}];\n'+add_global(index+offset,'%fp_value')
    for source,index in [(reserve,6),(zero,8),(lj,10)]:
        body+=f'and.b32 %fp_value,{source},262143;\n'+add_global(index+offset,'%fp_value')
    body+=f'shr.u32 %fp_value,{reserve},18;\n'+add_global(12+offset,'%fp_value')
    if fast:body+='mov.u32 %fp_value,1;\nst.shared.u32 [fastpo_fast_committed],%fp_value;\n'
    return code+thread0(body)

def generate(entry,instrument=True):
    if hashlib.sha256(entry.encode()).hexdigest()!=SOURCE_SHA:raise ValueError('Unexpected PTX identity')
    prefix=f'.version 9.4\n.target sm_90\n.address_size 64\n.extern .shared .align 16 .b8 {DYN}[];\n.visible .global .align 8 .u64 fastpo_counts[32];\n'
    if not instrument:return prefix+entry,{'instrumented':False,'counter_names':NAMES}
    declarations='''.reg .u32 %fp_value,%fp_work,%fp_tmp,%fp_tid;
.reg .u64 %fp_u64,%fp_ignored;
.shared .align 4 .u32 fastpo_raw_0,fastpo_raw_1,fastpo_owned_0,fastpo_owned_1,fastpo_pass_0,fastpo_pass_1,fastpo_fast_committed;
'''
    entry=once(entry,'.reg .b64 %rd<159>;','.reg .b64 %rd<159>;\n'+declarations)
    # Initialize before any original control flow. All CTA threads participate.
    init='mov.u32 %fp_tid,%tid.x;\n'+thread0('mov.u32 %fp_value,0;\n'+''.join(f'st.shared.u32 [{n}],%fp_value;\n' for n in ['fastpo_raw_0','fastpo_raw_1','fastpo_owned_0','fastpo_owned_1','fastpo_pass_0','fastpo_pass_1','fastpo_fast_committed'])+add_global(17,1))+'bar.sync 0;\n'
    first='ld.param.s8 %rs11,'
    entry=once(entry,first,init+first)
    # Match the22 raw geometric mask constructions and their final range-mask AND.
    regex=re.compile(r'prmt\.b32\s+(%r\d+),[^;]+;\s*not\.b32\s+(%r\d+),\s*\1;\s*selp\.b32\s+(%r\d+),\s*\2,\s*0,\s*(%p\d+);')
    matches=list(regex.finditer(entry))
    if len(matches)!=22:raise ValueError('Expected two groups of11 masks')
    edits=[]
    for number,m in enumerate(matches):
        off=0 if number<11 else 1;mask=m[3]
        limit=matches[number+1].start() if number+1<len(matches) else entry.index('$L__BB75_288:',m.end()) if '$L__BB75_288:' in entry[m.end():] else len(entry)
        tail=entry[m.end():limit]
        ands=list(re.finditer(r'and\.b32\s+'+re.escape(mask)+r',\s*(%r\d+),\s*'+re.escape(mask)+r';',tail))
        if len(ands)!=2:raise ValueError(('Expected type/range ANDs',number,len(ands)))
        edits.append((m.end(),f'\nmov.u32 %fp_work,{mask};\npopc.b32 %fp_tmp,%fp_work;\natom.shared.add.u32 %fp_value,[fastpo_raw_{off}],%fp_tmp;\n'))
        last=ands[-1];edits.append((m.end()+last.end(),f'\nand.b32 %fp_work,{last[1]},%fp_work;\n'))
        pop=re.search(r'popc\.b32\s+(%r\d+),\s*'+re.escape(mask)+r';',tail)
        if not pop:raise ValueError('Missing final mask popcount')
        edits.append((m.end()+pop.end(),f'\npopc.b32 %fp_tmp,%fp_work;\natom.shared.add.u32 %fp_value,[fastpo_owned_{off}],%fp_tmp;\n'))
    for at,new in sorted(edits,reverse=True):entry=entry[:at]+new+entry[at:]
    # General counters reset with the real batch reserve reset, before its barrier.
    anchor=f'st.shared.u32 [{BASE}12s_lj_reserve], %r3944;'
    reset='\n'+''.join(f'st.shared.u32 [fastpo_{kind}_1],%r3944;\n' for kind in ['raw','owned','pass'])
    entry=once(entry,anchor,anchor+reset)
    fast_end='shr.u32 %r764, %r763, 18;';entry=once(entry,fast_end,commit(fast_end,True))
    gen_end='shr.u32 %r551, %r550, 18;';entry=once(entry,gen_end,commit(gen_end,False))
    entry=once(entry,'$L__BB75_158:\nbar.sync 0;','$L__BB75_158:\nbar.sync 0;\n'+thread0(add_global(16,1)))
    entry=once(entry,'$L__BB75_159:','$L__BB75_159:\n'+thread0(add_global(18,1)))
    # Actual evaluated pairs passing the original strict distance test.
    predicates=re.findall(r'setp\.geu\.ftz\.f32\s+(%p\d+),\s*%f\d+,\s*%f3;',entry)
    expected=['%p980','%p845','%p759','%p762','%p767','%p799','%p894','%p897','%p902','%p934']
    if predicates!=expected:raise ValueError(('Cutoff sites changed',predicates))
    for predicate in predicates:
        off=0 if predicate in ['%p980','%p894','%p897','%p902','%p934'] else 1
        pattern=re.compile(r'(setp\.geu\.ftz\.f32\s+'+re.escape(predicate)+r',\s*%f\d+,\s*%f3;)')
        entry,n=pattern.subn(lambda m:m[1]+f'\n@!{predicate} atom.shared.add.u32 %fp_tmp,[fastpo_pass_{off}],1;\n',entry)
        if n!=1:raise ValueError('Cutoff predicate mismatch')
    # General passes collected after actual force workers finish, before next reset.
    collect=thread0('ld.shared.u32 %fp_value,[fastpo_pass_1];\n'+add_global(15,'%fp_value'))
    entry=once(entry,'$L__BB75_404:\nbar.sync 0;','$L__BB75_404:\nbar.sync 0;\n'+collect)
    collect=thread0('ld.shared.u32 %fp_value,[fastpo_fast_committed];\n{ .reg .pred p; setp.eq.u32 p,%fp_value,0; @p bra SKIP;\nld.shared.u32 %fp_value,[fastpo_pass_0];\n'+add_global(14,'%fp_value')+'SKIP: }\n')
    entry=once(entry,'$L__BB75_520:\nbar.sync 0;','$L__BB75_520:\nbar.sync 0;\n'+collect)
    return prefix+entry,{'instrumented':True,'counter_names':NAMES,'raw_masks':22,'cutoff_sites':10,'source_sha256':SOURCE_SHA}

def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--plain',action='store_true');a=p.parse_args()
    text,meta=generate(Path(a.input).read_text(),not a.plain);Path(a.output).write_text(text)
    meta['output_sha256']=hashlib.sha256(text.encode()).hexdigest();Path(a.output+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta))

if __name__=='__main__':main()
