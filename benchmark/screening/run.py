"""Run only screening kernels, with fixed input/build and GPU owner checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from openmm_optimization.reservation import Reservation
from openmm_optimization.sweep import ensure_idle

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',required=True);p.add_argument('--data-root',required=True)
    p.add_argument('--output',required=True);p.add_argument('--driver',required=True);p.add_argument('--gpu',default='2')
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--warmup',type=int,default=30);p.add_argument('--calls',type=int,default=100)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    identity=subprocess.check_output(['nvidia-smi','--id='+a.gpu,'--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
    policy={'gpu_identity':identity,'binary_sha256':sha(a.binary),'calls':a.calls,'warmup':a.warmup,'repeats':a.repeats,
            'timing':'CUDA event kernel duration; excludes input allocation/upload, host validation/download, no force evaluation',
            'resource_check':'No external compute process observed before/after each run; not guaranteed isolation; clocks unlocked',
            'source_sha256':{n:sha(Path(__file__).parent/n) for n in ['screen.cu','tensor.cuh','prepare.py','run.py']}}
    (out/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    with Reservation(a.gpu,a.driver):
        for scale in [45,90]:
            fixture=Path(a.data_root)/f'dhfr-{scale}-screen.bin';meta=json.loads(fixture.with_suffix('.bin.json').read_text())
            if sha(fixture)!=meta['output_sha256']:raise ValueError('Changed fixture')
            for repeat in range(a.repeats):
                target=out/f'dhfr-{scale}-r{repeat}.json';marker=target.with_suffix('.complete');marker.unlink(missing_ok=True)
                if sha(a.binary)!=policy['binary_sha256']:raise ValueError('Binary changed during campaign')
                ensure_idle(a.gpu,(os.getpid(),))
                env={k:v for k,v in os.environ.items() if k!='LD_PRELOAD'};env['CUDA_VISIBLE_DEVICES']=a.gpu
                with target.with_suffix('.log').open('w') as log:
                    result=subprocess.run([a.binary,str(fixture),str(target),str(a.warmup),str(a.calls)],env=env,stdout=log,stderr=subprocess.STDOUT)
                ensure_idle(a.gpu,(os.getpid(),));result.check_returncode()
                if sha(a.binary)!=policy['binary_sha256']:raise ValueError('Binary changed during run')
                data=json.loads(target.read_text())
                if data['atoms']!=meta['atoms'] or data['masks']!=meta['total_masks'] or data['calls']!=a.calls:raise ValueError('Wrong output contract')
                for row in data['records']:
                    if row['false_negative_words'] or (row['output_contract']=='exact-cutoff-mask' and row['mismatch_words']):raise ValueError('Screen mismatch')
                data.update(fixture_sha256=meta['output_sha256'],original_fixture_sha256=meta['input_sha256'],gpu_identity=identity,
                            binary_sha256=policy['binary_sha256'],fixture_metadata=meta)
                target.write_text(json.dumps(data,indent=2)+'\n');marker.write_text('GPU owner checks passed before/after; full mask comparison passed\n')
                print('COMPLETED',target.name,flush=True)

if __name__=='__main__':main()
