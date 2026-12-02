"""Correctness-only GPU checks; timing is intentionally disabled."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--plugin',required=True);p.add_argument('--driver',required=True);p.add_argument('--gpu',default='3')
    p.add_argument('--python',default=sys.executable);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for cells in (45,90):
        for name,settings,plugin in [('wheel',{},None),('default',{},a.plugin),
            ('best',{'BLOCK_SIZE':'512','CACHE_CONFIG':'l1'},a.plugin),
            ('aggregate',{'BLOCK_SIZE':'512','CACHE_CONFIG':'l1','ACCUMULATE_TARGET':'1'},a.plugin)]:
            env={k:v for k,v in os.environ.items() if not k.startswith('FASTPO_') and k!='OPENMM_PLUGIN_DIR'}
            env.update(CUDA_VISIBLE_DEVICES=a.gpu,LD_PRELOAD=a.driver)
            env.update({'FASTPO_FORCE_'+k:v for k,v in settings.items()})
            if plugin:env['OPENMM_PLUGIN_DIR']=str(Path(plugin).parent)
            target=out/f'{name}-{cells}'
            command=[a.python,'-m','openmm_optimization.case',str(Path(a.data_root)/f'dhfr-{cells}.bin'),
                     '--output',str(target)+'.json','--validation-only','--warmup','1']
            if plugin:command+=['--expected-plugin',plugin]
            if name=='wheel':command+=['--emit-rebuild-reference']
            else:command+=['--rebuild-reference',str(out/f'wheel-{cells}.json')]
            with target.with_suffix('.log').open('w') as log:subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('VALIDATED',name,cells,flush=True)


if __name__=='__main__':main()
