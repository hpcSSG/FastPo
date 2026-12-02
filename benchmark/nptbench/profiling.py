"""Separate Nsight capture and trace classification for successful scales."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .runtime import BENCHMARK_ROOT
from .process import experiment_fingerprint, worker_arguments, run_with_timeout
from .validation import can_reuse

def profile_case(args,scenario,backend,cells):
    prefix=Path(args.output)/'profiles'/f'{scenario}-{backend}-{cells}'
    prefix.parent.mkdir(parents=True,exist_ok=True)
    expected=dict(scenario=scenario,backend=backend,cells=cells,
        input_sha256=hashlib.sha256((Path(args.data)/scenario/'input.pdb.gz').read_bytes()).hexdigest(),
        provenance_sha256=hashlib.sha256((Path(args.data)/scenario/'provenance.json').read_bytes()).hexdigest(),
        steps=args.steps,warmup=args.warmup,repeats=args.repeats,experiment_fingerprint=experiment_fingerprint(args))
    output=Path(str(prefix)+'-operators.json')
    if args.resume and output.exists() and can_reuse(json.loads(output.read_text()),expected):return
    cmd=[sys.executable,str(BENCHMARK_ROOT/'profile_case.py'),
         '--output',str(prefix)]+worker_arguments(args,scenario,backend,cells,'npt',expected['experiment_fingerprint'])
    try:
        with open(str(prefix)+'.log','w') as stream:
            run_with_timeout(cmd,timeout=args.timeout,stdout=stream,stderr=subprocess.STDOUT)
        subprocess.run([sys.executable,str(BENCHMARK_ROOT/'trace_summary.py'),
            str(prefix)+'.sqlite','--steps',str(args.steps*args.repeats),'--output',str(prefix)],check=True)
        record=json.loads(output.read_text())
        record.update(expected,status='ok')
        output.write_text(json.dumps(record,indent=2))
    except (subprocess.SubprocessError,OSError) as e:
        Path(str(prefix)+'-error.json').write_text(json.dumps({'status':'profile_error','error':str(e)}))
