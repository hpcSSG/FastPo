"""Query actual driver-JIT resources without running or timing the kernel."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
from cupo_counts.instrument import SYMBOL


def main():
    p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--driver',required=True)
    p.add_argument('--output',required=True);p.add_argument('--gpu',default='4');a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    driver=C.CDLL(a.driver);pointer=C.c_void_p;integer=C.c_int
    def call(name,args,types):
        fn=getattr(driver,name);fn.argtypes=types;fn.restype=integer
        status=fn(*args)
        if status: raise RuntimeError(name+' returned '+str(status))
    call('cuInit',[0],[C.c_uint])
    device=integer();call('cuDeviceGet',[C.byref(device),0],[C.POINTER(integer),integer])
    context=pointer();call('cuCtxCreate_v2',[C.byref(context),0,device],[C.POINTER(pointer),C.c_uint,integer])
    records=[]
    try:
        metadata=json.loads((Path(a.build)/'build.json').read_text())
        for variant in metadata['variants']:
            text=Path(variant['ptx']).read_bytes();buffer=C.create_string_buffer(text)
            module=pointer();function=pointer()
            call('cuModuleLoadDataEx',[C.byref(module),C.cast(buffer,pointer),0,None,None],
                 [C.POINTER(pointer),pointer,C.c_uint,pointer,pointer])
            try:
                call('cuModuleGetFunction',[C.byref(function),module,SYMBOL.encode()],
                     [C.POINTER(pointer),pointer,C.c_char_p])
                values={}
                for name,attribute in [('registers',4),('static_shared_bytes',1),('local_bytes_per_thread',3),('maximum_threads',0)]:
                    result=integer()
                    call('cuFuncGetAttribute',[C.byref(result),attribute,function],[C.POINTER(integer),integer,pointer])
                    values[name]=result.value
                blocks=integer()
                call('cuOccupancyMaxActiveBlocksPerMultiprocessor',[C.byref(blocks),function,512,48640],
                     [C.POINTER(integer),pointer,integer,C.c_size_t])
                records.append(dict(variant=variant['variant'],ptx_sha256=hashlib.sha256(text).hexdigest(),
                                    resident_ctas_per_sm=blocks.value,**values))
            finally: call('cuModuleUnload',[module],[pointer])
    finally: call('cuCtxDestroy_v2',[context],[pointer])
    result=dict(diagnostic_only=True,gpu_identity=subprocess.check_output(['nvidia-smi','--id='+a.gpu,
                '--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip(),records=records)
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__': main()
