"""Hold an idle CUDA context across sequential tests; never launches a kernel.

This does not set exclusive mode or stop other jobs. It advertises test ownership
to cooperative schedulers and is excluded from external-process checks.
"""
import ctypes as C
import os
import time
from .sweep import ensure_idle


class Reservation:
    def __init__(self,gpu,driver,timeout=900):
        self.context=C.c_void_p();self.pointer=C.c_uint64()
        deadline=time.monotonic()+timeout
        while True:
            try:ensure_idle(gpu);break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                print('WAITING for idle GPU '+gpu,flush=True);time.sleep(5)
        os.environ['CUDA_VISIBLE_DEVICES']=gpu
        self.driver=C.CDLL(driver)
        for name,args in {'cuInit':[C.c_uint],'cuDeviceGet':[C.POINTER(C.c_int),C.c_int],
                          'cuCtxCreate_v2':[C.POINTER(C.c_void_p),C.c_uint,C.c_int],
                          'cuMemAlloc_v2':[C.POINTER(C.c_uint64),C.c_size_t],
                          'cuMemFree_v2':[C.c_uint64],'cuCtxDestroy_v2':[C.c_void_p]}.items():
            fn=getattr(self.driver,name);fn.argtypes=args;fn.restype=C.c_int
        try:
            self.call('cuInit',0);device=C.c_int();self.call('cuDeviceGet',C.byref(device),0)
            self.call('cuCtxCreate_v2',C.byref(self.context),0,device)
            self.call('cuMemAlloc_v2',C.byref(self.pointer),1<<20)
            ensure_idle(gpu,(os.getpid(),))
        except BaseException:self.close();raise
        print('RESERVED GPU '+gpu+' with idle owner context PID '+str(os.getpid()),flush=True)

    def call(self,name,*args):
        status=getattr(self.driver,name)(*args)
        if status:raise RuntimeError(f'{name} failed with CUDA error {status}')

    def close(self):
        if self.pointer.value:self.driver.cuMemFree_v2(self.pointer);self.pointer=C.c_uint64()
        if self.context.value:self.driver.cuCtxDestroy_v2(self.context);self.context=C.c_void_p()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
