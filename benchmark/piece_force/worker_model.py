"""CPU oracle for count-controlled native compressed-mask consumption."""


def worker_intervals(total):
    if not 0<=total<262144: raise ValueError('Native packed pair total out of range')
    return [(total*t//512,total*(t+1)//512) for t in range(512)]


def reserve_warps(requests,capacity):
    if not 0<capacity<=2048: raise ValueError('Record capacity out of native queue range')
    total_pairs=total_records=zero_records=lj_records=0
    for zp,zr,lp,lr in requests:
        if not (0<=zr<=zp<=32*zr and 0<=lr<=lp<=32*lr): raise ValueError('Invalid nonempty records')
        total_pairs+=zp+lp;total_records+=zr+lr
        if total_pairs>=262144 or total_records>=16384: raise ValueError('Packed counter overflow')
        if total_records<=capacity:
            zero_records+=zr;lj_records+=lr
    return dict(full_pairs=total_pairs,full_records=total_records,
                accepted_zero_records=zero_records,accepted_lj_records=lj_records,
                overflow=total_records>capacity)


def stream_interval(records,begin,end,unroll=2):
    if unroll not in (1,2): raise ValueError('Unsupported unroll')
    total=0
    for prefix,mask in records:
        if prefix!=total or not 0<mask<=0xffffffff: raise ValueError('Invalid prefix/mask stream')
        total+=bin(mask).count('1')
    if not 0<=begin<=end<=total: raise ValueError('Invalid worker interval')
    if begin==end: return []
    index=max(i for i,(prefix,_) in enumerate(records) if prefix<=begin)
    mask=records[index][1]
    for _ in range(begin-records[index][0]): mask &= mask-1
    output=[]
    def consume():
        nonlocal mask,index
        if not mask:
            index+=1;mask=records[index][1]
        bit=(mask&-mask).bit_length()-1
        output.append((index,bit));mask &= mask-1
    count=end-begin
    if unroll==2:
        for _ in range(count//2): consume();consume()
        if count&1: consume()
    else:
        for _ in range(count): consume()
    return output
