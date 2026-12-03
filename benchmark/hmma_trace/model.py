"""Original executable models of the recovered mapping, not vendor code."""
def source_word(index,zw=False):
    return 64*(index//32)+(index&16)+8*(index&1)+((index>>1)&7)+(32 if zw else 0)

def raw_score_location(lane,bit):
    j=7-((bit&15)//2)
    row=lane&15
    col=4*(lane//16)+2*(bit//16)+(bit&1)
    return j,row,col

def logical_pair(j,row,col):
    return row+16*(col//4),16*((col&3)//2)+2*(7-j)+(col&1)

def pack_signs(signs):
    packed=[]
    for lane in range(32):
        g,t=lane//4,lane&3;lo=hi=0
        for j in range(8):
            lo=(lo<<1)|signs[j][g][2*t+1];lo=(lo<<1)|signs[j][g][2*t]
            hi=(hi<<1)|signs[j][g+8][2*t+1];hi=(hi<<1)|signs[j][g+8][2*t]
        packed.append(lo|(hi<<16))
    out=[]
    for lane in range(32):
        source=4*(lane&7)+2*(lane//16);a,b=packed[source:source+2]
        joined=((a>>16)|(b&0xffff0000)) if lane&8 else ((a&0xffff)|(b<<16))
        out.append((~joined)&0xffffffff)
    return out

def encode_record(source,chunk,prefix,mask):
    if not (0<=source<1024 and 0<=chunk<16 and 0<=prefix<262144 and 0<=mask<=0xffffffff):raise ValueError('field overflow')
    return ((prefix<<14)|(chunk<<10)|source,mask)

def decode_record(record):
    header,mask=record
    return header&1023,(header>>10)&15,header>>14,mask
