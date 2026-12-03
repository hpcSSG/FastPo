import random
import unittest
from hmma_trace.model import source_word,raw_score_location,logical_pair,pack_signs,encode_record,decode_record

class HmmaDataflowTest(unittest.TestCase):
    def test_source_swizzle_is_bijective_and_inverts_mma_loads(self):
        self.assertEqual(sorted(source_word(i,z) for i in range(352) for z in [False,True]),list(range(704)))
        for j in range(8):
            for c in range(8):
                source=logical_pair(j,0,c)[1]
                self.assertEqual(source_word(source),8*(c&3)+7-j)

    def test_all_1024_single_candidate_mask_locations(self):
        for lane in range(32):
            for bit in range(32):
                j,r,c=raw_score_location(lane,bit)
                self.assertEqual(logical_pair(j,r,c),(lane,bit))
                signs=[[[1]*8 for _ in range(16)] for _ in range(8)];signs[j][r][c]=0
                expected=[0]*32;expected[lane]=1<<bit
                self.assertEqual(pack_signs(signs),expected)

    def test_candidate_record_fields_and_integer_score_identity(self):
        rng=random.Random(22)
        for _ in range(1000):
            values=(rng.randrange(1024),rng.randrange(11),rng.randrange(22529),rng.getrandbits(32))
            self.assertEqual(decode_record(encode_record(*values)),values)
            a=[rng.randrange(-2048,2048) for _ in range(3)];b=[rng.randrange(-2048,2048) for _ in range(3)];k=rng.randrange(4000001)
            st=sum(x*x for x in a);ss=sum(x*x for x in b);dot=sum(x*y for x,y in zip(a,b));d2=sum((x-y)**2 for x,y in zip(a,b))
            self.assertEqual(2*(dot-((ss-k)//2)-(st//2)-1),k-d2+(ss-k)%2+st%2-2)

if __name__=='__main__':unittest.main()
