import copy
import unittest
from screening.summary import NAMES,validate_run

class ScreeningSummaryTest(unittest.TestCase):
    def fixture(self):
        rows=[]
        for name in NAMES:
            coarse='prescreen-only' in name
            rows.append({'name':name,'output_contract':'conservative-prescreen-mask' if coarse else 'exact-cutoff-mask',
                         'accepted_pairs':12 if coarse else 10,'false_negative_words':0,'mismatch_words':2 if coarse else 0,'samples_ms':[1.,2.]})
        return {'records':rows,'binary_sha256':'code','gpu_identity':'gpu','calls':2,'warmup':1}

    def test_same_contract_passes_and_wrong_build_or_nan_fails(self):
        d=self.fixture();policy={k:v for k,v in d.items() if k!='records'};validate_run(d,policy)
        for kind in ['build','nan','missing']:
            bad=copy.deepcopy(d)
            if kind=='build':bad['binary_sha256']='other'
            elif kind=='nan':bad['records'][0]['samples_ms'][0]=float('nan')
            else:bad['records'].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):validate_run(bad,policy)

    def test_prescreen_cannot_be_ranked_as_exact_or_drop_valid_pairs(self):
        d=self.fixture();policy={k:v for k,v in d.items() if k!='records'}
        for key,value in [('output_contract','exact-cutoff-mask'),('false_negative_words',1),('accepted_pairs',9)]:
            bad=copy.deepcopy(d);bad['records'][5][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_run(bad,policy)

if __name__=='__main__':unittest.main()
