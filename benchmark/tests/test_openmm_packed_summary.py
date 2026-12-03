import copy
import unittest
from openmm_hmma.packed_summary import audit_profiles


class PackedSummary(unittest.TestCase):
    def records(self):
        return [dict(mode=m,scale=45,repeat=r,calls=2,fixture_sha256='fixture',plugin_sha256='plugin',
                     gpu_identity='sameGPU',boundary_resource_checks=True,resource_policy='No external compute process observed',
                     trace=dict(calls=2,samples_ms=[v,v],median_ms=v))
                for r in range(2) for m,v in [('off',2.),('compact',3.)]]

    def test_matched_summary(self):
        result=audit_profiles(self.records(),['off','compact'],2,2)
        self.assertEqual(result['45']['compact']['median_ms'],3.)
        self.assertEqual(result['45']['compact']['relative_to_off'],1.5)

    def test_reject_missing_or_duplicate_round(self):
        rows=self.records()
        for broken in (rows[:-1],rows+[copy.deepcopy(rows[-1])]):
            with self.assertRaises(ValueError): audit_profiles(broken,['off','compact'],2,2)

    def test_reject_unmatched_or_invalid_evidence(self):
        for key,value in [('plugin_sha256','other'),('gpu_identity','other'),('fixture_sha256','other'),('boundary_resource_checks',False),('settings',{'FASTPO_FORCE_CACHE_CONFIG':'shared'})]:
            rows=self.records();rows[-1][key]=value
            with self.assertRaises(ValueError): audit_profiles(rows,['off','compact'],2,2)
        rows=self.records();rows[-1]['trace']['samples_ms'][0]=float('nan')
        with self.assertRaises(ValueError): audit_profiles(rows,['off','compact'],2,2)
