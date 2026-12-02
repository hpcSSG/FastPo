"""Auditable kernel-name classification. Unknown/shared kernels remain 'other'."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import sqlite3

RULES=[
    ('barostat',r'centroids_|cuda_copy_snapshot|cuda_apply_delta|scaleCoordinates|restoreCoordinates|scalePositions'),
    ('bonded',r'grouped_bonded|computeBonded|computeBonds|computeAngles|computeTorsions'),
    ('integrator',r'Langevin|langevin|settle|shake|ccma|constrain|comSubtract|comPartialMomentum|integrate|generateRandomNumbers|calcCenterOfMassMomentum|removeCenterOfMassMomentum'),
    ('nonbonded',r'ca_piece_|cuda_exclusion_|cuda_matrix_|kspace|cupo::compact|cuda_compact_|cuda_build_influence|cuda_unsort_force|pme|fft|nonbonded|findInteracting|sortShortList|computeInteractions|computeExceptions|gridSpreadCharge|gridInterpolateForce|gridEvaluateEnergy|reciprocalConvolution|findBlocksWithInteractions|findBlockBounds|sortBuckets|sortBoxData|computeRange|assignElementsToBuckets|computeBucketPositions|copyDataToBuckets|computeSortKeys|findAtomGridIndex'),
]

def category(name):
    for label,pattern in RULES:
        if re.search(pattern,name,re.IGNORECASE):return label
    return 'other'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite')
    p.add_argument('--steps',type=int,required=True,help='Measured steps * repeats in captured window')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    c=sqlite3.connect(args.sqlite)
    q='''select s.value,sum(k.end-k.start),count(*) from CUPTI_ACTIVITY_KIND_KERNEL k
         join StringIds s on s.id=k.demangledName group by s.value order by 2 desc'''
    totals=collections.defaultdict(int)
    rows=[]
    for name,ns,count in c.execute(q):
        label=category(name)
        rows.append(dict(category=label,kernel=name,total_ns=ns,launches=count,ms_per_step=ns/1e6/args.steps))
        totals[label]+=ns
    prefix=Path(args.output)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    with open(str(prefix)+'-kernels.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    output=dict(semantics='Sum of GPU kernel durations, not synchronized wall time; repeated forces stay in their force category; other includes shared/unmapped kernels',
                steps=args.steps,rules=RULES,operator_ms_per_step={k:v/1e6/args.steps for k,v in totals.items()})
    Path(str(prefix)+'-operators.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
