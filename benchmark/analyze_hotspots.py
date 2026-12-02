"""Aggregate cuPotential nonbonded kernels and calls from validated captures."""
import argparse
from profiling_tools.hotspots import write_reports

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directories',nargs='+')
    p.add_argument('--output',default='hotspot-results')
    args=p.parse_args()
    records=write_reports(args.directories,args.output)
    for record in records:
        print(record['scenario'],record['atoms'],[(x['group'],round(x['nonbonded_percent'],2)) for x in record['groups']])
