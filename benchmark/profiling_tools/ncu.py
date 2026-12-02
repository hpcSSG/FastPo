"""Read both wide raw and vertical Nsight Compute CSV exports."""
import csv
import io
import math
from pathlib import Path


def number(value):
    try:
        result=float(value.replace(',',''))
        return result if math.isfinite(result) else None
    except (ValueError,AttributeError):return None


def read_ncu_csv(path):
    lines=Path(path).read_text(encoding='utf-8-sig').splitlines()
    start=next((i for i,line in enumerate(lines) if line.startswith('"ID",') or line.startswith('ID,')),None)
    if start is None:raise ValueError('No NCU CSV header: '+str(path))
    reader=csv.DictReader(io.StringIO('\n'.join(lines[start:])))
    launches={};units={}
    vertical='Metric Name' in reader.fieldnames
    metadata={'ID','Process ID','Process Name','Host Name','Kernel Name','Context','Stream',
              'Block Size','Grid Size','Device','CC'}
    for row in reader:
        if not row.get('ID','').isdigit():
            if not vertical:units={k:v for k,v in row.items() if k not in metadata}
            continue
        key=row['ID']
        launch=launches.setdefault(key,dict(id=int(key),kernel=row['Kernel Name'],
            grid=row.get('Grid Size',''),block=row.get('Block Size',''),metrics={},units={}))
        if vertical:
            launch['metrics'][row['Metric Name']]=number(row['Metric Value'])
            launch['units'][row['Metric Name']]=row['Metric Unit']
        else:
            launch['metrics'].update({k:number(v) for k,v in row.items() if k not in metadata})
            launch['units'].update(units)
    if not launches:raise ValueError('NCU collected no launches: '+str(path))
    return list(launches.values())


METRICS={
    'duration_ns':'gpu__time_duration.sum',
    'sm_util_percent':'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'memory_util_percent':'gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',
    'dram_util_percent':'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
    'l1tex_util_percent':'l1tex__throughput.avg.pct_of_peak_sustained_elapsed',
    'l2_util_percent':'lts__throughput.avg.pct_of_peak_sustained_elapsed',
    'achieved_occupancy_percent':'sm__warps_active.avg.pct_of_peak_sustained_active',
    'registers_per_thread':'launch__registers_per_thread',
    'static_shared_bytes':'launch__shared_mem_per_block_static',
    'dynamic_shared_bytes':'launch__shared_mem_per_block_dynamic',
    'allocated_shared_bytes':'launch__shared_mem_per_block_allocated',
    'register_block_limit':'launch__occupancy_limit_registers',
    'shared_block_limit':'launch__occupancy_limit_shared_mem',
    'waves_per_sm':'launch__waves_per_multiprocessor',
}


def compact_launches(path):
    """Compact base-unit raw-metric exports; reject ambiguous auto-scaled data."""
    rows=read_ncu_csv(path)
    base_bytes={'byte','B','byte/block','B/block'}
    units={'duration_ns':{'ns','nsecond'},'static_shared_bytes':base_bytes,
           'dynamic_shared_bytes':base_bytes,'allocated_shared_bytes':base_bytes}
    for row in rows:
        for name,expected in units.items():
            metric=METRICS[name]
            if row['metrics'].get(metric) is not None and row['units'].get(metric) not in expected:
                raise ValueError('Export NCU CSV using --print-units base before compacting '+metric)
    return [dict(id=row['id'],kernel=row['kernel'],grid=row['grid'],block=row['block'],
                 **{name:row['metrics'].get(metric) for name,metric in METRICS.items()}) for row in rows]
