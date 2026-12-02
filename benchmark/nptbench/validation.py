"""Numerical plausibility, failure classification and cache eligibility."""
import math

def classify_failure(message, returncode=1):
    if any(term in message for term in ('VALIDATION_FAILURE','Nonfinite potential energy','Particle coordinate is NaN')):
        return 'numerical_error'
    if returncode in (-11,-6):return 'backend_crash'
    if returncode == -9:
        return 'killed'
    terms = ('cuda_error_out_of_memory','cudaerrormemoryallocation',
             'cuda error: out of memory','cuda error (2)', 'cuda out of memory')
    return 'gpu_oom' if any(x in message.lower() for x in terms) else 'error'

def validate_periodic_energy(energy,cells,reference,tolerance):
    expected=reference*cells
    relative=abs(energy-expected)/max(abs(expected),1.0)
    if not math.isfinite(energy) or not math.isfinite(expected) or relative>tolerance:
        raise RuntimeError(f'VALIDATION_FAILURE: periodic replicated energy {energy}; '
                           f'expected approximately {expected}; relative deviation {relative}; tolerance {tolerance}')
    return relative

def can_reuse(record,expected):
    return record.get('status')=='ok' and all(record.get(k)==v for k,v in expected.items())
