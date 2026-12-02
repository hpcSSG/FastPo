"""Balanced periodic-cell scale selection."""
import math

def admissible_cells(limit):
    # Avoid long, thin PME boxes when refining a boundary at prime cell counts.
    values=set()
    for a in range(1,int(limit**(1/3))+2):
        for b in range(a,2*a+1):
            for c in range(b,2*a+1):
                n=a*b*c
                if n<=limit:
                    values.add(n)
    return sorted(values)

def shape_for_cells(n):
    if n < 1:
        raise ValueError('cells must be positive')
    shapes = [(a,b,n//(a*b)) for a in range(1,math.isqrt(n)+1)
              if n%a == 0 for b in range(a,math.isqrt(n//a)+1)
              if (n//a)%b == 0 and n//(a*b) >= b]
    return min(shapes, key=lambda s: (s[2]/s[0],s[2]-s[0]))

def next_probe(low, high):
    if high is None:
        return max(1,low*2)
    return (low+high)//2 if high-low > 1 else None
