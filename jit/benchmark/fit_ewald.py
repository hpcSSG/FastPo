"""Regenerate the rational Ewald correction coefficients offline with SciPy."""
import numpy as np
from scipy.special import hyp1f1


def fit():
    # Chebyshev nodes avoid endpoint cancellation. The hypergeometric form
    # is finite at zero, unlike a direct evaluation of (1-S(u))/u**1.5.
    t=np.cos(np.pi*(np.arange(256)+.5)/256)
    f=4/(3*np.sqrt(np.pi))*hyp1f1(1.5,2.5,-3.5*(t+1))
    a=np.polynomial.polynomial.polyvander(t,4)
    b=np.polynomial.polynomial.polyvander(t,5)[:,1:]
    w=np.ones_like(t)
    for _ in range(4):
        system=np.column_stack([a,-f[:,None]*b])*w[:,None]
        coefficients=np.linalg.lstsq(system,f*w,rcond=None)[0]
        w=1/(1+b@coefficients[5:])
    var=np.polynomial.Polynomial([-1,1/3.5])
    return tuple(np.polynomial.Polynomial(c)(var).coef.tolist()
                 for c in (coefficients[:5],np.r_[1.,coefficients[5:]]))


if __name__=="__main__":
    for terms in fit():
        print(terms)
