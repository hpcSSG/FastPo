"""Homogeneous rigid-water groups, in O,H,H[,M] order. Units: nm, e, kJ/mol."""
from dataclasses import dataclass
import math
import numpy as np

K = 138.93545764498
C6, C12 = .0035590260803366387, 3.5896738234890435e-6
# O-H and H-H lengths, charges, O sigma and epsilon.
MODELS = {
    "TIP3P": (.09572, .15139006545, (-.834, .417, .417), .3150752406575124, .635968),
    "SPC/E": (.1, .1632993161855452, (-.8476, .4238, .4238), .316557, .650194),
    "TIP4P/Ice": (.09572, .15139006545, (0., .5897, .5897, -1.1794),
                  (C12/C6)**(1/6), C6*C6/(4*C12))
}


@dataclass(frozen=True)
class Water:
    name: str
    charges: tuple
    sigma: float
    epsilon: float
    cutoff: float
    alpha: float  # zero denotes the fixed Ice Prolate split

    def __post_init__(self):
        oh, hh, q, sig, eps = MODELS[self.name]
        if not (len(q) == len(self.charges) and np.allclose(q, self.charges, atol=1e-7, rtol=0)
                and math.isclose(sig, self.sigma, rel_tol=2e-4)
                and math.isclose(eps, self.epsilon, rel_tol=2e-4)):
            raise ValueError("unsupported force field")
        if not (0 < self.cutoff < math.inf and 0 <= self.alpha < math.inf):
            raise ValueError("invalid split")
        if self.alpha == 0 and (self.name != "TIP4P/Ice" or self.cutoff != 1.2):
            raise ValueError("Prolate only supports the 1.2 nm Ice split")

    @property
    def sites(self):
        return len(self.charges)

    @classmethod
    def preset(cls, name):
        _, _, q, sig, eps = MODELS[name]
        if name == "TIP4P/Ice":
            return cls(name, q, sig, eps, 1.2, 0.)
        return cls(name, q, sig, eps, .9, math.sqrt(-math.log(.001))/.9)


def identify(parameters, distances, exclusions, cutoff, alpha):
    """Recognize a template from actual site (q,sigma,epsilon), constraints and exclusions."""
    p = np.asarray(parameters, dtype=float)
    if p.shape not in ((3, 3), (4, 3)) or not np.isfinite(p).all() or np.any(p[1:, 2]):
        raise ValueError("expected oxygen-only LJ")
    if {tuple(sorted(x)) for x in exclusions} != {(i,j) for j in range(len(p)) for i in range(j)}:
        raise ValueError("expected all internal pairs excluded")
    for name, (oh, hh, q, _, _) in MODELS.items():
        if len(q) == len(p) and np.allclose(q, p[:,0], atol=1e-7, rtol=0):
            expected = [oh, oh, hh] + ([.01577] if len(q) == 4 else [])
            if len(distances) == len(expected) and np.allclose(distances, expected, atol=2e-5, rtol=0):
                return Water(name, tuple(map(float, p[:,0])), float(p[0,1]), float(p[0,2]),
                             float(cutoff), float(alpha))
    raise ValueError("unrecognized water template")


def openmm_waters(topology, system):
    """Extract one homogeneous 3-site rigid water group from an OpenMM PME system."""
    import openmm as mm
    from openmm import unit, app
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if (nb.getNonbondedMethod() != nb.PME or nb.getUseSwitchingFunction()
            or nb.getNumParticleParameterOffsets() or nb.getNumExceptionParameterOffsets()):
        raise ValueError("requires fixed-parameter PME without LJ switching")
    def md(v):
        return v.value_in_unit_system(unit.md_unit_system) if unit.is_quantity(v) else v
    rc = md(nb.getCutoffDistance())
    alpha = md(nb.getPMEParameters()[0]) or math.sqrt(-math.log(2*nb.getEwaldErrorTolerance()))/rc
    groups = []
    for res in topology.residues():
        atoms = sorted(res.atoms(), key=lambda a: -a.element.atomic_number if a.element else 0)
        if [a.element for a in atoms] == [app.element.oxygen, app.element.hydrogen, app.element.hydrogen]:
            groups.append(tuple(a.index for a in atoms))
    if not groups:
        raise ValueError("no three-site water residues")
    owner = {a:i for i,g in enumerate(groups) for a in g}
    lengths, excluded = {}, set()
    for n in range(system.getNumConstraints()):
        i,j,d = system.getConstraintParameters(n)
        lengths[tuple(sorted((i,j)))] = md(d)
    for n in range(nb.getNumExceptions()):
        i,j,q,_,eps = nb.getExceptionParameters(n)
        if i in owner and j in owner:
            if owner[i] != owner[j] or md(q) or md(eps):
                raise ValueError("unsupported water exception")
            excluded.add(tuple(sorted((i,j))))
    templates = set()
    for g in groups:
        pairs = [(0,1),(0,2),(1,2)]
        keys = [tuple(sorted((g[i],g[j]))) for i,j in pairs]
        if not all(k in lengths and k in excluded for k in keys):
            raise ValueError("missing constraints or exclusions")
        params = tuple(tuple(map(md,nb.getParticleParameters(a))) for a in g)
        templates.add((params,tuple(lengths[k] for k in keys)))
    if len(templates) != 1:
        raise ValueError("mixed water parameters")
    params, distances = templates.pop()
    return identify(params, distances, pairs, rc, alpha), np.asarray(groups)
