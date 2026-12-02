"""Topology-preserving periodic replication of parameterized systems."""
import itertools
from .scaling import shape_for_cells

def replicate(pdb, cells):
    """Replicate complete topologies and periodic vectors; no molecular cuts."""
    import numpy as np
    from openmm import app, unit, Vec3
    shape = shape_for_cells(cells)
    box = np.array(pdb.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    xyz = pdb.positions.value_in_unit(unit.nanometer)
    top = app.Topology()
    positions = np.empty((len(xyz)*cells,3))
    bonds = list(pdb.topology.bonds())
    for copy, index in enumerate(itertools.product(*(range(x) for x in shape))):
        mapping = {}
        for chain in pdb.topology.chains():
            newchain = top.addChain()
            for residue in chain.residues():
                newres = top.addResidue(residue.name,newchain)
                for atom in residue.atoms():
                    mapping[atom] = top.addAtom(atom.name,atom.element,newres)
        for bond in bonds:
            top.addBond(mapping[bond[0]],mapping[bond[1]],bond.type,bond.order)
        positions[copy*len(xyz):(copy+1)*len(xyz)] = xyz + np.array(index)@box
    top.setPeriodicBoxVectors(tuple(Vec3(*(box[i]*shape[i])) for i in range(3))*unit.nanometer)
    return top,positions*unit.nanometer,shape

def replicate_system(base,base_positions,cells):
    """Copy parameterized standard Amber forces without rebuilding large topology."""
    import numpy as np
    import openmm as mm
    from openmm import unit,Vec3
    result=mm.System()
    count=base.getNumParticles()
    shape=shape_for_cells(cells)
    box=np.array([v.value_in_unit(unit.nanometer) for v in base.getDefaultPeriodicBoxVectors()])
    result.setDefaultPeriodicBoxVectors(*(Vec3(*(box[i]*shape[i]))*unit.nanometer for i in range(3)))
    def md(value):
        return value.value_in_unit_system(unit.md_unit_system) if unit.is_quantity(value) else value
    masses=[md(base.getParticleMass(i)) for i in range(count)]
    constraints=[tuple(map(md,base.getConstraintParameters(i))) for i in range(base.getNumConstraints())]
    if any(base.isVirtualSite(i) for i in range(count)):
        raise ValueError('Virtual sites are not supported by the TIP3P replication path')
    for copy in range(cells):
        offset=copy*count
        for mass in masses:result.addParticle(mass)
        for a,b,d in constraints:result.addConstraint(a+offset,b+offset,d)
    for force in base.getForces():
        if isinstance(force,mm.CMMotionRemover):continue
        target=type(force)()
        if isinstance(force,mm.NonbondedForce):
            if force.getNumParticleParameterOffsets() or force.getNumExceptionParameterOffsets() or force.getNumGlobalParameters():
                raise ValueError('Parameter offsets are not supported')
            for attr in ['NonbondedMethod','CutoffDistance','EwaldErrorTolerance',
                         'UseSwitchingFunction','SwitchingDistance','UseDispersionCorrection',
                         'ExceptionsUsePeriodicBoundaryConditions','IncludeDirectSpace']:
                getattr(target,'set'+attr)(getattr(force,'get'+attr)())
            target.setPMEParameters(*force.getPMEParameters())
            target.setLJPMEParameters(*force.getLJPMEParameters())
            particles=[tuple(map(md,force.getParticleParameters(i))) for i in range(count)]
            exceptions=[tuple(map(md,force.getExceptionParameters(i))) for i in range(force.getNumExceptions())]
            for copy in range(cells):
                offset=copy*count
                for values in particles:target.addParticle(*values)
                for a,b,q,s,e in exceptions:target.addException(a+offset,b+offset,q,s,e)
        elif isinstance(force,(mm.HarmonicBondForce,mm.HarmonicAngleForce,mm.PeriodicTorsionForce)):
            arity,kind = (2,'Bond') if isinstance(force,mm.HarmonicBondForce) else ((3,'Angle') if isinstance(force,mm.HarmonicAngleForce) else (4,'Torsion'))
            params=[tuple(map(md,getattr(force,'get'+kind+'Parameters')(i))) for i in range(getattr(force,'getNum'+kind+'s')())]
            target.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
            for copy in range(cells):
                offset=copy*count
                for values in params:
                    getattr(target,'add'+kind)(*[v+offset for v in values[:arity]],*values[arity:])
        else:raise ValueError('Unsupported force for replication: '+type(force).__name__)
        target.setForceGroup(force.getForceGroup())
        result.addForce(target)
    xyz=np.array(base_positions.value_in_unit(unit.nanometer))
    positions=np.empty((count*cells,3))
    for copy,index in enumerate(itertools.product(*(range(n) for n in shape))):
        positions[copy*count:(copy+1)*count]=xyz+np.array(index)@box
    return result,positions*unit.nanometer,shape
