import unittest

class ReplicateSystemTest(unittest.TestCase):
    def test_parameter_indices_and_counts(self):
        import openmm as mm
        from openmm import unit,Vec3
        import numpy as np
        from nptbench.systems import replicate_system
        system=mm.System()
        for _ in range(4):system.addParticle(12)
        system.setDefaultPeriodicBoxVectors(Vec3(3,0,0),Vec3(0,3,0),Vec3(0,0,3))
        system.addConstraint(0,1,0.1)
        nb=mm.NonbondedForce()
        for i in range(4):nb.addParticle(i*.1,.3,.2)
        nb.addException(0,1,0,.1,0)
        nb.setNonbondedMethod(nb.PME)
        nb.setCutoffDistance(.9)
        system.addForce(nb)
        bond=mm.HarmonicBondForce();bond.addBond(0,1,.1,100);system.addForce(bond)
        angle=mm.HarmonicAngleForce();angle.addAngle(0,1,2,1,100);system.addForce(angle)
        torsion=mm.PeriodicTorsionForce();torsion.addTorsion(0,1,2,3,2,0,1);system.addForce(torsion)
        positions=np.array([[0,0,0],[.1,0,0],[.1,.1,0],[.2,.1,0]])*unit.nanometer
        result,xyz,shape=replicate_system(system,positions,8)
        self.assertEqual(result.getNumParticles(),32)
        self.assertEqual(result.getNumConstraints(),8)
        self.assertEqual(result.getConstraintParameters(7)[:2],[28,29])
        self.assertEqual(result.getForce(0).getNumExceptions(),8)
        self.assertEqual(result.getForce(0).getExceptionParameters(7)[:2],[28,29])
        self.assertEqual(result.getForce(1).getBondParameters(7)[:2],[28,29])
        self.assertEqual(result.getForce(2).getAngleParameters(7)[:3],[28,29,30])
        self.assertEqual(result.getForce(3).getTorsionParameters(7)[:4],[28,29,30,31])
        self.assertEqual(result.getForce(0).getParticleParameters(31),nb.getParticleParameters(3))
        self.assertEqual(result.getForce(0).getCutoffDistance(),nb.getCutoffDistance())
        self.assertEqual(result.getForce(1).getBondParameters(7)[2:],bond.getBondParameters(0)[2:])
        np.testing.assert_allclose(xyz.value_in_unit(unit.nanometer)[-4],[3,3,3])
        for i in range(32):self.assertEqual(result.getParticleMass(i),12*unit.dalton)

if __name__=='__main__':unittest.main()
