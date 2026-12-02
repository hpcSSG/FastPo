"""OpenMM integration tests for periodic replication, without GPU allocation."""
import types
import unittest

class ReplicationTest(unittest.TestCase):
    def test_topology_bonds_and_box(self):
        from openmm import app,Vec3,unit
        import numpy as np
        from nptbench.systems import replicate
        top=app.Topology()
        residue=top.addResidue('DUM',top.addChain())
        first=top.addAtom('C',app.element.carbon,residue)
        second=top.addAtom('O',app.element.oxygen,residue)
        top.addBond(first,second)
        top.setPeriodicBoxVectors((Vec3(3,0,0),Vec3(0,4,0),Vec3(0,0,5))*unit.nanometer)
        pdb=types.SimpleNamespace(topology=top,positions=np.array([[0,0,0],[0.1,0,0]])*unit.nanometer)
        result,positions,shape=replicate(pdb,8)
        self.assertEqual(shape,(2,2,2))
        self.assertEqual(result.getNumAtoms(),16)
        self.assertEqual(result.getNumBonds(),8)
        self.assertTrue(all(b.index==a.index+1 for a,b in result.bonds()))
        np.testing.assert_allclose(result.getPeriodicBoxVectors().value_in_unit(unit.nanometer),np.diag([6,8,10]))
        xyz=positions.value_in_unit(unit.nanometer)
        np.testing.assert_allclose(xyz[-2],[3,4,5])
        np.testing.assert_allclose(xyz[-1]-xyz[-2],[0.1,0,0])

if __name__=='__main__':unittest.main()
