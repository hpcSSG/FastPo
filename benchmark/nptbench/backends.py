"""Equivalent OpenMM and cuPotential force/integrator/context setup."""


def create_context(system,args):
    import openmm as mm
    from openmm import unit
    engine = mm
    if args.backend == 'cupotential':
        import nv_openmm_plugin as engine
        for i,force in enumerate(system.getForces()):
            if isinstance(force,mm.NonbondedForce):
                if getattr(args, "pme", False):
                    system.addForce(engine.NonbondedForce(force, 1.15, engine.NonbondedForce.PME))
                else:
                    system.addForce(engine.NonbondedForce(force))
                system.removeForce(i)
                break
    for i in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(i),mm.CMMotionRemover):
            system.removeForce(i)
    # Two force groups enable independent force diagnostics. Whole-step graph
    # timings are measured in separate runs with --mode npt.
    for force in system.getForces():
        force.setForceGroup(0 if 'Nonbonded' in type(force).__name__ else 1)
    if args.mode == 'integrator':
        for i in reversed(range(system.getNumForces())):
            system.removeForce(i)
    if args.backend=='openmm' and args.com_frequency:
        system.addForce(mm.CMMotionRemover(args.com_frequency))
    if args.mode == 'npt':
        baro = engine.MonteCarloBarostat(1*unit.bar,300*unit.kelvin,25)
        baro.setRandomNumberSeed(2026)
        system.addForce(baro)
    if args.backend=='cupotential':
        integ=engine.LangevinMiddleIntegrator(300*unit.kelvin,1/unit.picosecond,
                    args.timestep_fs*unit.femtosecond,comFrequency=args.com_frequency)
    else:
        integ=engine.LangevinMiddleIntegrator(300*unit.kelvin,1/unit.picosecond,args.timestep_fs*unit.femtosecond)
    integ.setRandomNumberSeed(2026)
    integ.setConstraintTolerance(1e-5)
    context = mm.Context(system,integ,mm.Platform.getPlatformByName('CUDA'),
                         {'Precision':'mixed','DeviceIndex':'0'})
    return context,integ
