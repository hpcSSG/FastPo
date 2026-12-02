"""Small independent double-precision force fixture; never a performance input."""
import math
import random
import struct
import sys

f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
rng = random.Random(514)
box = list(map(f32, [4.1, 5.2, 6.3]))
cut, alpha = map(f32, [1.0, 2.9])
particles = []
for iz in range(7):
    for iy in range(6):
        for ix in range(5):
            particles.append(list(map(f32, [
                .17 + ix*.79 + rng.uniform(-.03, .03),
                .23 + iy*.83 + rng.uniform(-.03, .03),
                .31 + iz*.87 + rng.uniform(-.03, .03),
                rng.uniform(-.8, .8), rng.uniform(.22, .4), rng.uniform(.05, .5)])))
# A physically unwrapped particle tests bin wrapping and nonperiodic exceptions.
particles[0][0] = f32(particles[0][0] + box[0])
exceptions = [(0, 1, 0., .3, 0.), (2, 3, -.13, .29, .07), (4, 205, .02, .31, .08)]
exceptions = [(i, j, *map(f32, (q, s, e))) for i, j, q, s, e in exceptions]
exmap = {(i,j): (q,s,e) for i,j,q,s,e in exceptions}
force = [[0., 0., 0.] for _ in particles]
k = 138.93545764438198
for i, a in enumerate(particles):
    for j in range(i+1, len(particles)):
        b = particles[j]
        raw = [a[d]-b[d] for d in range(3)]
        delta = [raw[d]-box[d]*round(raw[d]/box[d]) for d in range(3)]
        r2 = sum(x*x for x in delta)
        r = math.sqrt(r2)
        ar = alpha*r
        ex = exmap.get((i,j))
        coef = 0.
        if ex:
            coef = -k*a[3]*b[3]*(math.erf(ar)/r**3-2*alpha/math.sqrt(math.pi)*math.exp(-ar*ar)/r2)
        elif r < cut:
            s6 = ((a[4]+b[4])*.5/r)**6
            coef = k*a[3]*b[3]*(math.erfc(ar)/r**3+2*alpha/math.sqrt(math.pi)*math.exp(-ar*ar)/r2)
            coef += 24*math.sqrt(a[5]*b[5])*s6*(2*s6-1)/r2
        contribution = [coef*x for x in delta]
        if ex:
            q,s,e = ex
            rr2 = sum(x*x for x in raw)
            rr = math.sqrt(rr2)
            s6 = (s/rr)**6
            physical = k*q/rr**3+24*e*s6*(2*s6-1)/rr2
            contribution = [contribution[d]+physical*raw[d] for d in range(3)]
        for d in range(3):
            force[i][d] += contribution[d]
            force[j][d] -= contribution[d]
with open(sys.argv[1], 'wb') as stream:
    stream.write(struct.pack('<III5f', 0x44484652, len(particles), len(exceptions), cut, alpha, *box))
    for row in particles:
        stream.write(struct.pack('<6f', *row))
    for row in exceptions:
        stream.write(struct.pack('<ii3f', *row))
    for row in force:
        stream.write(struct.pack('<3d', *row))
