# wdtools

Manipulate a protein backbone through its torsion angles. Pure numpy, no dependencies.

A torsion rotation is a **rigid rotation of everything downstream of a bond**: bond
lengths and bond angles are untouched, only the dihedral changes.

## Representation

The backbone is a single `(L, 3, 3)` float array — `L` residues x `(N, CA, C)` x `(x, y, z)`.

The point of this shape is that `bb.reshape(-1, 3)` puts the atoms in **bonded chain
order** (N, CA, C, N, CA, C, ...), so "the part of the chain that moves" is just a slice.
That makes one integer enough to name any rotatable bond:

| bond index `k` | bond  | torsion      |
|----------------|-------|--------------|
| `3*i`          | N→CA  | **phi** of residue `i`   |
| `3*i + 1`      | CA→C  | **psi** of residue `i`   |
| `3*i + 2`      | C→N   | **omega** of residue `i` |

Bond `k` joins flat atoms `k` and `k+1`; every atom after `k` rotates.

## API

```python
bb, seq = read_pdb(path, chain=None)   # PDB  -> (L,3,3) array + one-letter sequence
write_pdb(path, bb, seq)               # array + sequence -> PDB (rebuilds carbonyl O)

ang = dihedral(bb, k)                  # read torsion of bond k, in degrees
bb2 = rotate(bb, k, D)                 # add D degrees
bb2 = set_dihedral(bb, k, D)           # set to D degrees
```

All three return a **new** array; nothing is modified in place.

## Examples

### Load a structure

```python
import numpy as np
from wdtools import read_pdb, write_pdb, rotate, dihedral, set_dihedral

bb, seq = read_pdb("d1asha_.pdb")
print(bb.shape, len(seq))
print(seq[:40])
```

```
(147, 3, 3) 147
ANKTRELCMKSLEHAKVDTSNEARQDGIDLYKHMFENYPP
```

### Read the Ramachandran angles

```python
for i in (5, 6, 7):
    print(f"res {i:3d}  phi {dihedral(bb,3*i):7.1f}"
          f"  psi {dihedral(bb,3*i+1):7.1f}"
          f"  omega {dihedral(bb,3*i+2):7.1f}")
```

```
res   5  phi   -68.4  psi   -42.2  omega   179.0
res   6  phi   -68.0  psi   -41.5  omega   175.6
res   7  phi   -64.0  psi   -44.4  omega  -178.7
```

Around -60/-45 with omega near 180 — an alpha helix, as expected for a globin.

### Rotate a single torsion

```python
print(f"before {dihedral(bb, 3*50):7.2f}")

new = rotate(bb, 3*50, 37.0)          # add 37 degrees to phi of residue 50
print(f"after  {dihedral(new, 3*50):7.2f}")

new = set_dihedral(bb, 3*50, -57.0)   # or set it outright
print(f"set    {dihedral(new, 3*50):7.2f}")

write_pdb("rotated.pdb", new, seq)
```

```
before  -74.60
after   -37.60
set     -57.00
```

### Rebuild the whole chain as an ideal alpha helix

Set every torsion in N-to-C order. Rotating bond `k` only touches atoms after `k`, so
each assignment leaves the earlier ones intact — no iteration needed.

```python
h = bb.copy()
for i in range(len(h)):
    if i > 0:           h = set_dihedral(h, 3*i,    -57.0)   # phi
    if i < len(h) - 1:  h = set_dihedral(h, 3*i+1,  -47.0)   # psi
    if i < len(h) - 1:  h = set_dihedral(h, 3*i+2, 180.0)    # omega

def helix_params(CA):                  # fit an axis, measure rise and radius
    c = CA - CA.mean(0)
    axis = np.linalg.svd(c)[2][0]
    t = c @ axis
    return abs(np.diff(t).mean()), np.linalg.norm(c - np.outer(t, axis), axis=1).mean()

rise, radius = helix_params(h[20:32, 1])
print(f"rise {rise:.2f} A/residue, CA radius {radius:.2f} A")
```

```
rise 1.57 A/residue, CA radius 2.26 A
```

Textbook alpha helix (1.50 A, 2.30 A). Measure over a *local* window — see caveats.

### Confirm the geometry survived

```python
flat = lambda x: np.linalg.norm(np.diff(x.reshape(-1,3), axis=0), axis=1)
print(f"max bond-length change: {np.abs(flat(h) - flat(bb)).max():.1e} A")
```

```
max bond-length change: 1.9e-13 A
```

Every bond length is preserved to machine precision after rebuilding all 438 torsions.

### Sample conformations

```python
rng = np.random.default_rng(0)
w = bb.copy()
for _ in range(10):
    k = rng.integers(1, 3*len(w) - 2)
    w = rotate(w, k, rng.normal(0, 5))     # 5-degree jitter

print(f"CA rmsd: {np.sqrt(((w[:,1]-bb[:,1])**2).sum(1).mean()):.2f} A")
```

```
CA rmsd: 1.37 A
```

### Work on a fragment

```python
fb, fseq = read_pdb("helix.pdb")
print(fb.shape, fseq)
print(f"mean phi {np.mean([dihedral(fb,3*i)   for i in range(1, len(fb))]):.1f}")
print(f"mean psi {np.mean([dihedral(fb,3*i+1) for i in range(len(fb)-1)]):.1f}")
```

```
(16, 3, 3) QAWHEIGREFAKEINK
mean phi -69.3
mean psi -37.9
```

## Caveats

**Rotations are lever arms, not local edits.** Changing one torsion swings the entire
C-terminal remainder of the chain — a 37-degree twist at residue 50 moves the centroid
by 8.6 A. Geometry stays valid but the chain can pass through itself, so sampling needs
a clash check. To move a loop while keeping both ends fixed you need a closure algorithm
(CCD, or analytic loop closure), not single-bond rotations.

**Ideal torsions do not give an ideal helix over long stretches.** Rotation preserves
bond angles, so any deviation in the input carries through. `d1asha_.pdb` has N-CA-C
angles of 111.0 +/- 3.6 degrees, and across 147 residues that spread accumulates into
gentle curvature: a 12-residue window fits a 2.26 A radius, but a global fit over all
147 reports 13.4 A. Measure helical parameters locally, or rebuild from ideal internal
coordinates if you need a straight helix.

**The carbonyl O is reconstructed, not stored.** `(L, 3, 3)` has no room for it, so
`write_pdb` rebuilds each O sp2-planar between CA(i) and N(i+1). Checked against the
crystallographic O atoms in `d1asha_.pdb`: **0.082 A rmsd** (max 0.190 A). The final
residue has no N(i+1) to define psi, so its O is placed at an arbitrary psi = 0 — that
one is a free choice, not a measurement. Pass `with_O=False` to skip it.

**Output is backbone only** — N, CA, C, O, no sidechains and no OXT. Fine for viewers,
DSSP and backbone RMSD; not a complete model for a full-atom force field.

**Reading is deliberately strict.** `read_pdb` keeps altloc A or blank, honours
insertion codes, stops at the first `ENDMDL`, accepts MSE and friends via HETATM, and
**drops residues missing any of N/CA/C** rather than silently splicing a gap into the
chain. It returns the first chain unless you pass `chain="B"`. A dropped residue makes
neighbouring bond indices meaningless, so check `len(seq)` against what you expect.
