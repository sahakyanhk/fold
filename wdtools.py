import numpy as np


def rotate(bb, k, D):
    """Rotate a backbone about one bond.

    bb : (L, 3, 3) array of N, CA, C coordinates.
    k  : bond index. Flattened to (3L, 3), the bond joins atom k to atom k+1;
         every atom after k moves. k = 3i -> phi(i), 3i+1 -> psi(i), 3i+2 -> omega(i).
    D  : rotation in degrees, -180..180.

    Returns a new (L, 3, 3) array.
    """
    x = bb.reshape(-1, 3).copy()

    p, q = x[k], x[k + 1]                     # bond axis
    u = (q - p) / np.linalg.norm(q - p)
    t = np.radians(D)
    K = np.array([[0, -u[2], u[1]],
                  [u[2], 0, -u[0]],
                  [-u[1], u[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)   # Rodrigues

    x[k + 1:] = (x[k + 1:] - p) @ R.T + p     # move the downstream segment
    return x.reshape(bb.shape)


def dihedral(bb, k):
    """Current torsion (degrees) of bond k, using the same indexing as rotate()."""
    p0, p1, p2, p3 = bb.reshape(-1, 3)[k - 1:k + 3]
    b1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    v = (p0 - p1) - np.dot(p0 - p1, b1) * b1
    w = (p3 - p2) - np.dot(p3 - p2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def set_dihedral(bb, k, D):
    """Set bond k's torsion to an absolute value instead of adding a delta."""
    return rotate(bb, k, D - dihedral(bb, k))


# --------------------------------------------------------------- PDB I/O
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
       "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
       "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
AA1 = {v: k for k, v in AA3.items()}
AA3_EXTRA = {"MSE": "M", "SEC": "U", "PYL": "O", "HSD": "H", "HSE": "H"}


def read_pdb(path, chain=None):
    """PDB file -> ((L, 3, 3) N/CA/C coordinates, one-letter sequence).

    Takes the first chain unless `chain` is given. Keeps altloc A/blank,
    skips residues missing any backbone atom, and stops at the first ENDMDL.
    """
    table = {**AA3, **AA3_EXTRA}
    res, order = {}, []
    for line in open(path):
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM") or
                (line.startswith("HETATM") and line[17:20].strip() in AA3_EXTRA)):
            continue
        if line[16] not in " A":                      # altloc
            continue
        name = line[12:16].strip()
        if name not in ("N", "CA", "C"):
            continue
        ch = line[21]
        if chain is not None and ch != chain:
            continue
        key = (ch, line[22:27])                       # chain + resseq + icode
        if key not in res:
            res[key] = {"aa": table.get(line[17:20].strip(), "X")}
            order.append(key)
        res[key][name] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))

    if chain is None and order:
        first = order[0][0]
        order = [k for k in order if k[0] == first]

    order = [k for k in order if all(a in res[k] for a in ("N", "CA", "C"))]
    bb = np.array([[res[k]["N"], res[k]["CA"], res[k]["C"]] for k in order])
    seq = "".join(res[k]["aa"] for k in order)
    return bb, seq


def _place(a, b, c, bond, angle, torsion):
    """NeRF: position an atom at given bond/angle/torsion (deg) off the a-b-c frame."""
    ang, tor = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    return c + (-bond * np.cos(ang) * bc
                + bond * np.sin(ang) * np.cos(tor) * np.cross(n, bc)
                + bond * np.sin(ang) * np.sin(tor) * n)


def _carbonyl_O(bb):
    """Place O(i) 1.231 A from C(i), sp2-planar between CA(i) and N(i+1).

    The final residue has no N(i+1), so its O is built at an arbitrary psi of 0.
    """
    CA, C = bb[:, 1], bb[:, 2]
    u = (C - CA) / np.linalg.norm(C - CA, axis=1, keepdims=True)
    v = C[:-1] - bb[1:, 0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = u[:-1] + v
    O = np.empty_like(C)
    O[:-1] = C[:-1] + 1.231 * d / np.linalg.norm(d, axis=1, keepdims=True)
    O[-1] = _place(bb[-1, 0], CA[-1], C[-1], 1.231, 120.8, 180.0)
    return O


def write_pdb(path, bb, seq=None, chain="A", with_O=True):
    """((L, 3, 3) array, sequence) -> PDB file. Rebuilds the carbonyl O."""
    L = len(bb)
    seq = seq or "G" * L
    if len(seq) != L:
        raise ValueError(f"sequence has {len(seq)} residues, coordinates have {L}")
    O = _carbonyl_O(bb) if with_O else None

    with open(path, "a") as fh:
        n = 0
        for i in range(L):
            rn = AA1.get(seq[i], "GLY")
            atoms = [("N", bb[i, 0]), ("CA", bb[i, 1]), ("C", bb[i, 2])]
            if with_O:
                atoms.append(("O", O[i]))
            for name, (x, y, z) in atoms:
                n += 1
                #        6      5    1   4    1   3   1  1   4   4        8      8      8
                fh.write(f"ATOM  {n:5d}  {name:<3s} {rn:>3s} {chain}{i+1:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
                         f"{name[0]:>2s}\n")
        fh.write(f"TER   {n+1:5d}      {AA1.get(seq[-1], 'GLY'):>3s} {chain}{L:4d}\nEND\n")
