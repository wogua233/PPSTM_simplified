#!/usr/bin/python

import os
import sys
import numpy as np
from . import basUtils as bU
from . import elements

# this library has functions for reading STM coefficients and making a grid for non-relaxed 3D scan

# global variables:
cut_at_ = -1
pbc_ = (0, 0)
lower_atoms_ = []
lower_coefs_ = []
cut_min_ = -15.0
cut_max_ = 5.0
n_min_ = 0
n_max_ = 0
Ynum_ = 4
num_at_ = -1
dOrbRes_ = True

LIB_PATH = os.path.dirname(os.path.realpath(__file__))
print(" ProbeParticle Library DIR = ", LIB_PATH)


def mkSpaceGrid(xmin, xmax, dx, ymin, ymax, dy, zmin, zmax, dz):
    '''
    mkSpaceGrid(xmin,xmax,dx,ymin,ymax,dy,zmin,zmax,dz):
    Give rectangular grid along the main cartesian axes for non-relaxed dI/dV or STM - 4D grid of xyz coordinates.
    '''
    h = np.mgrid[xmin:xmax + 0.0001:dx, ymin:ymax + 0.0001:dy, zmin:zmax + 0.0001:dz]
    f = np.transpose(h)
    sh = f.shape
    print("Grid has dimensions: ", sh)
    return f


def initial_check(orbs='sp', pbc=(1, 1), imaginary=False, cut_min=-15.0, cut_max=5.0, cut_at=-1, lower_atoms=[], lower_coefs=[]):
    assert ((orbs == 'sp') or (orbs == 'spd')), "sorry I can't do different orbitals"
    assert (imaginary == False), "sorry imaginary version is under development"
    print("reading CP2K LCAO coefficients for basis: ", orbs)
    global cut_at_
    cut_at_ = -1 if cut_at == None else cut_at
    global pbc_
    pbc_ = pbc
    global cut_min_
    cut_min_ = cut_min
    global cut_max_
    cut_max_ = cut_max
    global Ynum_
    Ynum_ = 4 if (orbs == 'sp') else 9
    global lower_atoms_
    lower_atoms_ = lower_atoms if lower_atoms != 'no-d-rescalling' else []
    global dOrbRes_
    dOrbRes_ = True if lower_atoms != 'no-d-rescalling' else False
    global lower_coefs_
    lower_coefs_ = lower_coefs


def cut_atoms(atoms):
    assert (cut_at_ <= len(atoms[1])), "wrong cut for atoms"
    if not ((cut_at_ == -1) or (cut_at_ == len(atoms[1]))):
        atoms2 = [atoms[0][:cut_at_], atoms[1][:cut_at_], atoms[2][:cut_at_], atoms[3][:cut_at_]]
    else:
        atoms2 = atoms
    global num_at_
    num_at_ = len(atoms2[1])
    return atoms2


def for_PBC(atoms, lvs):
    if (pbc_ != ((0, 0) or (0., 0.))):
        assert (lvs != (None or [])), "Lattice vectors (cell) not specified"
        print("Applying PBC")
        if (pbc_ == (0.5, 0.5)):
            atoms = bU.multCell(atoms, lvs, m=(2, 2, 1))
            Rs = np.array([atoms[1], atoms[2], atoms[3]])
        else:
            atoms = bU.multCell(atoms, lvs, m=((int(2 * pbc_[0]) + 1), (int(2 * pbc_[1]) + 1), 1))
            Rs = np.array([atoms[1], atoms[2], atoms[3]])
            Rs[0] -= int(pbc_[0]) * lvs[0, 0] + int(pbc_[1]) * lvs[1, 0]
            Rs[1] -= int(pbc_[0]) * lvs[0, 1] + int(pbc_[1]) * lvs[1, 1]
        print(" Number of atoms after PBC: ", len(Rs[0]))
    else:
        Rs = np.array([atoms[1], atoms[2], atoms[3]])
    Ratin = np.transpose(Rs).copy()
    return Ratin


def get_FIREBALL_geom(geom='answer.bas', lvs=None, sl=False):
    print(" # ============ define atoms ============")
    atoms, nDim, tmp = bU.loadAtoms(geom, sl=sl)
    del nDim, tmp
    atoms = cut_atoms(atoms)
    print(" Number of atoms: ", num_at_)
    Ratin = for_PBC(atoms, lvs)
    print("atomic geometry read")
    return Ratin


def to_fermi(eig, fermi, orig_fermi=0.0):
    fermi = orig_fermi if (fermi == None) else fermi + orig_fermi
    print("The Fermi Level: ", fermi, " eV")
    eig -= fermi
    return eig


def cut_eigenenergies(eig):
    j = 1
    global n_min_, n_max_
    for i in eig:
        n_min_ = j if (i < cut_min_) else n_min_
        n_max_ = j if (i < cut_max_) else n_max_
        j += 1
    assert (n_min_ < n_max_), "no orbitals left for dI/dV"
    return eig[n_min_:n_max_]


def lower_Allorb(coef):
    if (lower_atoms_ != []):
        print('lowering atoms hoppings for atoms:', lower_atoms_)
        i_coef = 0
        for j in lower_atoms_:
            coef[:, j, :] *= lower_coefs_[i_coef]
            i_coef += 1
    return coef


def lower_Dorb(coef):
    d_rescale = 0.2
    if (Ynum_ > 4) and dOrbRes_:
        print("!!! Be aware d-orbs are now rescaled by factor of", d_rescale)
        print("This is due to a faster decay of d-orbs in the original basis sets, but simple rescaling is nasty !!!")
        coef[:, :, 4:] *= d_rescale
    coeff = coef.flatten()
    return coeff.reshape((n_max_ - n_min_, num_at_ * Ynum_))


def remove_coeffs(coeffs):
    if (cut_at_ != -1):
        coeffs = np.delete(coeffs, list(range(cut_at_ * Ynum_, num_at_ * Ynum_)), 1)
    return coeffs


def pbc_coef(coeffs):
    if ((pbc_ != (0, 0)) or (pbc_ != (0.0, 0.0))):
        print("applying pbc")
        coeff = np.repeat(coeffs, int(pbc_[0] * 2 + 1) * int(pbc_[1] * 2 + 1), 0).flatten()
        global num_at_
        num_at_ *= int(pbc_[0] * 2 + 1) * int(pbc_[1] * 2 + 1)
        coeffs = coeff.reshape((n_max_ - n_min_, num_at_ * Ynum_))
    return coeffs


def handle_coef(coef):
    coef = lower_Allorb(coef)
    coeffs = lower_Dorb(coef)
    coeffs = remove_coeffs(coeffs)
    return pbc_coef(coeffs)


def read_CP2K_all(name, fermi=None, orbs='sp', pbc=(1, 1), imaginary=False, cut_min=-15.0, cut_max=5.0, cut_at=-1, lvs=None, lower_atoms=[], lower_coefs=[], spin="closed_shell"):
    initial_check(orbs=orbs, pbc=pbc, imaginary=imaginary, cut_min=cut_min, cut_max=cut_max, cut_at=cut_at, lower_atoms=lower_atoms, lower_coefs=lower_coefs)
    # read geometry
    Ratin = get_FIREBALL_geom(geom=name + ".xyz", lvs=lvs, sl=True)
    labels, eig, occs, evecs, fermi_energy = read_cp2k_MO_file(name + "-cartesian-mos-1_0.MOLog", spin=spin)
    lumo = np.argmax(occs == 0.0)
    homo = lumo - 1

    # select relevant MOs
    eig = to_fermi(eig, fermi, orig_fermi=fermi_energy)
    eig = cut_eigenenergies(eig)

    # copy coefficients of relevant MOs
    coef = np.zeros((n_max_ - n_min_, num_at_, Ynum_))
    for i in range(n_min_, n_max_):
        ii = i - n_min_
        for j, label in enumerate(labels):
            iatom = int(label[1]) - 1
            if (iatom >= num_at_):
                break
            func = label[3]
            if func.endswith("s"):
                coef[ii, iatom, 0] += evecs[j, i]
            elif func.endswith("py"):
                coef[ii, iatom, 1] += evecs[j, i]
            elif func.endswith("pz"):
                coef[ii, iatom, 2] += evecs[j, i]
            elif func.endswith("px"):
                coef[ii, iatom, 3] += evecs[j, i]
            elif func.endswith("dxy"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 4] += evecs[j, i]
            elif func.endswith("dyz"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 5] += evecs[j, i]
            elif func.endswith("dz2"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 6] += evecs[j, i]
            elif func.endswith("dxz"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 7] += evecs[j, i]
            elif func.endswith("dx2"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 8] += evecs[j, i]
            elif func.endswith("dy2"):
                if (orbs == 'spd'):
                    coef[ii, iatom, 8] -= evecs[j, i]  # dx2 - dy2
            else:
                raise Exception("Unknown orbital type: " + func)

    coeffs = handle_coef(coef)
    print("All coefficients read")
    return eig.copy(), coeffs.copy(), Ratin.copy()


def read_cp2k_MO_file(fn, spin):
    '''reads files with basis decomposition of states == Molecular orbitals'''
    print(("Reading CP2K MOs from:" + fn))

    f = open(fn)
    lines = []
    for l in f.readlines():
        l = l.strip()
        if (len(l) == 0):
            continue
        lines.append(l)
    f.close()

    parts = None
    tmp_i = None
    for i in np.arange(1, 5):
        if lines[-1 * i][0] == "F" or lines[-1 * i][0] == "Fermi":
            parts = lines[-1 * i - 1].split()
            tmp_i = -1 * i - 1
            break
    assert parts != None, "We didn't find the -- Fermi -- line - meaning the end of the file"
    nbasis = int(parts[0])
    natoms = int(parts[1])
    nmos = int(lines[-nbasis - 2 + tmp_i].split()[-1])
    nlines_per_spin = (nbasis + 3) * ((nmos + 3) // 4) + 0
    print(("Found %d MOs spanned by %d basis functions centered on %d atoms." % (nmos, nbasis, natoms)))
    del tmp_i

    if spin == "alpha":
        first_line = 0
        assert lines[first_line].strip() == "ALPHA MO EIGENVALUES, MO OCCUPATION NUMBERS, AND CARTESIAN MO EIGENVECTORS", ("Wrong line:", lines[first_line].strip())
    elif spin == "beta":
        for i in np.arange(0, 5):
            first_line = nlines_per_spin + i
            if lines[first_line].strip() == "BETA MO EIGENVALUES, MO OCCUPATION NUMBERS, AND CARTESIAN MO EIGENVECTORS":
                break
        assert lines[first_line].strip() == "BETA MO EIGENVALUES, MO OCCUPATION NUMBERS, AND CARTESIAN MO EIGENVECTORS"
    elif spin == "closed_shell":
        first_line = 0
        assert lines[first_line].strip() == "MO EIGENVALUES, MO OCCUPATION NUMBERS, AND CARTESIAN MO EIGENVECTORS"
    else:
        raise Exception("Unknown spin: " + spin)

    last_line = first_line + nlines_per_spin
    fermi_line = -1
    for i in range(-3, 6):
        if lines[last_line + i].startswith("Fermi energy:"):
            fermi_line = last_line + i
            break
    assert fermi_line >= 0, ("fermi_line number <= 0 - we didn't find fermi line in the MOLog file:", fermi_line)
    fermi_energy = 27.211385 * float(lines[fermi_line].split()[2])

    idx = []
    evals = []
    occs = []
    evecs = [list() for i in range(nbasis)]
    labels = [l.split()[:4] for l in lines[first_line + 4:first_line + nbasis + 4]]
    for i in range((nmos + 3) // 4):
        a = first_line + i * (nbasis + 3) + 1
        idx.extend(lines[a].split())
        evals.extend(lines[a + 1].split())
        occs.extend(lines[a + 2].split())
        for j in range(nbasis):
            parts = lines[a + 3 + j].split()
            assert parts[:4] == labels[j]
            evecs[j].extend(parts[4:])

    assert np.all(np.array(idx, int) == np.arange(nmos) + 1)
    evals = np.array(evals, float)
    occs = np.array(occs, float)
    evecs = np.array(evecs, float)
    assert evals.shape == (nmos,)
    assert occs.shape == (nmos,)
    assert evecs.shape == (nbasis, nmos)

    evals = 27.211385 * evals

    return labels, evals, occs, evecs, fermi_energy


############## END OF LIBRARY ##################################
