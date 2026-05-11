#!/usr/bin/python
#
# PPSTM Simple - Simplified version for CP2K + s-tip only
# Based on PPSTM-1.0.2 by O. Krejci, P. Hapala, P. Jelinek
#

# ==============================
# User-configurable parameters
# ==============================
ppstm_path = '/PPSTM'      # path (absolute or relative) to your PPSTM code #
ncpu = 1

# Main parameters
scan_type = 'v-scan'     # 'didv' | 'STM' | 'v-scan'
V = -0.5                 # voltage (eV relative Fermi); Vmin for scans
V_max = +0.5             # Vmax for scans
dV = 0.1                 # voltage step
eta = 0.1                # Lorentzian smearing (eV)
WF_decay = 0.5           # workfunction change with voltage
sample_orbs = 'sp'       # 'sp' or 'spd'
pbc = (0, 0)             # periodic boundary conditions
lvs = None               # lattice vectors (None for molecule)
spin = None              # None | 'alpha' | 'beta' | 'both'
cp2k_name = 'crazy_mol'  # CP2K calculation name prefix

# Scan grid [xmin, xmax, dx]
x = [0.0, 20.0, 0.25]
y = [0.0, 15.0, 0.25]
z = [10.0, 12.0, 0.1]

# Output options
PNG = True
WSxM = False
XSF = False
NPY = False
plot_atoms = True

# Advanced options
WorkFunction = 5.0
fermi = None
cut_min = -2.5
cut_max = +2.5
cut_atoms = None
lower_atoms = []
lower_coefs = []

# ==============================
# Do not modify below
# ==============================

import os
import sys
sys.path.append(ppstm_path)

if ncpu > 1:
    os.environ['OMP_NUM_THREADS'] = str(ncpu)
    print('OMP_NUM_THREADS:', os.environ['OMP_NUM_THREADS'])

import numpy as np
import pyPPSTM as PS
import pyPPSTM.ReadSTM as RS
import pyPPSTM.GridUtils as GU
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if plot_atoms:
    import pyPPSTM.basUtils as Bu
    import pyPPSTM.elements as elements

assert (PNG or WSxM or XSF or NPY), "No output set to True; nothing to do."

# Fixed tip orbital: s-tip only
tc = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [s, px, py, pz, dz2, dxz, dyz]

# Geometry for plotting
if plot_atoms:
    geom_plot, tmp1, tmp2 = Bu.loadAtoms('input_plot.xyz')
    del tmp1, tmp2
else:
    geom_plot = None

# Scan grid
print("Preparing the scan grid for fixed scan")
extent = (x[0], x[1], y[0], y[1])
tip_r = RS.mkSpaceGrid(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2])
lvec = np.array([[x[0], y[0], z[0]], [x[1] - x[0], 0., 0.], [0., y[1] - y[0], 0.], [0., 0., z[1] - z[0]]])
tip_r0 = tip_r
print("scan grids prepared")

# Lattice vectors for PBC
if isinstance(lvs, (list, tuple, np.ndarray)):
    cell = np.array([[lvs[0][0], lvs[0][1], 0.0], [lvs[1][0], lvs[1][1], 0.0], [0.0, 0.0, 99.9]]) if (len(lvs) == 2) else lvs
elif isinstance(lvs, str):
    cell = np.loadtxt(lvs)
elif pbc == (0, 0) or pbc == (0., 0.):
    cell = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
else:
    print("PBC required, but lattice vector not specified."); exit()

# Read CP2K data
print("Reading electronic & geometry structure files")
if spin is None or spin is False:
    eigEn, coefs, Ratin = RS.read_CP2K_all(cp2k_name, lvs=cell, fermi=fermi, orbs=sample_orbs, pbc=pbc,
                                           cut_min=cut_min, cut_max=cut_max, cut_at=cut_atoms,
                                           lower_atoms=lower_atoms, lower_coefs=lower_coefs)
elif spin == 'alpha' or spin == 'up':
    eigEn, coefs, Ratin = RS.read_CP2K_all(cp2k_name, lvs=cell, fermi=fermi, orbs=sample_orbs, pbc=pbc,
                                           cut_min=cut_min, cut_max=cut_max, cut_at=cut_atoms,
                                           lower_atoms=lower_atoms, lower_coefs=lower_coefs, spin='alpha')
elif spin == 'both':
    eigEn1, coefs1, Ratin = RS.read_CP2K_all(cp2k_name, lvs=cell, fermi=fermi, orbs=sample_orbs, pbc=pbc,
                                             cut_min=cut_min, cut_max=cut_max, cut_at=cut_atoms,
                                             lower_atoms=lower_atoms, lower_coefs=lower_coefs, spin='alpha')
    eigEn2, coefs2, Ratin = RS.read_CP2K_all(cp2k_name, lvs=cell, fermi=fermi, orbs=sample_orbs, pbc=pbc,
                                             cut_min=cut_min, cut_max=cut_max, cut_at=cut_atoms,
                                             lower_atoms=lower_atoms, lower_coefs=lower_coefs, spin='beta')
    eigEn = np.concatenate((eigEn1, eigEn2), axis=0)
    coefs = np.concatenate((coefs1, coefs2), axis=0)
elif spin == 'beta' or spin == 'down':
    eigEn, coefs, Ratin = RS.read_CP2K_all(cp2k_name, lvs=cell, fermi=fermi, orbs=sample_orbs, pbc=pbc,
                                           cut_min=cut_min, cut_max=cut_max, cut_at=cut_atoms,
                                           lower_atoms=lower_atoms, lower_coefs=lower_coefs, spin='beta')
else:
    print("unknown spin"); exit()

print("energies prepared, coefficients read")

# Main calculations
didv_b = False
STM_b = False

if scan_type == 'didv' or scan_type == 'dIdV' or scan_type == 'didv-single':
    didv = np.array([PS.dIdV(V, WorkFunction, eta, eigEn, tip_r, Ratin, coefs, orbs=sample_orbs, s=1.0)])
    didv_b = True
    WF_decay = 0.0
elif scan_type == 'STM' or scan_type == 'STM-single':
    nV = abs(V / dV) + 1
    current = np.array([PS.STM(V, int(nV), WorkFunction, eta, eigEn, tip_r, Ratin, coefs, orbs=sample_orbs, s=1.0, WF_decay=WF_decay)])
    STM_b = True
else:  # v-scan
    current, didv = PS.MSTM(V, V_max, dV, WorkFunction, eta, eigEn, tip_r, Ratin, coefs,
                            orbs=sample_orbs, s=1.0, WF_decay=WF_decay)
    didv_b = True
    STM_b = True


# Plotting helpers
def plotAtoms(atoms, atomSize=0.1, edge=True, ec='k'):
    plt.fig = plt.gcf()
    es = atoms[0]
    xs = atoms[1]
    ys = atoms[2]
    for i in range(len(xs)):
        fc = '#%02x%02x%02x' % elements.ELEMENT_DICT[es[i]][7]
        if not edge:
            ec = fc
        circle = plt.Circle((xs[i], ys[i]), atomSize, fc=fc, ec=ec)
        plt.fig.gca().add_artist(circle)


def plotGeom(atoms=None, atomSize=0.1):
    if atoms is not None:
        plotAtoms(atoms, atomSize=atomSize)


# Output
Voltages = np.arange(V, V_max + 0.001, dV)
print("Voltages", Voltages)
namez = []
for V_ in Voltages:
    namez.append(str(round(V_, 2)))

NoV = len(didv) if didv_b else len(current)
NoH = len(didv[0]) if didv_b else len(current[0])

if PNG:
    print("Plotting...")
    for vv in range(NoV):
        for k in range(NoH):
            name_plot = namez[vv] + ';height:' + str(k) + ';tip:fixed;s'
            if didv_b:
                plt.figure(figsize=(0.5 * lvec[1, 0], 0.5 * lvec[2, 1]))
                plt.imshow(didv[vv, k, :, :], origin='lower', extent=extent, cmap='gray')
                plotGeom(atoms=geom_plot)
                plt.xlabel(r' Tip_x $\AA$')
                plt.ylabel(r' Tip_y $\AA$')
                plt.title("dIdV:" + name_plot)
                plt.savefig('didv_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction - Voltages[vv] * WF_decay) + "_eta_" + str(eta) + '_%03d.png' % k, bbox_inches='tight')
                plt.close()
            if STM_b:
                plt.figure(figsize=(0.5 * lvec[1, 0], 0.5 * lvec[2, 1]))
                plt.imshow(current[vv, k, :, :], origin='lower', extent=extent, cmap='gray')
                plotGeom(atoms=geom_plot)
                plt.xlabel(r' Tip_x $\AA$')
                plt.ylabel(r' Tip_y $\AA$')
                plt.title("STM:" + name_plot)
                plt.savefig('STM_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction) + "_WF_decay_" + str(round(WF_decay, 1)) + "_eta_" + str(eta) + '_%03d.png' % k, bbox_inches='tight')
                plt.close()
    print("Plots saved")

if WSxM:
    print("Writing WSxM files")
    for vv in range(NoV):
        for k in range(NoH):
            if didv_b:
                name_file = 'didv_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction - Voltages[vv] * WF_decay) + "_eta_" + str(eta) + '_%03d.xyz' % k
                tmp_curr = didv[vv, k, :, :].flatten()
                out_curr = np.zeros((len(tmp_curr), 3))
                out_curr[:, 0] = tip_r0[k, :, :, 0].flatten()
                out_curr[:, 1] = tip_r0[k, :, :, 1].flatten()
                out_curr[:, 2] = tmp_curr.copy()
                f = open(name_file, 'w')
                print("WSxM file copyright Nanotec Electronica", file=f)
                print("WSxM ASCII XYZ file; obtained from dIdV code by Krejci et al.", file=f)
                print("X[A]  Y[A]  Z[A]", file=f)
                print("", file=f)
                np.savetxt(f, out_curr)
                f.close()
            if STM_b:
                name_file = 'STM_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction) + "_WF_decay_" + str(round(WF_decay, 1)) + "_eta_" + str(eta) + '_%03d.xyz' % k
                tmp_curr = current[vv, k, :, :].flatten()
                out_curr = np.zeros((len(tmp_curr), 3))
                out_curr[:, 0] = tip_r0[k, :, :, 0].flatten()
                out_curr[:, 1] = tip_r0[k, :, :, 1].flatten()
                out_curr[:, 2] = tmp_curr.copy()
                f = open(name_file, 'w')
                print("WSxM file copyright Nanotec Electronica", file=f)
                print("WSxM ASCII XYZ file; obtained from dIdV code by Krejci et al.", file=f)
                print("X[A]  Y[A]  Z[A]", file=f)
                print("", file=f)
                np.savetxt(f, out_curr)
                f.close()
    print("WSxM files written")

if XSF:
    print("Writing XSF files")
    xsf_head = Bu.At2XSF(geom_plot) if plot_atoms else None
    for vv in range(NoV):
        if didv_b:
            name_file = 'didv_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction - Voltages[vv] * WF_decay) + "_eta_" + str(eta) + '.xsf'
            GU.saveXSF(name_file, didv[vv], lvec, head=xsf_head)
        if STM_b:
            name_file = 'STM_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction) + "_WF_decay_" + str(round(WF_decay, 1)) + "_eta_" + str(eta) + '.xsf'
            GU.saveXSF(name_file, current[vv], lvec, head=xsf_head)
    print("XSF files written")

if NPY:
    print("Writing npy binary files")
    for vv in range(NoV):
        if didv_b:
            name_file = 'didv_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction - Voltages[vv] * WF_decay) + "_eta_" + str(eta)
            np.save(name_file, didv[vv])
        if STM_b:
            name_file = 'STM_' + namez[vv] + "_tip_fixed-s_WF_" + str(WorkFunction) + "_WF_decay_" + str(round(WF_decay, 1)) + "_eta_" + str(eta)
            np.save(name_file, current[vv])
    print("NPY files written")

print()
print("Done")
print()
