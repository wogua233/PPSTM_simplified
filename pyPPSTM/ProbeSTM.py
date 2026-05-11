#!/usr/bin/python

import os
import sys
import numpy as np
from ctypes import c_int, c_double
import ctypes

from . import cpp_utils

# important constants
G2Amp = 7.7480917346E-05  # rescaling into Amper

LIB_PATH = os.path.dirname(os.path.realpath(__file__))
print(" ProbeParticle Library DIR = ", LIB_PATH)


def standart_check(orbs='sp', s=1.0):
    assert ((orbs == 'sp') or (orbs == 'spd')), "sorry I can't do different orbitals"
    assert (s > 0.0), "tip orbital s is zero"
    tip = np.zeros((9))
    tip[0] = s
    orb_t = 4 if (orbs == 'sp') else 9
    return tip, orb_t


def dIdV(V, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0):
    '''
    dIdV(V, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0):
    V - voltage = (energy vs. the Fermi Level in eV);
    WF - workfunction (normally ~5 eV gives reasonable results),
    eta - energy smearing (0.1-0.3 eV) depending on system
    eig - eigenenergies of sample states (=molecular orbitals)
    R - input of points in which you calculate dI/dV
    coes -- LCAO coefficients from read_CP2K_all
    orbs = 'sp' orbitals of the sample (spd for all atoms)
    s - s orbital weight at the tip
    '''
    tip, orb_t = standart_check(orbs=orbs, s=s)
    cur = dIdV_sp_sp(V, WF, eta, eig, R, Rat, coes, tip, orb_t) # 已经是V reduced WF
    return cur


def STM(V, nV, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0, WF_decay=1.0):
    '''
    STM(V, nV, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0, WF_decay=1.0):
    summing more dI/dV via rectangle integration, be aware Work Function is changing with Voltage!
    '''
    assert (float(V) != 0.0), "you cannot have zero Voltage"
    print("STM simulation via more dI/dV calculations")
    print("Be aware Work Function is changing with Voltage by a factor: ", WF_decay)
    ii = 1
    for v_ in np.linspace(0., V, nV):
        print("Start to calculate voltage step %d of %d in total." % (ii, nV))
        ii += 1
        assert (WF - v_ * WF_decay > 0.1), "Non-physical Work Function or Voltage, together WF <= 0.1 eV	"
        print("WF for this step is: ", WF - v_ * WF_decay, " eV")
        i_ = dIdV(v_, WF - v_ * WF_decay, eta, eig, R, Rat, coes, orbs=orbs, s=s)
        if (v_ == 0):
            cur = i_
        else:
            cur += i_
    cur *= abs(V) * G2Amp
    print("All dI/dV steps done, current rescaled into Amperes")
    return cur


def MSTM(Vmin, Vmax, dV, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0, WF_decay=1.0):
    '''
    MSTM(Vmin, Vmax, dV, WF, eta, eig, R, Rat, coes, orbs='sp', s=1.0, WF_decay=1.0):
    Multiple STM simulation via more dI/dV calculations, stores all STMs and dIdVs
    '''
    print("Multiple STM simulation via more dI/dV calculations, store - all STMs and dIdVs")
    print("Be aware Work Function is changing with Voltage by a factor: ", WF_decay)
    Vmin = Vmin if Vmin <= 0.0 else 0.0
    Vmax = Vmax if Vmax >= 0.0 else 0.0
    ii = 0
    v0 = -1
    for v_ in np.arange(Vmin, Vmax + 0.001, dV):
        print("Start to calculate voltage step %d of %d in total." % (ii, len(np.arange(Vmin, Vmax + 0.001, dV))))
        assert (WF - v_ * WF_decay > 0.1), "Non-physical Work Function or Voltage, together WF <= 0.1 eV	"
        print("WF for this step is: ", WF - v_ * WF_decay, " eV")
        i_ = dIdV(v_, WF - v_ * WF_decay, eta, eig, R, Rat, coes, orbs=orbs, s=s) # 这里功函数位置输入的是已经减去偏压矫正的功函数
        dIdVs = np.array([i_]) if v_ == Vmin else np.append(dIdVs, np.array([i_]), axis=0) # dIdVs是一列不同偏压的didv
        if -0.005 < v_ < 0.005:
            v0 = ii
        ii += 1
    print("dIdVs calculated, voltage 0 has number %d (python logic)" % (v0))
    assert (v0 != -1), "no zero voltage in the scan"
    ii = 0
    print("Now integrating STM current")
    for v_ in np.arange(Vmin, Vmax + 0.001, dV):
        print("Sample bias Voltage:", v_)
        cur = dIdVs[v0] # 0偏压处的didv
        if (v_ < -0.005):
            for i in np.arange(ii, v0, 1): # 第0个didv加到 0偏压对应的didv之前
                cur += dIdVs[int(i)]
        if (v_ > 0.005):
            for i in np.arange(v0 + 1, ii + 0.001, 1): # 0偏压对应的didv之后 加到最后一个
                cur += dIdVs[int(i)]
        cur *= abs(0.001) * G2Amp if -0.005 < v_ < 0.005 else abs(v_) * G2Amp
        STMs = np.array([cur]) if v_ == Vmin else np.append(STMs, np.array([cur]), axis=0)
        del cur
        ii += 1
    print("All dI/dV steps done, current rescaled into Amperes")
    return STMs, dIdVs


def before_C(eig, R, Rat, coes, orb_t):
    NoAt = len(Rat)
    NoOrb = len(eig)
    sh = R.shape
    cur_1d = np.zeros((sh[0] * sh[1] * sh[2]))
    Npoints = sh[0] * sh[1] * sh[2]
    assert (NoOrb == len(coes)), "Different eigennumbers, than basis"
    if (len(coes) != 0):
        assert (NoOrb == len(coes) * len(coes[0]) / (orb_t * NoAt)), "Different eigennumbers, than basis"
    print("We're going to C++")
    return NoAt, NoOrb, Npoints, cur_1d, sh


# ==============================
# ============================== interface to C++ core
# ==============================

cpp_name = 'ProbeSTM_spd'
make_name = 'MSTM' if sys.platform == 'darwin' else 'STM'

try:
    ncpu = int(os.environ['OMP_NUM_THREADS'])
except:
    ncpu = 1
    print("DEBUG: OMP_NUM_THREADS not defined - serial calculations")

make_name_end = 'PAR' if ncpu > 1.01 else ''
del ncpu
make_name += make_name_end
print("DEBUG: make_name", make_name)
cpp_utils.make(make_name)
lib = ctypes.CDLL(cpp_utils.CPP_PATH + "/" + cpp_name + cpp_utils.lib_ext)

array1d = np.ctypeslib.ndpointer(dtype=np.double, ndim=1, flags='CONTIGUOUS')
array2d = np.ctypeslib.ndpointer(dtype=np.double, ndim=2, flags='CONTIGUOUS')
array4d = np.ctypeslib.ndpointer(dtype=np.double, ndim=4, flags='CONTIGUOUS')

lib.proc_dIdVspdspd.argtypes = [c_int, c_int, c_int, c_int, c_double, c_double, c_double, array1d, array4d, array2d, array2d, array1d, array1d]
lib.proc_dIdVspdspd.restype = None


def dIdV_sp_sp(V, WF, eta, eig, R, Rat, coes, tip_coes, orb_t):
    print("Entering the dI/dV ( sp(d)-sp(d) ) procedure")
    NoAt, NoOrb, Npoints, cur_1d, sh = before_C(eig, R, Rat, coes, orb_t)
    lib.proc_dIdVspdspd(orb_t, NoAt, NoOrb, Npoints, V, WF, eta, eig, R.copy(), Rat, coes, tip_coes, cur_1d)
    print("We're back in Python")
    return cur_1d.reshape((sh[0], sh[1], sh[2])).copy()


############## END OF LIBRARY ##################################
