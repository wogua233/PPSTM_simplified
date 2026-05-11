#!/usr/bin/python

import numpy as np
import os

# ==============================

bohrRadius2angstroem = 0.5291772109217

# ==============  String / File IO utils

def readUpTo( filein, keyword ):
        i = 0
        linelist = []
        while True :
                line = filein.readline()
                linelist.append(line)
                i=i+1
                if      ((not line) or (keyword in line)): break;
        return i,linelist

def readmat(filein, n):
        temp = []
        for i in range(n):
                temp.append( [ float(iii) for iii in filein.readline().split() ] )
        return np.array(temp)

def writeArr(f, arr):
    f.write(" ".join(str(x) for x in arr) + "\n")

def writeArr2D(f, arr):
    for vec in arr:
        writeArr(f,vec)

# =================== XSF

XSF_HEAD_DEFAULT = headScan='''
ATOMS
 1   0.0   0.0   0.0

BEGIN_BLOCK_DATAGRID_3D
   some_datagrid
   BEGIN_DATAGRID_3D_whatever
'''

def saveXSF(fname, data, lvec, head=XSF_HEAD_DEFAULT ):
    fileout = open(fname, 'w')
    for line in head:
        fileout.write(line)
    nDim = np.shape(data)
    writeArr (fileout, (nDim[2]+1,nDim[1]+1,nDim[0]+1) )
    writeArr2D(fileout,lvec)
    data2 = np.zeros(np.array(nDim)+1);   # These crazy 3 lines are here since the first and the last cube
    data2[:-1,:-1,:-1] = data;  # in XSF in every direction is the same
    data2[-1,:,:]=data2[0,:,:];data2[:,-1,:]=data2[:,0,:];data2[:,:,-1]=data2[:,:,0];
    for r in data2.flat:
        fileout.write( "%10.5e\n" % r )
    fileout.write ("   END_DATAGRID_3D\n")
    fileout.write ("END_BLOCK_DATAGRID_3D\n")

#================ WSxM output

def saveWSxM_2D(name_file, data, Xs, Ys):
    tmp_data=data.flatten()
    out_data=np.zeros((len(tmp_data),3))
    out_data[:,0]=Xs.flatten()
    out_data[:,1]=Ys.flatten()
    out_data[:,2]=tmp_data    #.copy()
    f=open(name_file,'w')
    print("WSxM file copyright Nanotec Electronica", file=f)
    print("WSxM ASCII XYZ file", file=f)
    print("X[A]  Y[A]  df[Hz]", file=f)
    print("", file=f)
    np.savetxt(f, out_data)
    f.close()

def saveWSxM_3D( prefix, data, extent, slices=None ):
    nDim=np.shape(data)
    if slices is None:
        slices=list(range( nDim[0]))
    xs=np.linspace( extent[0], extent[1], int(nDim[2]) )
    ys=np.linspace( extent[2], extent[3], int(nDim[1]) )
    Xs, Ys = np.meshgrid(xs,ys)
    for i in slices:
        print("slice no: ", i)
        fname = prefix+'_%03d.xyz' %i
        saveWSxM_2D(fname, data[i], Xs, Ys)

#================ Npy

def saveNpy(fname, data, lvec ):
    np.save(fname+'.npy', data)
    np.save(fname+'_vec.npy',lvec)

def loadNpy(fname):
    data = np.load(fname+'.npy')
    lvec = np.load(fname+'_vec.npy')
    return data.copy(), lvec;    #necessary for being 'C_CONTIGUOS'

# =============== Vector Field

def packVecGrid( Fx, Fy, Fz, FF = None ):
    if FF is None:
        nDim = np.shape( Fx )
        FF = np.zeros( (nDim[0],nDim[1],nDim[2],3) )
    FF[:,:,:,0]=Fx;     FF[:,:,:,1]=Fy;    FF[:,:,:,2]=Fz
    return FF

def unpackVecGrid( FF ):
    return FF[:,:,:,0].copy(), FF[:,:,:,1].copy(), FF[:,:,:,2].copy()

def loadVecFieldNpy( fname, FF = None ):
    Fx = np.load(fname+'_x.npy' )
    Fy = np.load(fname+'_y.npy' )
    Fz = np.load(fname+'_z.npy' )
    lvec = np.load(fname+'_vec.npy' )
    FF = packVecGrid( Fx, Fy, Fz, FF )
    del Fx,Fy,Fz
    return FF, lvec

def saveVecFieldXsf( fname, FF, lvec, head = XSF_HEAD_DEFAULT ):
    saveXSF(fname+'_x.xsf', FF[:,:,:,0], lvec, head )
    saveXSF(fname+'_y.xsf', FF[:,:,:,1], lvec, head )
    saveXSF(fname+'_z.xsf', FF[:,:,:,2], lvec, head )

def saveVecFieldNpy( fname, FF, lvec ):
    np.save(fname+'_x.npy', FF[:,:,:,0] )
    np.save(fname+'_y.npy', FF[:,:,:,1] )
    np.save(fname+'_z.npy', FF[:,:,:,2] )
    np.save(fname+'_vec.npy', lvec )

def limit_vec_field( FF, Fmax=100.0 ):
    '''
    remove too large values; preserves direction of vectors
    '''
    FR   = np.sqrt( FF[:,:,:,0]**2  +  FF[:,:,:,1]**2  + FF[:,:,:,2]**2 ).flat
    mask = ( FR > Fmax )
    FF[:,:,:,0].flat[mask] *= Fmax/FR[mask]
    FF[:,:,:,1].flat[mask] *= Fmax/FR[mask]
    FF[:,:,:,2].flat[mask] *= Fmax/FR[mask]

def save_vec_field(fname, data, lvec, data_format="xsf", xsfHead = XSF_HEAD_DEFAULT ):
    '''
    Saving scalar fields into xsf, or npy
    '''
    if (data_format=="xsf"):
        saveVecFieldXsf(fname, data, lvec, head=xsfHead)
    elif (data_format=="npy"):
        saveVecFieldNpy(fname, data, lvec)
    else:
        print("I cannot save this format!")


# =============== Scalar Fields

def save_scal_field(fname, data, lvec, data_format="xsf", xsfHead = XSF_HEAD_DEFAULT ):
    '''
    Saving scalar fields into xsf, or npy
    '''
    if (data_format=="xsf"):
        saveXSF(fname+".xsf", data, lvec, head=xsfHead)
    elif (data_format=="npy"):
        saveNpy(fname, data, lvec)
    else:
        print("I cannot save this format!")


# =============== Other Utils

def multArray( F, nx=2,ny=2 ):
    '''
    multiply data array "F" along second two axis (:, :*nx, :*ny )
    it is usefull to visualization of images computed in periodic supercell ( PBC )
    '''
    nF = np.shape(F)
    print("nF: ",nF)
    F_ = np.zeros( (nF[0],nF[1]*ny,nF[2]*nx) )
    for iy in range(ny):
        for ix in range(nx):
            F_[:, iy*nF[1]:(iy+1)*nF[1], ix*nF[2]:(ix+1)*nF[2]  ] = F
    return F_
