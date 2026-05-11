
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <omp.h>
#include "Vec3.cpp"
#include "MatOrb.cpp"

// ================== sqrt(G) - single mol. orb. (sp[d]) vs. s-tip over atoms
 template < double FUNC(double* coe, double rev_rr, const Vec3d& dR) >
 double Gatomsp(int NoAt, int const_orb, Vec3d * dr, double* rev_rr, double* radial,  double* coes){
 double f = 0.0;
  for(int iat=0; iat<NoAt; iat++){
	f += radial[iat]*FUNC( coes+(const_orb*iat), rev_rr[iat], dr[iat] );
	}
 return f;
 }

 // ================== single point dI/dV calculation sp(d) - s-tip
 template < double FUNC(double* coe, double rev_rr, const Vec3d& dR) >
 double dIdVspsp_vec( const Vec3d& r, int NoAt, int NoOrb, int const_orb, double V, double eta,double* eig, Vec3d * Ratin, double* coesin){
 double f = 0.0;
 Vec3d dr[NoAt];
 double radial[NoAt];
 double rev_rr[NoAt];
 for(int iat=0; iat<NoAt; iat++){
	Vec3d dri;
	dri.set_sub( r, Ratin[iat] );
	dri.mul(aB);
	dr[iat]= dri;
	double rri = dri.norm();
	radial[iat] = exp(-(rri*decay));  // decay来源于set_globals(WF)
	rev_rr[iat] = 1/rri;
	}
 for (int i=0; i<NoOrb; i++){
	f += Lor(V,eig[i],eta)*sqr( Gatomsp<FUNC>(NoAt,const_orb,dr,rev_rr,radial, coesin+(i*NoAt*const_orb) ) );
	}
 f *= Go*Norm;
 return f;
 }

// =====================================================
// ==========   Export these functions ( to Python )
// ========================================================

extern "C"{

 void proc_dIdVspdspd( int const_orb, int NoAt, int NoOrb, int Npoints, double V, double WF, double eta, double* eig, double* R_, double* Rat_, double* coesin, double* tip_coes, double* cur){
	set_globals(WF);
	Vec3d * R = ( Vec3d * ) R_;
	Vec3d * Ratin = (Vec3d *) Rat_;
	if (tip_coes[0] > 0) {
		if ( const_orb == 4 ) {
			printf("calculating s orb. on a tip sp\n");
			#pragma omp parallel for
			for (int s=0; s<Npoints; s++){
			 cur[s] += tip_coes[0]*dIdVspsp_vec<ssp>( R[s], NoAt, NoOrb, const_orb, V, eta, eig, Ratin, coesin);
			}
		} else if ( const_orb == 9 ) {
			printf("calculating s orb. on a tip spd\n");
			#pragma omp parallel for
			for (int s=0; s<Npoints; s++){
			 cur[s] += tip_coes[0]*dIdVspsp_vec<sspd>( R[s], NoAt, NoOrb, const_orb, V, eta, eig, Ratin, coesin);
			}
		}
	}
 }

}
