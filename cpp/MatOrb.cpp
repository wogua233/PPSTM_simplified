
#ifndef MatOrb_h
#define MatOrb_h

// ================= CONSTANTS

const double Go = 39.47841760435743; //(2*pi)^2
const double eV = 0.036749034;
const double aB = 1.889725989;
const double rev_dpi = 0.1591549431; // 1/(2 Pi)
const double four_pi = 12.566371;    // pi*4
const double N_p = 1.7320508;        // Sqrt(3)
const double N_d = 3.8729833;        // Sqrt(15)
const double N_d2 = 1.1180300;       // Sqrt(5)*0.5
const double I_3 = 0.3333333;        // 1/3

// ================= GLOBAL VARIABLES

static double decay = 1;
static double Norm = 1;

// ================= OTHER FUNCTIONS

 void set_globals(double WF_){
 decay = sqrt( abs(WF_+WF_)*eV);
 Norm = four_pi*decay;
 }

// ================= INNER FUNCTIONS

 inline double sqr(double x){
 return x*x;
 }

 inline double trr(double x){
 return x*x*x;
 }

 inline double qur(double x){
 return x*x*x*x;
 }

 inline double Lor(double V, double eig, double eta){
 double f = rev_dpi*eta/((V-eig)*(V-eig)+(0.25*eta*eta));
 return f;
 }

// ================= orbital conductances (for s tip only)

 inline double ssp(double* coe, double rev_rr, const Vec3d& dR){
 double f = coe[0];
 f += coe[1]*dR.y*rev_rr*N_p;
 f += coe[2]*dR.z*rev_rr*N_p;
 f += coe[3]*dR.x*rev_rr*N_p;
 return f;
 }

 inline double sspd(double* coe, double rev_rr, const Vec3d& dR){
 double f = coe[0];
 f += coe[1]*dR.y*rev_rr*N_p;
 f += coe[2]*dR.z*rev_rr*N_p;
 f += coe[3]*dR.x*rev_rr*N_p;
 f += coe[4]*dR.x*dR.y*sqr(rev_rr)*N_d;
 f += coe[5]*dR.y*dR.z*sqr(rev_rr)*N_d;
 f += coe[6]*( 3*sqr(dR.z)*sqr(rev_rr) - 1 )*N_d2;
 f += coe[7]*dR.x*dR.z*sqr(rev_rr)*N_d;
 f += coe[8]*0.5*sqr(rev_rr)*( sqr(dR.x) - sqr(dR.y) )*N_d;
 return f;
 }

//end

#endif
