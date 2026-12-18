#include <cmath>
#include <algorithm>
using namespace std;
// Scanline parity plus boundary samples. Grid density determined by larger object.
extern "C" void solid(float* p,int* f,int nf,unsigned char* dst,int n,int m,int l){
 for(int k=0;k<nf;++k,f+=3){
  float *a=p+3*f[0], *b=p+3*f[1], *c=p+3*f[2];
  float x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1],det=x*v-y*u;
  if(abs(det)<1e-9)continue;
  for(int i=max(0,(int)ceil(min({a[0],b[0],c[0]})));i<=min(n-1,(int)max({a[0],b[0],c[0]}));++i)
   for(int j=max(0,(int)ceil(min({a[1],b[1],c[1]})));j<=min(m-1,(int)max({a[1],b[1],c[1]}));++j){
    float s=((i-a[0])*v-(j-a[1])*u)/det,t=((j-a[1])*x-(i-a[0])*y)/det;
    if(min({s,t,1-s-t})<0)continue;
    int z=clamp((int)ceil(a[2]*(1-s-t)+s*b[2]+t*c[2]),0,l-1);
    dst[(i*m+j)*l+z]^=1;
   }
 }
 for(int i=0;i<n*m;i++){
  unsigned char q=0;
  for(int j=0;j<l;j++) {q^=dst[i*l+j];dst[i*l+j]=q;}
 }
 for(int k=0;k<nf;k++){
  int* t=f-3*(k+1);
  float* a=p+3*t[0];float* b=p+3*t[1];float* c=p+3*t[2];
  for(int s=0;s<4;s++){
   float x[3];for(int d=0;d<3;d++) x[d]=s==0?a[d]:s==1?(a[d]+b[d])/2:s==2?(a[d]+c[d])/2:(a[d]+b[d]+c[d])/3;
   int i=round(x[0]),j=round(x[1]),h=round(x[2]);
   if(i>=0&&i<n&&j>=0&&j<m&&h>=0&&h<l)dst[(i*m+j)*l+h]=1;
  }
 }
}
