#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void render(int w,int h,int count,float *v,int *f,float *z,unsigned char *img,unsigned char *id,int label){
 for(int t=0;t<count;t++,f+=3){
 float *a=v+6*f[0],*b=v+6*f[1],*c=v+6*f[2];
 float x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],q=c[1]-a[1],det=x*q-y*u;
 if(abs(det)<1e-7)continue;
 int i0=max(0,int(floor(min({a[0],b[0],c[0]})))),i1=min(w-1,int(ceil(max({a[0],b[0],c[0]}))));
 int j0=max(0,int(floor(min({a[1],b[1],c[1]})))),j1=min(h-1,int(ceil(max({a[1],b[1],c[1]}))));
 for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
 float dx=i-a[0],dy=j-a[1],s=(dx*q-dy*u)/det,r=(dy*x-dx*y)/det,o=1-s-r;
 if(min({s,r,o})< -1e-5)continue;
 float d=o*a[2]+s*b[2]+r*c[2];int k=j*w+i;if(d>=z[k])continue;
 z[k]=d;id[k]=label;
 for(int l=0;l<3;l++)img[3*k+l]=clamp(o*a[3+l]+s*b[3+l]+r*c[3+l],0.f,255.f);
 }}}
