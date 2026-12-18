#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void paint(int w,int h,int count,const float *v,const int *f,float *z,unsigned char *img,const float *data,const unsigned char *frames){
 for(int t=0;t<count;++t,f+=3,data+=10){
 const float *a=v+7*f[0],*b=v+7*f[1],*c=v+7*f[2];
 float x=b[0]-a[0],y=b[1]-a[1],u=c[0]-a[0],q=c[1]-a[1],det=x*q-y*u;
 if(abs(det)<1e-7f)continue;
 int i0=max(0,int(ceil(min({a[0],b[0],c[0]})-.0001f))),i1=min(w-1,int(floor(max({a[0],b[0],c[0]})+.0001f)));
 int j0=max(0,int(ceil(min({a[1],b[1],c[1]})-.0001f))),j1=min(h-1,int(floor(max({a[1],b[1],c[1]})+.0001f)));
 const unsigned char* tex=frames+int(data[0])*640*480*3;
 const float *A=data+1,*B=data+4,*C=data+7;
 float inv=1.f/det;
 for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
   float dx=i-a[0],dy=j-a[1],s=(dx*q-dy*u)*inv,r=(dy*x-dx*y)*inv,o=1-s-r;
   if(min({s,r,o})< -1e-5)continue;
   float d=o*a[2]+s*b[2]+r*c[2];int k=j*w+i;if(d>=z[k])continue;
   z[k]=d;
   float light=o*a[6]+s*b[6]+r*c[6];
   float m=o*A[2]+s*B[2]+r*C[2];
   float xp=clamp(o*A[0]+s*B[0]+r*C[0],0.f,638.999f);
   float yp=clamp(o*A[1]+s*B[1]+r*C[1],0.f,478.999f);
   const unsigned char *pixel=tex+3*(int(yp)*640+int(xp));
   float fx=xp-int(xp),fy=yp-int(yp);
   for(int l=0;l<3;l++){
    float learned=o*a[3+l]+s*b[3+l]+r*c[3+l];
    float observed=(1.f-fy)*((1.f-fx)*pixel[l]+fx*pixel[l+3])+fy*((1.f-fx)*pixel[l+1920]+fx*pixel[l+1923]);
    img[3*k+l]=clamp((learned+m*(observed-learned))*light+.5f,0.f,255.f);
   }
 }}}
extern "C" void shade(int w,int h,float *z,unsigned char *img){
 int x[12]={3,0,-3,0,7,-7,-7,7,19,0,-19,0};
 int y[12]={0,3,0,-3,7,7,-7,-7,0,19,0,-19};
 for(int j=0;j<h;++j)for(int i=0;i<w;++i){
   int k=i+j*w;
   float d=z[k];if(!std::isfinite(d))continue;
   float occ=0;
   for(int a=0;a<12;++a){
    int px=i+x[a],py=j+y[a];if(px<0||px>=w||py<0||py>=h)continue;
    float dz=d-z[px+py*w];float radius=a<4?3.f:(a<8?10.f:19.f);
    if(dz>radius*.46f&&dz<radius*5.f)occ+=min(1.f,(dz/radius-.46f))*(1.f-.19f*dz/radius);
   }
   float attenuation=1.f-min(.26f,occ*.052f);
   for(int c=0;c<3;++c)img[3*k+c]=int(img[3*k+c]*attenuation+.5f);
 }}
