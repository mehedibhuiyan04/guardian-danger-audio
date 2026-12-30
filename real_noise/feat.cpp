// feat out.bin list.txt : each file raw s16le 16k mono; writes 40 doubles per file (NaN if crash)
#include <cstdio>
#include <vector>
#include <string>
#include <cmath>
#include <unistd.h>
#include <sys/wait.h>
#include "extractDangerFeatures.h"
#include "extractDangerFeatures_initialize.h"
#include "extractDangerFeatures_emxAPI.h"
int main(int c,char**v){extractDangerFeatures_initialize();FILE*o=fopen(v[1],"wb"),*f=fopen(v[2],"rb");
 std::vector<std::vector<float>>X;int n;while(fread(&n,4,1,f)==1){std::vector<float>x(n);if(fread(x.data(),4,n,f)!=(size_t)n)return 2;X.push_back(x);}
 size_t i=0;while(i<X.size()){int fd[2];pipe(fd);pid_t p=fork();if(!p){for(size_t k=i;k<X.size();k++){std::vector<double>d(X[k].begin(),X[k].end());double q[40];emxArray_real_T*e=emxCreateWrapper_real_T(d.data(),(int)d.size(),1);extractDangerFeatures(e,16000.0,q);emxDestroyArray_real_T(e);write(fd[1],q,320);}_exit(0);}
 close(fd[1]);double q[40];size_t g=0;ssize_t r;while(true){g=0;while(g<320&&(r=read(fd[0],(char*)q+g,320-g))>0)g+=r;if(g<320)break;fwrite(q,320,1,o);i++;}close(fd[0]);int st;waitpid(p,&st,0);if(i<X.size()){for(double&z:q)z=NAN;fwrite(q,320,1,o);i++;}}
 fclose(o);}
