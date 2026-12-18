function [F,G,info] = build_windows_and_features(x,y,t,s,classes)
% Split the original stream BEFORE removing activity 0. No window or
% interpolation crosses a label, transition or timestamp discontinuity.
edge=[1;find(diff(y)~=0 | diff(t)<=0 | diff(t)>.020001)+1;numel(y)+1];
F=allocate(max(0,ceil(numel(y)/128))); G=allocate(max(0,ceil(numel(y)/256)));
nf=0; ng=0; info=struct('candidates',0,'rejected',0);
for b=1:numel(edge)-1
    p=edge(b); e=edge(b+1)-1; c=find(classes==y(p),1);
    if isempty(c),continue;end
    n=e-p+1; nw=max(0,1+floor((n-256)/128)); info.candidates=info.candidates+nw;
    if nw==0,continue;end
    z=x(p:e,:); valid=isfinite(z);
    if any(~any(valid,1)),info.rejected=info.rejected+nw;continue;end
    q=(1:n)';
    for j=1:size(z,2)
        ok=find(valid(:,j)); bad=find(~valid(:,j));
        if isempty(bad),continue;end
        if numel(ok)==1,z(bad,j)=z(ok,j);else
            qi=min(max(q(bad),ok(1)),ok(end));
            z(bad,j)=interp1(ok,z(ok,j),qi,'linear');
        end
    end
    assert(all(isfinite(z),'all'));
    for w=1:128:n-255
        idx=p+w-1:p+w+254; assert(all(y(idx)==classes(c)));
        nf=nf+1; F=put(F,nf,z(w:w+255,:),c,s,idx(1),p);
    end
    for w=1:256:n-511
        idx=p+w-1:p+w+510; assert(all(y(idx)==classes(c)));
        ng=ng+1; G=put(G,ng,z(w:w+511,:),c,s,idx(1),p);
    end
end
F=trim(F,nf); G=trim(G,ng);
end
function f=allocate(n)
f=struct('X',zeros(n,240),'y',zeros(n,1),'s',zeros(n,1),'start',zeros(n,1),'block',zeros(n,1));
end
function f=put(f,i,z,c,s,st,b)
% MATLAB-compatible Hazen quantiles: ranks n*p+0.5. Both window sizes
% are divisible by 4, so the quartiles are averages of two sorted values.
a=sort(z,1); n=size(z,1); lo=(a(n/4,:)+a(n/4+1,:))/2;
hi=(a(3*n/4,:)+a(3*n/4+1,:))/2;
f.X(i,:)=[mean(z,1),std(z,0,1),sqrt(mean(z.^2,1)),hi-lo,a(1,:),a(end,:)];
f.y(i)=c;f.s(i)=s;f.start(i)=st;f.block(i)=b;
end
function f=trim(f,n)
for name=fieldnames(f)',key=name{1};f.(key)=f.(key)(1:n,:);end
end
