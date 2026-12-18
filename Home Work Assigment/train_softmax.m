function [W,info] = train_softmax(X,y,lambda,seed)
% Base MATLAB multinomial softmax with L2 penalty and L-BFGS memory 10.
% The bias (last row) is not regularized. No Optimization Toolbox needed.
rng(seed,'twister'); A=[X ones(size(X,1),1)]; n=size(A,1); p=size(A,2);
Y=zeros(n,12); Y(sub2ind([n 12],(1:n)',y(:)))=1;
w=.001*randn(p*12,1); [f,g,ce]=objective(w,A,Y,lambda); initial=f;
S=zeros(numel(w),0); V=S; rho=[]; maxiter=200; converged=false;
for iter=1:maxiter
    if norm(g,inf)<1e-5,converged=true;break;end
    q=g; h=numel(rho); alpha=zeros(h,1);
    for i=h:-1:1,alpha(i)=rho(i)*(S(:,i)'*q);q=q-alpha(i)*V(:,i);end
    gamma=1;if h>0,gamma=(S(:,h)'*V(:,h))/(V(:,h)'*V(:,h));end
    r=gamma*q;
    for i=1:h,beta=rho(i)*(V(:,i)'*r);r=r+S(:,i)*(alpha(i)-beta);end
    direction=-r; slope=g'*direction;
    if ~isfinite(slope)||slope>=0,direction=-g;slope=-g'*g;S=S(:,[]);V=V(:,[]);rho=[];end
    eta=1; accepted=false;
    for ls=1:35
        next=w+eta*direction;[fn,gn,cen]=objective(next,A,Y,lambda);
        if isfinite(fn)&&fn<=f+1e-4*eta*slope,accepted=true;break;end
        eta=eta/2;
    end
    if ~accepted,break;end
    sv=next-w; yv=gn-g; curv=sv'*yv;
    if curv>1e-12*norm(sv)*norm(yv)
        S(:,end+1)=sv;V(:,end+1)=yv;rho(end+1)=1/curv;
        if numel(rho)>10,S(:,1)=[];V(:,1)=[];rho(1)=[];end
    end
    rel=abs(f-fn)/max([1 abs(f) abs(fn)]);w=next;f=fn;g=gn;ce=cen;
    if rel<1e-9,converged=true;break;end
end
W=reshape(w,p,12);assert(all(isfinite(W),'all')&&f<=initial+1e-10);
info=struct('crossEntropy',ce,'initialObjective',initial,'objective',f, ...
    'iterations',iter,'converged',converged,'gradientInf',norm(g,inf));
end
function [f,g,ce]=objective(v,A,Y,lambda)
W=reshape(v,size(A,2),12); Z=A*W; Z=Z-max(Z,[],2);
logP=Z-log(sum(exp(Z),2)); n=size(A,1);
ce=-sum(Y.*logP,'all')/n; f=ce+lambda/2*sum(W(1:end-1,:).^2,'all');
G=A'*(exp(logP)-Y)/n;G(1:end-1,:)=G(1:end-1,:)+lambda*W(1:end-1,:);g=G(:);
end
