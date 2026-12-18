function [a,b,mu,sigma] = scale_fold(X,tr,te)
% Indices must refer to the training and query rows; no global scaling.
mu=mean(X(tr,:),1); sigma=std(X(tr,:),0,1); sigma(sigma<1e-12)=1;
a=(X(tr,:)-mu)./sigma; b=(X(te,:)-mu)./sigma;
assert(max(abs(mean(a,1)))<1e-9);
assert(all(abs(std(a(:,sigma~=1),0,1)-1)<1e-8));
end
