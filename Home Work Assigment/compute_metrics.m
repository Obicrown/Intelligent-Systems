function stats = compute_metrics(yTrue,yPred)
% Internal classes 1..12; macro-F1 averages ONLY true-supported classes.
yTrue=yTrue(:); yPred=yPred(:);
assert(~isempty(yTrue)&&numel(yTrue)==numel(yPred)&&all(ismember([yTrue;yPred],1:12)));
C=accumarray([yTrue yPred],1,[12 12]); tp=diag(C); r=sum(C,2); c=sum(C,1)';
F=zeros(12,1); P=F; R=F; ok=(r+c)>0; F(ok)=2*tp(ok)./(r(ok)+c(ok));
ok=c>0;P(ok)=tp(ok)./c(ok);ok=r>0;R(ok)=tp(ok)./r(ok);
stats=struct('accuracy',sum(tp)/sum(C,'all'),'macroF1',mean(F(r>0)), ...
    'classes',[1 2 3 4 5 6 7 12 13 16 17 24], ...
    'perClassF1',F,'precision',P,'recall',R,'support',r,'confusion',C);
end
