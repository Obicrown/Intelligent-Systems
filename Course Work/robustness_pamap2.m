%% Development-only sensitivity to random window splitting
clear; clc; close all;
[f,p]=uigetfile('*.mat','Select development.mat'); if isequal(f,0),return;end
D=load(fullfile(p,f)); y=double(D.Y(:)); s=double(D.Subject(:)); c=double(D.classes(:));
assert(all(ismember(s,[101 102 103 104 106 107])));
assert(all(isfinite(D.X72(:))));
out=fullfile(p,'Robustness_Results'); if ~exist(out,'dir'),mkdir(out);end
names=["KNN","SVM","Enhanced SVM"]; seeds=[42 101 202]; R=table();
for seed=seeds
 rng(seed,'twister'); tr=false(size(y)); va=tr;
 % Match the grouped validation class counts exactly.
 for k=c'
  ix=find(y==k); ix=ix(randperm(numel(ix))); n=sum(y==k & s==102);
  va(ix(1:n))=true; tr(ix(n+1:end))=true;
 end
 for protocol=1:2
  if protocol==1, a=s~=102; b=s==102; label="Subject split"; else,a=tr;b=va;label="Random window split";end
  % Count validation windows sharing raw samples with a training window.
  starts=double(D.StartRow(:)); ends=double(D.EndRow(:)); overlap=false(size(y));
  for j=find(b)'
   overlap(j)=any(a & s==s(j) & starts<=ends(j) & ends>=starts(j));
  end
  for m=1:3
   X=D.X54; if m==3,X=D.X72;end
   mu=mean(X(a,:),1); sd=std(X(a,:),0,1); sd(sd==0)=1;
   A=(X(a,:)-mu)./sd; B=(X(b,:)-mu)./sd;
   if m==1
    mdl=fitcknn(A,y(a),'NumNeighbors',25,'DistanceWeight','equal','Distance','euclidean');
   else
    C=1; if m==3,C=10;end
    t=templateSVM('KernelFunction','gaussian','BoxConstraint',C,'KernelScale',2*sqrt(size(A,2)),'Standardize',false);
    mdl=fitcecoc(A,y(a),'Learners',t,'Coding','onevsone','ClassNames',c);
   end
   pred=predict(mdl,B); M=confusionmat(y(b),pred,'Order',c); tp=diag(M);
   acc=sum(tp)/sum(M(:)); mf=mean(2*tp./max(sum(M,2)+sum(M,1)',1));
   R=[R;table(seed,label,names(m),sum(a),sum(b),sum(overlap),sum(overlap)/sum(b),acc,mf,'VariableNames',{'Seed','Protocol','Model','TrainWindows','ValidationWindows','OverlappingWindows','OverlapFraction','Accuracy','MacroF1'})];
  end
 end
end
writetable(R,fullfile(out,'split_comparison.csv')); disp(R);
% The grouped split is identical for all seeds; plot it once.
G=zeros(3,2); for m=1:3
 G(m,1)=mean(R.MacroF1(R.Model==names(m)&R.Protocol=="Subject split"));
 G(m,2)=mean(R.MacroF1(R.Model==names(m)&R.Protocol=="Random window split"));
end
fig=figure('Color','w');bar(100*G);xticklabels(names);ylabel('Macro F1 (%)');ylim([0 100]);legend('Subject split','Random window split','Location','southoutside');title('Development-only split sensitivity');exportgraphics(fig,fullfile(out,'split_comparison.png'));
