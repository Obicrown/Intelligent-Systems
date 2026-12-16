% PAMAP2 experiment: run after extracting Protocol folder
clear; clc; rng(42);
folder = 'PAMAP2_Dataset/Protocol';
classes = [1 2 3 4 5 6 7 12 13 16 17 24];
X=[]; Z=[]; Y=[]; S=[];
for s=101:109
 A=readmatrix(fullfile(folder,sprintf('subject%d.dat',s)), 'FileType','text');
 assert(size(A,2)==54);
 cols=[5:7 11:13 22:24 28:30 39:41 45:47];
 B=A(:,cols); L=A(:,2); t=A(:,1);
 fprintf('Subject %d: %d rows, missing fraction %.4f\n',s,size(A,1),mean(~isfinite(B(:))));
 for i=1:512:size(A,1)-511
  j=i:i+511; b=B(j,:);
  if ~ismember(L(i),classes)||any(L(j)~=L(i))||any(diff(t(j))<=0)||any(diff(t(j))>0.02)||any(~isfinite(b(:))), continue; end
  f=[mean(b),std(b),sqrt(mean(b.^2))];
  m=sqrt(b(:,1:3:end).^2+b(:,2:3:end).^2+b(:,3:3:end).^2);
  X(end+1,:)=f; Z(end+1,:)=[f,mean(m),std(m),sqrt(mean(m.^2))];
  Y(end+1,1)=L(i); S(end+1,1)=s;
 end
end
assert(all(isfinite(Z(:))));
tr=ismember(S,101:105); va=ismember(S,106:107); te=ismember(S,108:109);
assert(all(ismember(classes,unique(Y(tr))))); assert(any(va)&&any(te));
assert(isempty(intersect(S(tr),S(te))));
disp(array2table(accumarray([S-100, arrayfun(@(v)find(classes==v,1),Y)],1,[9 12])));
F={X,X,Z}; names={'KNN','SVM','SVM magnitude'}; pred=zeros(sum(te),3);
for k=1:3
 D=F{k}; best=-inf; chosen=0;
 if k==1, grid=[3 5 11 21]; else, grid=[0.1 1 10 100]; end
 for h=grid
  M=trainmodel(D(tr,:),Y(tr),k,h);
  p=predict(M,D(va,:)); [~,f]=metrics(Y(va),p,classes);
  fprintf('%s h=%g validation F1=%.4f\n',names{k},h,f);
  if f>best, best=f; chosen=h; end
 end
 M=trainmodel(D(tr|va,:),Y(tr|va),k,chosen);
 pred(:,k)=predict(M,D(te,:));
end
for k=1:3
 [a,f,C]=metrics(Y(te),pred(:,k),classes);
 fprintf('%s test accuracy %.4f macro F1 %.4f\n',names{k},a,f);
 figure; confusionchart(C,string(classes)); title(names{k});
 for s=108:109
  ix=S(te)==s; [a,f]=metrics(Y(te),pred(ix,k),classes);
  fprintf('Subject %d: accuracy %.4f F1 %.4f\n',s,a,f);
 end
end
save('results.mat','pred','Y','S','te','classes');
function M=trainmodel(X,Y,k,h)
 if k==1
  M=fitcknn(X,Y,'NumNeighbors',h,'Standardize',true);
 else
  T=templateSVM('KernelFunction','gaussian','KernelScale','auto','BoxConstraint',h,'Standardize',true);
  M=fitcecoc(X,Y,'Learners',T,'Coding','onevsone');
 end
end
function [a,f,C]=metrics(y,p,classes)
 C=confusionmat(y,p,'Order',classes); a=trace(C)/sum(C(:));
 d=diag(C); den=sum(C,1)'+sum(C,2); present=sum(C,2)>0;
 f=mean(2*d(present)./den(present));
end
