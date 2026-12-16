%% PAMAP2 - development-only model selection
clear; clc; close all; rng(42,'twister');
[file,folder]=uigetfile('*.mat','Select development.mat');
if isequal(file,0), return; end
D=load(fullfile(folder,file));
y=double(D.Y(:)); s=double(D.Subject(:)); classes=double(D.classes(:));
tr=ismember(s,[101 103 104 106 107]); va=s==102;
assert(all(tr|va) && ~any(tr&va));
assert(isequal(unique(y(tr)),classes) && isequal(unique(y(va)),classes));
assert(size(D.X54,2)==54 && size(D.X72,2)==72);
assert(isequal(D.X54,D.X72(:,1:54)) && all(isfinite(D.X72(:))));
assert(all(double(D.EndRow)-double(D.StartRow)+1==500));
out=fullfile(folder,'Model_Results'); if ~exist(out,'dir'), mkdir(out); end
names={'KNN','SVM','Enhanced SVM'}; models=cell(3,1); scaling=cell(3,1);
logs=table(); summary=table();
for m=1:3
    X=D.X54; if m==3, X=D.X72; end
    mu=mean(X(tr,:),1); sd=std(X(tr,:),0,1); sd(sd==0)=1;
    A=(X(tr,:)-mu)./sd; B=(X(va,:)-mu)./sd;
    if m==1
        [k,w]=ndgrid([1 3 5 9 15 25],[1 2]); grid=[k(:),w(:)];
    else
        [c,g]=ndgrid([0.1 1 10 100],[0.5 1 2]); grid=[c(:),g(:)];
    end
    best=-inf; bestModel=[]; bestParam=[]; bestPred=[];
    for j=1:size(grid,1)
        p=grid(j,:); tic;
        if m==1
            weights={'equal','inverse'};
            mdl=fitcknn(A,y(tr),'NumNeighbors',p(1),'Distance','euclidean','DistanceWeight',weights{p(2)},'Standardize',false);
        else
            t=templateSVM('KernelFunction','gaussian','BoxConstraint',p(1),'KernelScale',p(2)*sqrt(size(A,2)),'Standardize',false);
            mdl=fitcecoc(A,y(tr),'Learners',t,'Coding','onevsone','ClassNames',classes);
        end
        pred=predict(mdl,B); elapsed=toc;
        [acc,f1]=metrics(y(va),pred,classes);
        logs=[logs;table(string(names{m}),p(1),p(2),acc,f1,elapsed,'VariableNames',{'Model','Parameter1','Parameter2','Accuracy','MacroF1','Seconds'})];
        fprintf('%s trial %d: accuracy %.4f, macro F1 %.4f\n',names{m},j,acc,f1);
        if f1>best, best=f1; bestModel=mdl; bestParam=p; bestPred=pred; end
    end
    [acc,f1,C,rec,prec,fc]=metrics(y(va),bestPred,classes);
    summary=[summary;table(string(names{m}),bestParam(1),bestParam(2),acc,f1,'VariableNames',{'Model','Parameter1','Parameter2','Accuracy','MacroF1'})];
    writetable(table(classes,prec,rec,fc,'VariableNames',{'ActivityID','Precision','Recall','F1'}),fullfile(out,sprintf('validation_class_%d.csv',m)));
    fig=figure('Color','w'); confusionchart(C,string(classes)); title([names{m} ' - validation']); exportgraphics(fig,fullfile(out,sprintf('validation_confusion_%d.png',m)));
    % Refit selected configuration on all development subjects; never load test data.
    mu=mean(X,1); sd=std(X,0,1); sd(sd==0)=1; Z=(X-mu)./sd;
    p=bestParam;
    if m==1
        weights={'equal','inverse'}; models{m}=fitcknn(Z,y,'NumNeighbors',p(1),'Distance','euclidean','DistanceWeight',weights{p(2)},'Standardize',false);
    else
        t=templateSVM('KernelFunction','gaussian','BoxConstraint',p(1),'KernelScale',p(2)*sqrt(size(Z,2)),'Standardize',false);
        models{m}=fitcecoc(Z,y,'Learners',t,'Coding','onevsone','ClassNames',classes);
    end
    scaling{m}=struct('mu',mu,'sd',sd);
end
writetable(logs,fullfile(out,'tuning_log.csv')); writetable(summary,fullfile(out,'validation_summary.csv'));
save(fullfile(out,'locked_models.mat'),'models','scaling','classes','names','summary'); disp(summary);
function [acc,mf,C,r,p,f]=metrics(y,pred,classes)
C=confusionmat(y,pred,'Order',classes); tp=diag(C); r=tp./max(sum(C,2),1); p=tp./max(sum(C,1)',1); f=2*tp./max(sum(C,2)+sum(C,1)',1); acc=sum(tp)/sum(C(:)); mf=mean(f);
end
