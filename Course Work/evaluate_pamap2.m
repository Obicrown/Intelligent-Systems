%% PAMAP2 - locked final evaluation (no tuning)
clear; clc; close all; rng(42,'twister');
[f,p]=uigetfile('*.mat','Select locked_models.mat');
if isequal(f,0), return; end
L=load(fullfile(p,f));
[f,q]=uigetfile('*.mat','Select heldout.mat');
if isequal(f,0), return; end
D=load(fullfile(q,f));
y=double(D.Y(:)); s=double(D.Subject(:)); classes=double(L.classes(:));
assert(isequal(unique(s),[105;108]),'Wrong test participants');
assert(isequal(unique(y),classes),'Missing test classes');
assert(size(D.X54,2)==54 && size(D.X72,2)==72);
assert(size(D.X72,1)==numel(y) && numel(s)==numel(y));
assert(isequal(D.X54,D.X72(:,1:54)) && all(isfinite(D.X72(:))));
assert(all(double(D.EndRow)-double(D.StartRow)+1==500));
out=fullfile(p,'Final_Results'); if ~exist(out,'dir'), mkdir(out); end
summary=table(); perSubject=table(); P=zeros(numel(y),3);
for m=1:3
    X=D.X54; if m==3, X=D.X72; end
    Z=(X-L.scaling{m}.mu)./L.scaling{m}.sd;
    tic; pred=predict(L.models{m},Z); elapsed=toc;
    P(:,m)=pred;
    [a,b,C,r,pr,fc]=scores(y,pred,classes);
    name=string(L.names{m});
    summary=[summary;table(name,numel(y),sum(pred==y),a,b,elapsed,'VariableNames',{'Model','Windows','Correct','Accuracy','MacroF1','PredictionSeconds'})];
    writetable(table(classes,sum(C,2),pr,r,fc,'VariableNames',{'ActivityID','Support','Precision','Recall','F1'}),fullfile(out,sprintf('test_class_%d.csv',m)));
    writematrix(C,fullfile(out,sprintf('test_confusion_%d.csv',m)));
    fig=figure('Color','w'); confusionchart(C,string(classes)); title(name+' - held-out test');
    exportgraphics(fig,fullfile(out,sprintf('test_confusion_%d.png',m)),'Resolution',300);
    for id=[105 108]
        ix=s==id; present=unique(y(ix));
        [aa,~,CC,~,~,ff]=scores(y(ix),pred(ix),classes);
        bb=mean(ff(ismember(classes,present)));
        perSubject=[perSubject;table(name,id,sum(ix),numel(present),aa,bb,'VariableNames',{'Model','Subject','Windows','PresentClasses','Accuracy','MacroF1PresentClasses'})];
    end
end
writetable(summary,fullfile(out,'test_summary.csv'));
writetable(perSubject,fullfile(out,'test_by_subject.csv'));
writetable(table(s,double(D.StartRow(:)),double(D.EndRow(:)),y,P(:,1),P(:,2),P(:,3),'VariableNames',{'Subject','StartRow','EndRow','Actual','KNN','SVM','EnhancedSVM'}),fullfile(out,'test_predictions.csv'));
% Paired comparison: descriptive only; overlapping windows are dependent.
a=P(:,2)==y; b=P(:,3)==y;
paired=table(sum(a&b),sum(a&~b),sum(~a&b),sum(~a&~b),'VariableNames',{'BothCorrect','OnlySVMCorrect','OnlyEnhancedCorrect','BothWrong'});
writetable(paired,fullfile(out,'paired_comparison.csv'));
fig=figure('Color','w'); bar(categorical(summary.Model,summary.Model),100*[summary.Accuracy summary.MacroF1]); ylabel('Score (%)'); ylim([0 100]); legend('Accuracy','Macro F1','Location','southoutside'); grid on;
exportgraphics(fig,fullfile(out,'test_comparison.png'),'Resolution',300);
disp(summary); disp(perSubject); disp(paired); fprintf('Saved in %s\n',out);
function [a,b,C,r,p,f]=scores(y,pred,classes)
C=confusionmat(y,pred,'Order',classes); tp=diag(C); r=tp./max(sum(C,2),1); p=tp./max(sum(C,1)',1); f=2*tp./max(sum(C,2)+sum(C,1)',1); a=sum(tp)/sum(C(:)); b=mean(f);
end
