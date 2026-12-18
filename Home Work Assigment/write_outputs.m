function write_outputs(r,out)
% All report-ready data saved locally for inspection and reproduction.
cls=r.audit.classes; subjects=(101:109)'; A=nan(9,3); F=A; chosen=zeros(9,3); sd=zeros(9,1); ce=sd;
for u=1:9
    o=r.outer{u};chosen(u,:)=[o.lambda o.k2 o.k3];
    for j=1:3,A(u,j)=o.metrics{j}.accuracy;F(u,j)=o.metrics{j}.macroF1;end
    vals=cellfun(@(x)x.macroF1,o.softmaxSeeds);sd(u)=std(vals);ce(u)=o.softmaxLog{1}.crossEntropy;
end
F(9,:)=NaN;sd(9)=NaN;
writetable(table(subjects,A(:,1),A(:,2),A(:,3),F(:,1),F(:,2),F(:,3),chosen(:,1),chosen(:,2),chosen(:,3),sd,ce,'VariableNames',{'Subject','AccS1','AccS2','AccS3','F1S1','F1S2','F1S3','Lambda','K2','K3','S1SeedSD','CrossEntropy'}),fullfile(out,'per_subject.csv'));
writetable(r.audit.subject,fullfile(out,'audit.csv'));writematrix([subjects r.audit.rawCounts],fullfile(out,'raw_counts.csv'));writematrix([subjects r.audit.windowCounts],fullfile(out,'window_counts.csv'));
writematrix([r.subject reshape(cls(r.truth),[],1) reshape(cls(r.predictions(:,1)),[],1) reshape(cls(r.predictions(:,2)),[],1) reshape(cls(r.predictions(:,3)),[],1)],fullfile(out,'predictions.csv'));
for j=1:3,writematrix(r.confusion(:,:,j),fullfile(out,sprintf('confusion_S%d.csv',j)));end
T=[]; for u=1:9,for v=1:9,if u==v,continue;end;for j=1:3,if j==1,grid=r.lambdaGrid;else,grid=r.kGrid;end;for h=1:numel(grid),T(end+1,:)=[100+u 100+v j grid(h) r.innerScores(u,v,j,h)];end;end;end;end
writetable(array2table(T,'VariableNames',{'OuterSubject','ValidationSubject','Method','Setting','MacroF1'}),fullfile(out,'tuning.csv'));
for j=1:3,C=r.confusion(:,:,j);tp=diag(C);rs=sum(C,2);cs=sum(C,1)';writetable(table(cls(:),rs,tp./max(cs,1),tp./max(rs,1),2*tp./max(rs+cs,1),'VariableNames',{'ActivityID','Support','Precision','Recall','F1'}),fullfile(out,sprintf('class_metrics_S%d.csv',j)));end
writematrix(r.randomF,fullfile(out,'random_split.csv'));writematrix(r.ci,fullfile(out,'bootstrap_ci.csv'));writematrix(r.sensitivity,fullfile(out,'window_sensitivity.csv'));
fig=figure('Visible','off');bar(subjects(1:8),F(1:8,:));ylim([0 1]);xlabel('Held-out subject');ylabel('Macro F1');legend('S1','S2','S3','Location','best');exportgraphics(fig,fullfile(out,'per_subject.png'));close(fig);
for j=2:3
    C=r.confusion(:,:,j);Z=C./max(sum(C,2),1);fig=figure('Visible','off');imagesc(Z,[0 1]);colorbar;axis square;xticks(1:12);yticks(1:12);xticklabels(string(cls));yticklabels(string(cls));xlabel('Predicted activity ID');ylabel('True activity ID');title(sprintf('S%d row-normalized confusion',j));exportgraphics(fig,fullfile(out,sprintf('confusion_S%d.png',j)));close(fig);
end
fprintf('Mean F1 (101-108) S1/S2/S3: %.4f %.4f %.4f\n',mean(F(1:8,:),1));
fprintf('S3-S2: %.4f; wins %d/8; 95%% interval [%.4f, %.4f]\n',mean(r.delta),sum(r.delta>0),r.ci(1,1),r.ci(1,2));
fprintf('Accuracy difference: %.4f; random vs LOSO fixed k=5: %.4f vs %.4f\n',mean(A(1:8,3)-A(1:8,2)),mean(r.randomF,'all'),mean(r.fixedLOSO));
end
