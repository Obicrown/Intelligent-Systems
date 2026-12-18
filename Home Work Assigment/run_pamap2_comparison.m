function report=run_pamap2_comparison(F,G,audit,seeds)
% Cache the 36 unordered held-out pairs; each contributes to TWO distinct
% outer folds. Reuse scaling and exact nearest-neighbour search for 14 kNN
% candidates. Tune S1 once (seed 42); repeat each outer S1 fit for all seeds.
X=F.X; y=F.y; s=F.s; subjects=101:109; K=[1 3 5 7 9 15 25]; L=[1e-4 1e-3 1e-2 1e-1];
tune=nan(9,9,3,7); logs=cell(9,9,4); outer=cell(9,1);
for u=1:8
    for v=u+1:9
        tr=~ismember(s,subjects([u v]));te=~tr;
        assert(isempty(intersect(s(tr),s(te))));
        [a,b]=scale_fold(X,tr,te); yt=y(tr);yv=y(te);st=s(te);
        [idx,d]=knn_neighbours(a,b,max(K));P=cell(3,1);P{1}=zeros(sum(te),numel(L));
        for h=1:numel(L)
            [W,logs{u,v,h}]=train_softmax(a,yt,L(h),seeds(1));P{1}(:,h)=predict_softmax(W,b);
        end
        P{2}=zeros(sum(te),numel(K));P{3}=P{2};
        for h=1:numel(K)
            P{2}(:,h)=knn_predict(yt,idx,d,K(h),false);P{3}(:,h)=knn_predict(yt,idx,d,K(h),true);
        end
        for pair=[u v;v u]'
            o=pair(1);vl=pair(2);m=st==subjects(vl);
            for j=1:3
                for h=1:size(P{j},2),z=compute_metrics(yv(m),P{j}(m,h));tune(o,vl,j,h)=z.macroF1;end
            end
        end
        fprintf('Inner pair %d / %d complete\n',subjects(u),subjects(v));
    end
end
allC=zeros(12,12,3); pred=zeros(numel(y),3); dF=zeros(8,1); fixed=zeros(8,1);
for u=1:9
    % 109 has one class; omit it from the inner tuning mean (as from primary
    % outer macro-F1), but retain its training rows and separate test recall.
    available=setdiff(1:8,u); scores=squeeze(mean(tune(u,available,:,:),2,'omitnan'));
    [~,i1]=max(scores(1,1:4));[~,i2]=max(scores(2,:));[~,i3]=max(scores(3,:));
    tr=s~=subjects(u);te=~tr;assert(isempty(intersect(s(tr),s(te))));
    [a,b]=scale_fold(X,tr,te);yt=y(tr);yv=y(te);[idx,d]=knn_neighbours(a,b,max(K));
    P=zeros(sum(te),3);softMetrics=cell(numel(seeds),1);softLog=softMetrics;shuf=zeros(numel(seeds),1);
    for r=1:numel(seeds)
        [W,softLog{r}]=train_softmax(a,yt,L(i1),seeds(r));p=predict_softmax(W,b);
        softMetrics{r}=compute_metrics(yv,p);if r==1,P(:,1)=p;end
        rng(seeds(r),'twister'); ys=yt(randperm(numel(yt)));tmp=compute_metrics(yv,knn_predict(ys,idx,d,K(i2),false));shuf(r)=tmp.macroF1;
    end
    P(:,2)=knn_predict(yt,idx,d,K(i2),false);P(:,3)=knn_predict(yt,idx,d,K(i3),true);
    m=cell(3,1);for j=1:3,m{j}=compute_metrics(yv,P(:,j));allC(:,:,j)=allC(:,:,j)+m{j}.confusion;end
    pred(te,:)=P; counts=accumarray(yt,1,[12 1]);[~,mc]=max(counts);dummy=compute_metrics(yv,repmat(mc,numel(yv),1));
    f5=compute_metrics(yv,knn_predict(yt,idx,d,5,false));
    if u<9,dF(u)=m{3}.macroF1-m{2}.macroF1;fixed(u)=f5.macroF1;end
    [vshift,ishift]=maxk(abs(mean(b,1)),5);
    outer{u}=struct('subject',subjects(u),'lambda',L(i1),'k2',K(i2),'k3',K(i3),'metrics',{m},'softmaxSeeds',{softMetrics},'softmaxLog',{softLog},'shuffled',shuf,'dummy',dummy.macroF1,'fixed5',f5.macroF1,'shiftFeature',ishift,'shiftValue',vshift);
    fprintf('Outer subject %d: S1 %.4f, S2 %.4f, S3 %.4f\n',subjects(u),m{1}.macroF1,m{2}.macroF1,m{3}.macroF1);
end
for j=1:3,assert(sum(allC(:,:,j),'all')==numel(y)&&isequal(sum(allC(:,:,j),2),accumarray(y,1,[12 1])));end
B=10000;ci=zeros(numel(seeds),2);randomF=zeros(numel(seeds),8);
for r=1:numel(seeds)
    rng(seeds(r),'twister');boot=sort(mean(dF(randi(8,B,8)),2));ci(r,:)=boot([250 9750]);
    % Diagnostic uses a FIXED k=5 for both random and grouped comparisons.
    rng(seeds(r),'twister'); order=randperm(numel(y));te=order(1:floor(numel(y)/5));tr=order(floor(numel(y)/5)+1:end);
    [a,b]=scale_fold(X,tr,te);[ii,dd]=knn_neighbours(a,b,5);pp=knn_predict(y(tr),ii,dd,5,false);
    for u=1:8,mask=s(te)==subjects(u);tmp=compute_metrics(y(te(mask)),pp(mask));randomF(r,u)=tmp.macroF1;end
end
sensitivity=zeros(9,2);
for u=1:9
    tr=G.s~=subjects(u);te=~tr;[a,b]=scale_fold(G.X,tr,te);[ii,dd]=knn_neighbours(a,b,max(outer{u}.k2,outer{u}.k3));
    for j=1:2,ks=[outer{u}.k2 outer{u}.k3];tmp=compute_metrics(G.y(te),knn_predict(G.y(tr),ii,dd,ks(j),j==2));sensitivity(u,j)=tmp.macroF1;end
end
report=struct('audit',audit,'outer',{outer},'innerScores',tune,'innerSoftmaxLogs',{logs},'lambdaGrid',L,'kGrid',K,'predictions',pred,'truth',y,'subject',s,'confusion',allC,'delta',dF,'ci',ci,'randomF',randomF,'fixedLOSO',fixed,'sensitivity',sensitivity,'windows512',numel(G.y),'seeds',seeds);
end
