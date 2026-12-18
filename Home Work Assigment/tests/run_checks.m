function run_checks()
% Small independent tests. Further checks are assertions during real folds.
m=compute_metrics([1;1;2;2],[1;2;2;2]);
assert(abs(m.accuracy-.75)<1e-12 && abs(m.macroF1-(2/3+.8)/2)<1e-12);
m=compute_metrics([1;1],[2;2]); assert(m.macroF1==0);
[i,d]=knn_neighbours([0;1;2;3],.2,3); assert(isequal(i,[1 2 3]));
y=[1;2;2;2]; assert(knn_predict(y,i,d,3,false)==2);
assert(knn_predict(y,i,d,3,true)==1);
X=reshape(1:24,6,4);[a,~,m,s]=scale_fold(X,1:4,5:6);X(5:6,:)=X(5:6,:)+10000;
[aa,~,mm,ss]=scale_fold(X,1:4,5:6);assert(isequal(a,aa)&&isequal(m,mm)&&isequal(s,ss));
% Label gap creates two short blocks; joining them would produce an invalid window.
z=ones(301,40);y=[ones(150,1);0;ones(150,1)];t=(1:301)'*.01;
[f,~,~]=build_windows_and_features(z,y,t,101,[1 2 3 4 5 6 7 12 13 16 17 24]);assert(isempty(f.y));
% Softmax optimization should reduce objective on a toy problem.
a=[-2;-1;1;2];y=[1;1;2;2];[W,h]=train_softmax(a,y,.01,42);
assert(h.objective<h.initialObjective && all(predict_softmax(W,a)==y));
fprintf('All independent toy checks passed.\n');
end
