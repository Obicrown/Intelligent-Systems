function pred = knn_predict(y,idx,d,k,balanced)
% Reuse precomputed sorted neighbours for every k and both methods.
y=y(:); lab=reshape(y(idx(:,1:k)),size(idx(:,1:k))); n=accumarray(y,1,[12 1]);
if balanced
    w=zeros(12,1); nz=n>0;w(nz)=numel(y)./(12*n(nz));
    votes=reshape(w(lab),size(lab))./(d(:,1:k)+1e-6);
else
    votes=ones(size(lab));
end
r=repmat((1:size(lab,1))',1,k);
scores=accumarray([r(:) lab(:)],votes(:),[size(lab,1) 12]);
[~,pred]=max(scores,[],2); % ties select lowest class index deterministically
end
