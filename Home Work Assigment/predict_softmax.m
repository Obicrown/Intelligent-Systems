function p=predict_softmax(W,X)
[~,p]=max([X ones(size(X,1),1)]*W,[],2);
end
