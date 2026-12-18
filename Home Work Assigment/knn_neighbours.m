function [idx,d] = knn_neighbours(a,b,k)
% Exact Euclidean neighbours; BLAS matrix multiply and top-k, not nested
% loops over examples, grid points and models. Blocks bound RAM use.
assert(k<=size(a,1)); idx=zeros(size(b,1),k); d=idx; an=sum(a.^2,2)';
for first=1:256:size(b,1)
    q=first:min(first+255,size(b,1)); z=b(q,:);
    ds=max(sum(z.^2,2)+an-2*(z*a'),0);
    [dv,iv]=mink(ds,k,2);idx(q,:)=iv;d(q,:)=sqrt(dv);
end
end
