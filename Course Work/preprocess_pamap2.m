%% PAMAP2 Stage 2: fixed-window feature extraction
clear; clc; close all;
rng(42);
folder = uigetdir(pwd,'Select PAMAP2 Protocol folder');
if isequal(folder,0), error('No folder selected.'); end
out = fullfile(pwd,'Feature_Results');
if ~isfolder(out), mkdir(out); end
classes = [1 2 3 4 5 6 7 12 13 16 17 24];
trainIDs = [101 103 104 106 107]; valIDs = 102;
testIDs = [105 108]; extraIDs = 109;
cols = [5:7 11:13 22:24 28:30 39:41 45:47];
W = 500; step = 250; maxGap = 10; % maximum missing run, samples
maxMissing = 0.05; % per channel per window
% Synthetic check: constant 3-4-0 vector has magnitude 5.
q = repmat([3 4 0],W,1); assert(all(vecnorm(q,2,2)==5));
assert(isequal(stats(q),[3 4 0 0 0 0 3 4 0]));
for phase = 1:3
    % Keep final test and supplementary features separate from development.
    if phase==1, ids=[trainIDs valIDs]; tag='development';
    elseif phase==2, ids=testIDs; tag='heldout';
    else, ids=extraIDs; tag='supplementary'; end
    X54=[]; X72=[]; Y=[]; Subject=[]; StartRow=[]; EndRow=[];
    counts=zeros(numel(ids),numel(classes)); rejected=counts; candidates=counts;
    for i=1:numel(ids)
        id=ids(i); D=readmatrix(fullfile(folder,sprintf('subject%d.dat',id)),'FileType','text');
        assert(size(D,2)==54,'Unexpected column count');
        t=D(:,1); y=D(:,2); S=D(:,cols); S(~isfinite(S))=NaN;
        % Fixed grid independent of activity labels; never concatenate rows.
        for a=1:step:size(D,1)-W+1
            b=a+W-1; ix=a:b; label=y(a);
            k=find(classes==label,1);
            if isempty(k) || any(y(ix)~=label), continue; end
            candidates(i,k)=candidates(i,k)+1;
            dt=diff(t(ix));
            if any(~isfinite(t(ix))) || any(dt<=0 | dt>0.015) || any(dt<0.005)
                rejected(i,k)=rejected(i,k)+1; continue;
            end
            z=S(ix,:);
            if any(mean(isnan(z),1)>maxMissing)
                rejected(i,k)=rejected(i,k)+1; continue;
            end
            % Interpolate short internal gaps only, inside this window.
            z=fillmissing(z,'linear',1,'MaxGap',maxGap+1,'EndValues','none');
            if any(~isfinite(z(:)))
                rejected(i,k)=rejected(i,k)+1; continue;
            end
            mag=zeros(W,6);
            for g=1:6, mag(:,g)=vecnorm(z(:,3*g-2:3*g),2,2); end
            f=stats(z); h=stats(mag);
            X54(end+1,:)=f; X72(end+1,:)=[f h]; %#ok<SAGROW>
            Y(end+1,1)=label; Subject(end+1,1)=id;
            StartRow(end+1,1)=a; EndRow(end+1,1)=b;
            counts(i,k)=counts(i,k)+1;
        end
        fprintf('Subject %d: %d accepted windows\n',id,sum(counts(i,:)));
        clear D S t y
    end
    assert(size(X54,2)==54 && size(X72,2)==72);
    assert(isequal(X54,X72(:,1:54)) && all(isfinite(X72(:))));
    assert(all(EndRow-StartRow+1==W));
    assert(sum(counts(:))==numel(Y) && isequal(candidates,counts+rejected));
    names=cellstr(compose('Activity_%d',classes));
    T=array2table(counts,'VariableNames',names); T=addvars(T,ids(:),'Before',1,'NewVariableNames','Subject');
    R=array2table(rejected,'VariableNames',names); R=addvars(R,ids(:),'Before',1,'NewVariableNames','Subject');
    writetable(T,fullfile(out,[tag '_coverage.csv']));
    writetable(R,fullfile(out,[tag '_rejected.csv']));
    save(fullfile(out,[tag '.mat']),'X54','X72','Y','Subject','StartRow','EndRow','classes','cols','W','step','maxGap','maxMissing','trainIDs','valIDs','testIDs','extraIDs','counts','rejected','candidates');
    if phase==1
        disp(T);
        assert(all(ismember(classes,unique(Y(ismember(Subject,trainIDs))))),'Training class missing after preprocessing');
        assert(all(ismember(classes,unique(Y(ismember(Subject,valIDs))))),'Validation class missing after preprocessing');
        figure('Color','w'); heatmap(string(classes),string(ids),counts); title('Development window coverage'); xlabel('Activity ID'); ylabel('Subject');
        exportgraphics(gcf,fullfile(out,'development_coverage.png'),'Resolution',300);
    end
end
fprintf('Saved separate feature files in %s\n',out);
function f=stats(z)
    f=[mean(z,1),std(z,0,1),sqrt(mean(z.^2,1))];
end
