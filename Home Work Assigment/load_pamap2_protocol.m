function [audit, F, G] = load_pamap2_protocol(protocolDir)
% Read one subject at a time; build 256- and 512-sample features in one pass.
classes = [1 2 3 4 5 6 7 12 13 16 17 24];
cols = [3 4:16 21:33 38:50];
assert(numel(cols)==40);
F = empty_features(); G = empty_features(); rows = zeros(9,10);
rawCounts = zeros(9,12); windowCounts = rawCounts;
for s = 101:109
    file = fullfile(protocolDir,sprintf('subject%d.dat',s));
    assert(isfile(file),'Missing file: %s',file);
    raw = readmatrix(file,'FileType','text');
    assert(size(raw,2)==54 && all(isfinite(raw(:,1:2)),'all'));
    t=raw(:,1); y=raw(:,2); x=raw(:,cols); clear raw
    assert(all(ismember(y,[0 classes])),'Unexpected label');
    keep=ismember(y,classes); n=sum(keep); i=s-100;
    for c=1:12, rawCounts(i,c)=sum(y==classes(c)); end
    rows(i,1:6)=[s,numel(y),n,sum(y==0),100*mean(~isfinite(x),'all'),100*mean(~isfinite(x(keep,:)),'all')];
    [a,b,info]=build_windows_and_features(x,y,t,s,classes);
    F=append(F,a); G=append(G,b);
    rows(i,7:10)=[numel(a.y),info.candidates,info.rejected,numel(unique(y(keep)))];
    for c=1:12, windowCounts(i,c)=sum(a.y==c); end
    fprintf('Subject %d: %d windows, %d rejected.\n',s,numel(a.y),info.rejected);
end
assert(size(F.X,2)==240 && all(isfinite(F.X),'all'));
assert(size(unique([F.s F.start],'rows'),1)==numel(F.y));
audit.subject= array2table(rows,'VariableNames',{'Subject','RawRows','LabelledRows','TransitionRows','MissingPct','LabelledMissingPct','Windows','Candidates','Rejected','NumClasses'});
audit.rawCounts=rawCounts; audit.windowCounts=windowCounts; audit.classes=classes;
end
function f=empty_features()
f=struct('X',zeros(0,240),'y',zeros(0,1),'s',zeros(0,1),'start',zeros(0,1),'block',zeros(0,1));
end
function f=append(f,g)
for name=fieldnames(f)', key=name{1}; f.(key)=[f.(key);g.(key)]; end
end
