function report=run_task(protocolDir)
% Run from this folder: report=run_task('C:/.../PAMAP2_Dataset/Protocol');
% No arguments opens a directory picker. No Statistics/Optimization toolbox.
root=fileparts(mfilename('fullpath'));addpath(root,fullfile(root,'tests'));
if nargin<1,protocolDir=uigetdir(pwd,'Select PAMAP2 Protocol folder');if isequal(protocolDir,0),error('No folder selected');end,end
out=fullfile(root,'matlab_results');if ~isfolder(out),mkdir(out);end
logfile=fullfile(out,'run.log');if isfile(logfile),delete(logfile);end
diary(logfile);guard=onCleanup(@()diary('off'));timer=tic;
fprintf('MATLAB %s | %s | Started %s\n',version,computer,datestr(now,31));
run_checks();seeds=[42 101 202];
files=dir(fullfile(protocolDir,'subject*.dat'));assert(numel(files)==9,'Expected exactly 9 Protocol subject files');
signature={files.name;files.bytes;files.datenum};schema=1;cache=fullfile(out,'features_cache.mat');
if isfile(cache)
    old=load(cache);if isequal(old.signature,signature)&&old.schema==schema
        F=old.F;G=old.G;audit=old.audit;fprintf('Reusing unscaled feature cache.\n');
    else,[audit,F,G]=load_pamap2_protocol(protocolDir);save(cache,'F','G','audit','signature','schema','-v7.3');end
else,[audit,F,G]=load_pamap2_protocol(protocolDir);save(cache,'F','G','audit','signature','schema','-v7.3');end
fprintf('Main features: %d x %d.\n',size(F.X,1),size(F.X,2));
report=run_pamap2_comparison(F,G,audit,seeds);report.version=version;report.platform=computer;report.elapsedSeconds=toc(timer);
save(fullfile(out,'pamap2_loso_report.mat'),'report','-v7.3');write_outputs(report,out);
fprintf('Completed in %.2f minutes; outputs: %s\n',report.elapsedSeconds/60,out);
end
