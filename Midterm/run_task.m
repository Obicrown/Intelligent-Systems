% RUN_TASK Reproducible entrypoint for PAMAP2 LOSO comparison and leakage test.
close all; clc; clear;

startTimer = tic;
startTime  = datetime("now");
fprintf("Run started at:  %s\n\n", char(startTime));

protocolDir = "C:/Users/unaho/Desktop/M.Sc/EMINENT/VILNIUS TECH/Intelligent Systems/Course Work/pamap2+physical+activity+monitoring/PAMAP2_Dataset/Protocol";
winSize = 256;
stepSize = 128;
seeds = [42, 101, 202];

report = run_pamap2_comparison(protocolDir, winSize, stepSize, seeds);
save("pamap2_loso_report.mat", "report", "winSize", "stepSize", "seeds", "startTime");

elapsedSec = toc(startTimer);
finishTime = datetime("now");
report.startTime = startTime;
report.finishTime = finishTime;
report.elapsedSeconds = elapsedSec;
save("pamap2_loso_report.mat", "report", "winSize", "stepSize", "seeds", "startTime", "finishTime", "elapsedSec");

fprintf("\nSaved results to pamap2_loso_report.mat\n");
fprintf("Run finished at: %s\n", char(finishTime));
fprintf("Total elapsed time: %.2f seconds (%.2f minutes)\n", elapsedSec, elapsedSec / 60);