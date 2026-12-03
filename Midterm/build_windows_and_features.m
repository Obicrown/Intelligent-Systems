function [XWin, yWin, subjWin] = build_windows_and_features(dataset, winSize, stepSize)
% BUILD_WINDOWS_AND_FEATURES Segments windows strictly inside contiguous
% (subject, activityID) blocks so windows never cross subjects or activity switches.

X = dataset.X;
y = dataset.y;
subj = dataset.subjects;

XWin = [];
yWin = [];
subjWin = categorical([]);

subjList = categories(subj);
for sIdx = 1:numel(subjList)
    sName = subjList{sIdx};
    sMask = (subj == sName);
    xSubj = X(sMask, :);
    ySubj = y(sMask);

    if isempty(ySubj)
        continue;
    end

    % Find contiguous blocks of identical activity_id within this subject
    changeIdx = [1; find(diff(ySubj) ~= 0) + 1; numel(ySubj) + 1];
    for b = 1:(numel(changeIdx) - 1)
        iStart = changeIdx(b);
        iEnd = changeIdx(b + 1) - 1;
        blockAct = ySubj(iStart);
        blockX = xSubj(iStart:iEnd, :);
        nBlock = size(blockX, 1);

        if nBlock < winSize
            continue;
        end

        for wStart = 1:stepSize:(nBlock - winSize + 1)
            wEnd = wStart + winSize - 1;
            seg = blockX(wStart:wEnd, :); % [winSize x nChannels]

            % Time-domain summary features per channel:
            % mean, std, rms, iqr, min, max
            fMean = mean(seg, 1);
            fStd  = std(seg, 0, 1);
            fRms  = rms(seg, 1);
            fIqr  = iqr(seg, 1);
            fMin  = min(seg, [], 1);
            fMax  = max(seg, [], 1);

            featRow = [fMean, fStd, fRms, fIqr, fMin, fMax];
            XWin = [XWin; featRow]; %#ok<AGROW>
            yWin = [yWin; blockAct]; %#ok<AGROW>
            subjWin = [subjWin; categorical({sName})]; %#ok<AGROW>
        end
    end
end
end