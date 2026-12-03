function [auditTable, dataset] = load_pamap2_protocol(protocolDir, dropTransientZero)
% LOAD_PAMAP2_PROTOCOL Loads PAMAP2 Protocol *.dat files, removes invalid
% orientation columns and optionally activityID == 0, and logs dataset audit stats.

if nargin < 2 || isempty(dropTransientZero)
    dropTransientZero = true;
end

if ~isfolder(protocolDir)
    error('Protocol folder not found: %s', protocolDir);
end

files = dir(fullfile(protocolDir, 'subject*.dat'));
if isempty(files)
    error('No subject*.dat files found in: %s', protocolDir);
end

% 54 columns total in PAMAP2 .dat files:
% col 1: timestamp, col 2: activityID, col 3: heart_rate (bpm)
% cols 4..20: hand IMU (17 cols), cols 21..37: chest IMU (17 cols), cols 38..54: ankle IMU (17 cols)
% Within each 17-col IMU block, offsets 13..16 (last 4 cols) are invalid orientation.
invalidOffsets = [13, 14, 15, 16];
validCols = 3;
for blkStart = [4, 21, 38]
    for off = 0:16
        if ~ismember(off, invalidOffsets)
            validCols(end+1) = blkStart + off; %#ok<AGROW>
        end
    end
end

auditRows = [];
allFeats = [];
allAct = [];
allSubj = {};

for fIdx = 1:numel(files)
    fName = files(fIdx).name;
    fPath = fullfile(files(fIdx).folder, fName);
    raw = readmatrix(fPath, 'FileType', 'text');

    if size(raw, 2) ~= 54
        error('File %s has %d columns instead of 54.', fName, size(raw, 2));
    end

    rawAct = raw(:, 2);
    rawFeats = raw(:, validCols);

    nRawRows = size(raw, 1);
    nZeroRows = sum(rawAct == 0);
    rawNanRate = mean(isnan(rawFeats), 'all') * 100;

    if dropTransientZero
        keepMask = (rawAct ~= 0);
        act = rawAct(keepMask);
        feats = rawFeats(keepMask, :);
    else
        act = rawAct;
        feats = rawFeats;
    end

    % Interpolate missing values strictly inside one subject stream (no cross-subject bleed)
    feats = fillmissing(feats, 'linear', 1, 'EndValues', 'nearest');
    validRowMask = all(~isnan(feats), 2);
    act = act(validRowMask);
    feats = feats(validRowMask, :);

    uniqClasses = unique(act);
    nClasses = numel(uniqClasses);

    auditRows = [auditRows; table( ...
        string(fName), nRawRows, nZeroRows, rawNanRate, size(feats, 1), nClasses, ...
        'VariableNames', {'FileName', 'RawRows', 'TransientZeroRows', 'SensorNaNPct', 'CleanRows', 'NumClasses'})]; %#ok<AGROW>

    allFeats = [allFeats; feats]; %#ok<AGROW>
    allAct = [allAct; act]; %#ok<AGROW>
    allSubj = [allSubj; repmat({erase(fName, '.dat')}, size(feats, 1), 1)]; %#ok<AGROW>
end

auditTable = auditRows;
dataset.X = allFeats;
dataset.y = allAct;
dataset.subjects = categorical(allSubj);
dataset.validColIndices = validCols;
end