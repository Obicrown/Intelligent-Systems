function report = run_pamap2_comparison(protocolDir, winSize, stepSize, seeds)
% RUN_PAMAP2_COMPARISON Toolbox-free Leave-One-Subject-Out (LOSO) comparison
% of 3 models across multiple seeds, plus a random-split leakage test.

    if nargin < 2 || isempty(winSize),  winSize = 256;        end
    if nargin < 3 || isempty(stepSize), stepSize = 128;       end
    if nargin < 4 || isempty(seeds),    seeds = [42, 101, 202]; end

    fprintf('=== 1. Loading & Auditing PAMAP2 Protocol Data ===\n');
    [auditTable, dataset] = load_pamap2_protocol(protocolDir, true);
    disp(auditTable);

    [uActs, ~, actIdx] = unique(dataset.y);
    actCounts = accumarray(actIdx, 1);
    imbalanceRatio = max(actCounts) / max(1, min(actCounts));
    fprintf('Clean rows: %d | Unique activities: %d | Imbalance Ratio (max/min): %.2f\n', ...
        numel(dataset.y), numel(uActs), imbalanceRatio);
    disp(table(uActs, actCounts, 'VariableNames', {'ActivityID', 'SampleCount'}));

    fprintf('\n=== 2. Building Leakage-Free Windows (win=%d, step=%d) ===\n', winSize, stepSize);
    [XWin, yWin, subjWin] = build_windows_and_features(dataset, winSize, stepSize);
    fprintf('Total windows: %d | Feature dimensions: %d\n', size(XWin, 1), size(XWin, 2));

    % Map activity labels to contiguous indices 1..K for clean matrix indexing
    [classList, ~, yAllIdx] = unique(yWin);
    numClasses = numel(classList);

    uniqueSubjs = categories(subjWin);
    nFolds = numel(uniqueSubjs);
    nSeeds = numel(seeds);
    modelNames = {'M1_Softmax_Ref', 'M2_MLP_Base', 'M3_MLP_Weighted'};

    macroF1All = zeros(nSeeds, nFolds, 3);
    accAll     = zeros(nSeeds, nFolds, 3);
    allTrueAgg = [];
    allPredM3Agg = [];

    for sIdx = 1:nSeeds
        seed = seeds(sIdx);
        rng(seed, 'twister');

        for f = 1:nFolds
            testSubj = uniqueSubjs{f};
            testMask = (subjWin == testSubj);
            trainMask = ~testMask;

            % Explicit subject-leakage assertion
            assert(isempty(intersect(string(subjWin(trainMask)), string(subjWin(testMask)))), ...
                'Leakage detected: test subject %s appeared in training set!', string(testSubj));

            XTr = double(XWin(trainMask, :));
            yTrIdx = yAllIdx(trainMask);
            XTe = double(XWin(testMask, :));
            yTeIdx = yAllIdx(testMask);

            % Fit standardization strictly on training fold
            mu = mean(XTr, 1);
            sigma = std(XTr, 0, 1);
            sigma(sigma < 1e-8) = 1;
            XTrN = (XTr - mu) ./ sigma;
            XTeN = (XTe - mu) ./ sigma;

            % Clip extreme outliers after z-score for numerical stability
            XTrN = max(min(XTrN, 10), -10);
            XTeN = max(min(XTeN, 10), -10);

            % Class weights (unweighted for M1 & M2; inverse-frequency for M3)
            wUnweighted = ones(numClasses, 1);
            countsTr = accumarray(yTrIdx, 1, [numClasses, 1]);
            wBalanced = numel(yTrIdx) ./ (numClasses * max(countsTr, 1));
            wBalanced = wBalanced / mean(wBalanced);

            % --- Model 1: Simple Reference (Regularized Softmax) ---
            p1Idx = train_eval_softmax(XTrN, yTrIdx, XTeN, numClasses, 1e-2, 250, 0.05);
            st1 = compute_metrics(yTeIdx, p1Idx);

            % --- Model 2: Standard 2-Layer Neural Net (Unweighted) ---
            p2Idx = train_eval_mlp(XTrN, yTrIdx, XTeN, numClasses, [128, 64], wUnweighted, 1e-3, 250, 0.02, 128);
            st2 = compute_metrics(yTeIdx, p2Idx);

            % --- Model 3: Improved 2-Layer Neural Net (Class-Weighted + Stronger L2) ---
            p3Idx = train_eval_mlp(XTrN, yTrIdx, XTeN, numClasses, [128, 64], wBalanced, 1e-2, 300, 0.02, 128);
            st3 = compute_metrics(yTeIdx, p3Idx);

            macroF1All(sIdx, f, 1) = st1.macroF1;
            macroF1All(sIdx, f, 2) = st2.macroF1;
            macroF1All(sIdx, f, 3) = st3.macroF1;

            accAll(sIdx, f, 1) = st1.accuracy;
            accAll(sIdx, f, 2) = st2.accuracy;
            accAll(sIdx, f, 3) = st3.accuracy;

            if sIdx == 1
                allTrueAgg = [allTrueAgg; classList(yTeIdx)]; %#ok<AGROW>
                allPredM3Agg = [allPredM3Agg; classList(p3Idx)]; %#ok<AGROW>
            end
        end
    end

    meanMacroPerSeed = squeeze(mean(macroF1All, 2));
    meanAccPerSeed     = squeeze(mean(accAll, 2));

    summaryTable = table( ...
        modelNames', ...
        mean(meanMacroPerSeed, 1)', ...
        std(meanMacroPerSeed, 0, 1)', ...
        mean(meanAccPerSeed, 1)', ...
        std(meanAccPerSeed, 0, 1)', ...
        'VariableNames', {'Model', 'MeanLOSO_MacroF1', 'StdAcrossSeeds_MacroF1', 'MeanLOSO_Acc', 'StdAcrossSeeds_Acc'});

    fprintf('\n=== 3. LOSO Comparison Summary (Across Seeds) ===\n');
    disp(summaryTable);

    % Error analysis (seed 1) for Model 3 (toolbox-free confusion matrix)
    cmClasses = unique([allTrueAgg(:); allPredM3Agg(:)]);
    nCm = numel(cmClasses);
    cm = zeros(nCm, nCm);
    for r = 1:nCm
        for c = 1:nCm
            cm(r, c) = sum((allTrueAgg == cmClasses(r)) & (allPredM3Agg == cmClasses(c)));
        end
    end
    fprintf('Model 3 (Seed %d) Confusion Matrix rows=True, cols=Pred:\n', seeds(1));
    disp(cm);

    % Focused test of dataset challenge: Random 80/20 window split vs. LOSO
    rng(seeds(1), 'twister');
    nTot = size(XWin, 1);
    permIdx = randperm(nTot);
    nTrainRand = round(0.8 * nTot);
    trR = permIdx(1:nTrainRand);
    teR = permIdx((nTrainRand+1):end);

    muR = mean(XWin(trR, :), 1);
    sigR = std(XWin(trR, :), 0, 1);
    sigR(sigR < 1e-8) = 1;
    XTrR = max(min((double(XWin(trR, :)) - muR) ./ sigR, 10), -10);
    XTeR = max(min((double(XWin(teR, :)) - muR) ./ sigR, 10), -10);

    pRandIdx = train_eval_mlp(XTrR, yAllIdx(trR), XTeR, numClasses, [128, 64], ones(numClasses,1), 1e-3, 250, 0.02, 128);
    stRand = compute_metrics(yAllIdx(teR), pRandIdx);

    fprintf('\n=== 4. Challenge Test: Random Window Split (Leakage-Prone) vs. LOSO ===\n');
    fprintf('Random 80/20 split -> Acc: %.4f | Macro-F1: %.4f\n', stRand.accuracy, stRand.macroF1);
    fprintf('LOSO (Seed %d, M2) -> Acc: %.4f | Macro-F1: %.4f\n', ...
        seeds(1), mean(accAll(1, :, 2)), mean(macroF1All(1, :, 2)));

    report.auditTable = auditTable;
    report.imbalanceRatio = imbalanceRatio;
    report.summaryTable = summaryTable;
    report.macroF1All = macroF1All;
    report.accAll = accAll;
    report.confusionMatrixM3 = cm;
    report.cmClasses = cmClasses;
    report.randomSplitStats = stRand;
end

function yPredIdx = train_eval_softmax(XTr, yTrIdx, XTe, K, regLambda, nEpochs, lr)
    [N, D] = size(XTr);
    W = 0.01 * randn(D, K);
    b = zeros(1, K);
    Yoh = full(sparse(1:N, yTrIdx, 1, N, K));

    for ep = 1:nEpochs
        logits = XTr * W + b;
        probs = softmax_rows(logits);
        gradLogits = (probs - Yoh) / N;
        gradW = XTr' * gradLogits + regLambda * W;
        gradB = sum(gradLogits, 1);

        W = W - lr * gradW;
        b = b - lr * gradB;
    end

    [~, yPredIdx] = max(softmax_rows(XTe * W + b), [], 2);
end

function yPredIdx = train_eval_mlp(XTr, yTrIdx, XTe, K, hiddenSizes, classWeights, regLambda, nEpochs, lr, batchSize)
    [N, D] = size(XTr);
    h1 = hiddenSizes(1);
    h2 = hiddenSizes(2);

    W1 = randn(D, h1) * sqrt(2 / D);
    b1 = zeros(1, h1);
    W2 = randn(h1, h2) * sqrt(2 / h1);
    b2 = zeros(1, h2);
    W3 = randn(h2, K) * sqrt(2 / h2);
    b3 = zeros(1, K);

    obsW = classWeights(yTrIdx);

    for ep = 1:nEpochs
        perm = randperm(N);
        for bStart = 1:batchSize:N
            bIdx = perm(bStart:min(bStart + batchSize - 1, N));
            xb = XTr(bIdx, :);
            yb = yTrIdx(bIdx);
            wb = obsW(bIdx);
            bsz = numel(bIdx);

            % Forward pass
            z1 = xb * W1 + b1;
            a1 = max(z1, 0);
            z2 = a1 * W2 + b2;
            a2 = max(z2, 0);
            logits = a2 * W3 + b3;
            probs = softmax_rows(logits);

            % Weighted cross-entropy gradient wrt logits
            Yoh = full(sparse(1:bsz, yb, 1, bsz, K));
            dLogits = (probs - Yoh) .* wb / bsz;

            % Backward pass
            dW3 = a2' * dLogits + regLambda * W3;
            db3 = sum(dLogits, 1);

            da2 = dLogits * W3';
            dz2 = da2 .* (z2 > 0);
            dW2 = a1' * dz2 + regLambda * W2;
            db2 = sum(dz2, 1);

            da1 = dz2 * W2';
            dz1 = da1 .* (z1 > 0);
            dW1 = xb' * dz1 + regLambda * W1;
            db1 = sum(dz1, 1);

            W3 = W3 - lr * dW3; b3 = b3 - lr * db3;
            W2 = W2 - lr * dW2; b2 = b2 - lr * db2;
            W1 = W1 - lr * dW1; b1 = b1 - lr * db1;
        end
    end

    a1Te = max(XTe * W1 + b1, 0);
    a2Te = max(a1Te * W2 + b2, 0);
    [~, yPredIdx] = max(softmax_rows(a2Te * W3 + b3), [], 2);
end

function P = softmax_rows(Z)
    ZShift = Z - max(Z, [], 2);
    expZ = exp(ZShift);
    P = expZ ./ sum(expZ, 2);
end