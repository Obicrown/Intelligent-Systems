function stats = compute_metrics(yTrue, yPred)
% COMPUTE_METRICS Computes overall accuracy, macro-averaged F1, and per-class F1.

classes = unique([yTrue(:); yPred(:)]);
nClasses = numel(classes);
perClassF1 = zeros(nClasses, 1);

for c = 1:nClasses
    lbl = classes(c);
    tp = sum((yTrue == lbl) & (yPred == lbl));
    fp = sum((yTrue ~= lbl) & (yPred == lbl));
    fn = sum((yTrue == lbl) & (yPred ~= lbl));
    denom = 2 * tp + fp + fn;
    if denom == 0
        perClassF1(c) = 0;
    else
        perClassF1(c) = (2 * tp) / denom;
    end
end

stats.accuracy = mean(yTrue == yPred);
stats.macroF1 = mean(perClassF1);
stats.classes = classes;
stats.perClassF1 = perClassF1;
end