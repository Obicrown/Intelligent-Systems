%% clear the console
close all; clear all; clc;

%% 1. Read the images and compute two attributes per image
folder = 'C:\Users\unaho\Desktop\M.Sc\EMINENT\VILNIUS TECH\Intelligent Systems\Labs\IS-Lab1-master';
files = dir(fullfile(folder, '*.jpg'));

% Fallback check: if no .jpg files are directly in folder, check subfolders
if isempty(files)
    subFiles = dir(fullfile(folder, '**', '*.jpg'));
    if isempty(subFiles)
        error('No .jpg files found in "%s" or its subfolders.', folder);
    else
        files = subFiles;
    end
end

N = length(files);

% initialization
x1 = zeros(N,1);  x2 = zeros(N,1);  d = zeros(N,1);

for k = 1:N
    imgPath = fullfile(files(k).folder, files(k).name);
    img = double(imread(imgPath)) / 255;

    % find the fruit: background is white (low saturation), fruit is colourful
    s = (max(img,[],3) - min(img,[],3)) ./ (max(img,[],3) + eps);
    mask = s > 0.3;

    % x1 = shape: height / width of the fruit
    [rows, cols] = find(mask);
    x1(k) = (max(rows)-min(rows)+1) / (max(cols)-min(cols)+1);

    % x2 = colour: mean green / mean red of the fruit pixels
    R = img(:,:,1);  G = img(:,:,2);
    x2(k) = mean(G(mask)) / mean(R(mask));

    % desired class from the file name: apple = 1, pear = -1
    if contains(lower(files(k).name), 'apple')
        d(k) = 1;
    else
        d(k) = -1;
    end
end

disp(table({files.name}', x1, x2, d, 'VariableNames', {'file','x1','x2','desired'}))

%% 2. Split: 3 apples + 2 pears for training, the rest for testing
apples = find(d == 1);
pears  = find(d == -1);
trainIdx = [apples(1:3); pears(1:2)];
testIdx  = setdiff(1:N, trainIdx);

fprintf('Training images:\n'); disp({files(trainIdx).name}')
fprintf('Test images:\n');     disp({files(testIdx).name}')

%% 3. Random starting weights
w1 = randn(1);
w2 = randn(1);
b  = randn(1);
eta = 0.3;                                     % learning rate, 0 < eta < 1
fprintf('Random start: w1 = %.4f, w2 = %.4f, b = %.4f\n', w1, w2, b);

%% 4. Training on the 5 training images only
for epoch = 1:100
    errors = 0;                                % mistakes in this pass
    for k = 1:length(trainIdx)
        n = trainIdx(k);

        v = x1(n)*w1 + x2(n)*w2 + b;           % weighted sum
        if v > 0
            y = 1;
        else
            y = -1;
        end

        e = d(n) - y;                          % error
        w1 = w1 + eta * e * x1(n);
        w2 = w2 + eta * e * x2(n);
        b  = b  + eta * e;

        if e ~= 0
            errors = errors + 1;
        end
    end
    if errors == 0                             % perfect pass: stop
        break
    end
end
fprintf('Training stopped after %d epochs\n', epoch);
fprintf('Final: w1 = %.4f, w2 = %.4f, b = %.4f\n', w1, w2, b);

%% 5. Check the training images with the final weights
v = x1(trainIdx)*w1 + x2(trainIdx)*w2 + b;
y = ones(length(trainIdx), 1);
y(v <= 0) = -1;
fprintf('Training accuracy: %d of %d correct\n', sum(y == d(trainIdx)), length(trainIdx));

%% 6. Test on the unseen images (no weight updates here)
v = x1(testIdx)*w1 + x2(testIdx)*w2 + b;
y = ones(length(testIdx), 1);
y(v <= 0) = -1;
fprintf('Test accuracy: %d of %d correct\n', sum(y == d(testIdx)), length(testIdx));

% 7. Show which test images were wrong
wrong = testIdx(y ~= d(testIdx));
if isempty(wrong)
    disp('No test images misclassified')
else
    disp('Misclassified test images:')
    disp({files(wrong).name}')
end


%% 8. Additional Task: Gaussian Naive Bayes Classifier
fprintf('\n--- Gaussian Naive Bayes ---\n');

classes = [1, -1]; % 1 = apple, -1 = pear
numClasses = length(classes);

% Arrays to store learned parameters for each class
prior = zeros(numClasses, 1);
mu1 = zeros(numClasses, 1);   % mean of x1
sig1 = zeros(numClasses, 1);  % std of x1
mu2 = zeros(numClasses, 1);   % mean of x2
sig2 = zeros(numClasses, 1);  % std of x2

X_train = [x1(trainIdx), x2(trainIdx)];
d_train = d(trainIdx);
nTrain = length(d_train);

% Estimate priors, means, and standard deviations from training data
for cIdx = 1:numClasses
    c = classes(cIdx);
    idx_c = (d_train == c);

    prior(cIdx) = sum(idx_c) / nTrain;

    mu1(cIdx)  = mean(X_train(idx_c, 1));
    sig1(cIdx) = std(X_train(idx_c, 1));

    mu2(cIdx)  = mean(X_train(idx_c, 2));
    sig2(cIdx) = std(X_train(idx_c, 2));

    % Guard against zero standard deviation if a feature is constant
    if sig1(cIdx) < 1e-6, sig1(cIdx) = 1e-6; end
    if sig2(cIdx) < 1e-6, sig2(cIdx) = 1e-6; end
end

% Helper function for log of Gaussian PDF: ln(N(x; mu, sig))
logGaussian = @(x, mu, sig) -0.5*log(2*pi) - log(sig) - ((x - mu).^2) ./ (2*sig.^2);

% Predict on training set
X_test = [x1(testIdx), x2(testIdx)];
d_test = d(testIdx);

nbTrainPred = predictNaiveBayes(X_train, classes, prior, mu1, sig1, mu2, sig2, logGaussian);
fprintf('NB Training accuracy: %d of %d correct\n', sum(nbTrainPred == d_train), length(d_train));

% Predict on test set
nbTestPred = predictNaiveBayes(X_test, classes, prior, mu1, sig1, mu2, sig2, logGaussian);
fprintf('NB Test accuracy: %d of %d correct\n', sum(nbTestPred == d_test), length(d_test));

nbWrong = testIdx(nbTestPred ~= d_test);
if isempty(nbWrong)
    disp('NB: No test images misclassified')
else
    disp('NB Misclassified test images:')
    disp({files(nbWrong).name}')
end

% Local function to compute class predictions
function preds = predictNaiveBayes(X, classes, prior, mu1, sig1, mu2, sig2, logGaussian)
nSamples = size(X, 1);
logScores = zeros(nSamples, length(classes));

for cIdx = 1:length(classes)
    logScores(:, cIdx) = log(prior(cIdx)) + ...
        logGaussian(X(:, 1), mu1(cIdx), sig1(cIdx)) + ...
        logGaussian(X(:, 2), mu2(cIdx), sig2(cIdx));
end

[~, bestIdx] = max(logScores, [], 2);
preds = classes(bestIdx)';
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% 9. Visualize Feature Space and Perceptron Decision Boundary
figure('Name', 'Apple vs Pear Classification');
hold on; grid on;

% Split training and test indices by class safely
trainApples = trainIdx(d(trainIdx) == 1);
trainPears  = trainIdx(d(trainIdx) == -1);
testApples  = testIdx(d(testIdx) == 1);
testPears   = testIdx(d(testIdx) == -1);

% Plot points using base MATLAB plot() (no toolbox required)
plot(x1(trainApples), x2(trainApples), 'ro', 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Train Apple');
plot(x1(trainPears),  x2(trainPears),  'bx', 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Train Pear');
plot(x1(testApples),  x2(testApples),  'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r', 'DisplayName', 'Test Apple');
plot(x1(testPears),   x2(testPears),   'bs', 'MarkerSize', 8, 'MarkerFaceColor', 'b', 'DisplayName', 'Test Pear');

% Plot Perceptron decision boundary: w1*x1 + w2*x2 + b = 0
x1_vals = linspace(min(x1)-0.05, max(x1)+0.05, 100);
if abs(w2) > 1e-6
    x2_vals = -(w1 * x1_vals + b) / w2;
    plot(x1_vals, x2_vals, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Perceptron Boundary');
end

xlabel('x_1');
ylabel('x_2');
title('Perceptron Decision Boundary & Feature Distribution');
legend('Location', 'best');
hold off;