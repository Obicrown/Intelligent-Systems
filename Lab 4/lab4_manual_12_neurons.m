%% LAB 4 - Manual RBF neural network (12 hidden neurons)
clear; clc; close all;

%% 1. Configuration
letters = 'ABCDEFGHIJK';
actualWords = {'BAD','CAFE','HEAD','CAKE','BEACH'};

eta = 0.05;
epochs = 1000;
spread = 1;

%% 2. Extract features
trainImg = 'train_data.jpg';
testImg = 'test_data.jpg';

[P, trainCounts] = extract_features(trainImg);
[P_test, testCounts] = extract_features(testImg);

trainingRows = length(trainCounts);
testingRows = length(testCounts);

assert(all(trainCounts == numel(letters)), 'Check training segmentation.');
assert(isequal(testCounts, cellfun(@length, actualWords)), 'Check test segmentation.');
trainLabels = repmat(letters, 1, trainingRows);
actualCharacters = [actualWords{:}];

%% 3. Select twelve centers from training samples
% Farthest-first selection: choose diverse handwriting samples.
% Centers remain fixed during LMS training.
numSamples = size(P,2);
assert(numSamples >= 12, 'At least 12 training characters are required.');
selected = false(1,numSamples);
nearestDistance = inf(1,numSamples);
index = 1;
for j = 1:12
    centers(:,j) = P(:,index);
    selected(index) = true;
    for i = 1:numSamples
        dSquared = 0;
        for f = 1:35
            dSquared = dSquared + (P(f,i)-centers(f,j))^2;
        end
        nearestDistance(i) = min(nearestDistance(i),dSquared);
    end
    nearestDistance(selected) = -Inf;
    [~,index] = max(nearestDistance);
end

% Individual centers and radii (Lab 3 notation)
c1 = centers(:,1); r1 = spread/sqrt(2*log(2));
c2 = centers(:,2); r2 = spread/sqrt(2*log(2));
c3 = centers(:,3); r3 = spread/sqrt(2*log(2));
c4 = centers(:,4); r4 = spread/sqrt(2*log(2));
c5 = centers(:,5); r5 = spread/sqrt(2*log(2));
c6 = centers(:,6); r6 = spread/sqrt(2*log(2));
c7 = centers(:,7); r7 = spread/sqrt(2*log(2));
c8 = centers(:,8); r8 = spread/sqrt(2*log(2));
c9 = centers(:,9); r9 = spread/sqrt(2*log(2));
c10 = centers(:,10); r10 = spread/sqrt(2*log(2));
c11 = centers(:,11); r11 = spread/sqrt(2*log(2));
c12 = centers(:,12); r12 = spread/sqrt(2*log(2));

%% 4. Initialize individual weights and biases
rng(42);

% Output neuron 1 - A
w1_1 = randn(1); w1_2 = randn(1); w1_3 = randn(1); w1_4 = randn(1);
w1_5 = randn(1); w1_6 = randn(1); w1_7 = randn(1); w1_8 = randn(1);
w1_9 = randn(1); w1_10 = randn(1); w1_11 = randn(1); w1_12 = randn(1);
b1 = randn(1);

% Output neuron 2 - B
w2_1 = randn(1); w2_2 = randn(1); w2_3 = randn(1); w2_4 = randn(1);
w2_5 = randn(1); w2_6 = randn(1); w2_7 = randn(1); w2_8 = randn(1);
w2_9 = randn(1); w2_10 = randn(1); w2_11 = randn(1); w2_12 = randn(1);
b2 = randn(1);

% Output neuron 3 - C
w3_1 = randn(1); w3_2 = randn(1); w3_3 = randn(1); w3_4 = randn(1);
w3_5 = randn(1); w3_6 = randn(1); w3_7 = randn(1); w3_8 = randn(1);
w3_9 = randn(1); w3_10 = randn(1); w3_11 = randn(1); w3_12 = randn(1);
b3 = randn(1);

% Output neuron 4 - D
w4_1 = randn(1); w4_2 = randn(1); w4_3 = randn(1); w4_4 = randn(1);
w4_5 = randn(1); w4_6 = randn(1); w4_7 = randn(1); w4_8 = randn(1);
w4_9 = randn(1); w4_10 = randn(1); w4_11 = randn(1); w4_12 = randn(1);
b4 = randn(1);

% Output neuron 5 - E
w5_1 = randn(1); w5_2 = randn(1); w5_3 = randn(1); w5_4 = randn(1);
w5_5 = randn(1); w5_6 = randn(1); w5_7 = randn(1); w5_8 = randn(1);
w5_9 = randn(1); w5_10 = randn(1); w5_11 = randn(1); w5_12 = randn(1);
b5 = randn(1);

% Output neuron 6 - F
w6_1 = randn(1); w6_2 = randn(1); w6_3 = randn(1); w6_4 = randn(1);
w6_5 = randn(1); w6_6 = randn(1); w6_7 = randn(1); w6_8 = randn(1);
w6_9 = randn(1); w6_10 = randn(1); w6_11 = randn(1); w6_12 = randn(1);
b6 = randn(1);

% Output neuron 7 - G
w7_1 = randn(1); w7_2 = randn(1); w7_3 = randn(1); w7_4 = randn(1);
w7_5 = randn(1); w7_6 = randn(1); w7_7 = randn(1); w7_8 = randn(1);
w7_9 = randn(1); w7_10 = randn(1); w7_11 = randn(1); w7_12 = randn(1);
b7 = randn(1);

% Output neuron 8 - H
w8_1 = randn(1); w8_2 = randn(1); w8_3 = randn(1); w8_4 = randn(1);
w8_5 = randn(1); w8_6 = randn(1); w8_7 = randn(1); w8_8 = randn(1);
w8_9 = randn(1); w8_10 = randn(1); w8_11 = randn(1); w8_12 = randn(1);
b8 = randn(1);

% Output neuron 9 - I
w9_1 = randn(1); w9_2 = randn(1); w9_3 = randn(1); w9_4 = randn(1);
w9_5 = randn(1); w9_6 = randn(1); w9_7 = randn(1); w9_8 = randn(1);
w9_9 = randn(1); w9_10 = randn(1); w9_11 = randn(1); w9_12 = randn(1);
b9 = randn(1);

% Output neuron 10 - J
w10_1 = randn(1); w10_2 = randn(1); w10_3 = randn(1); w10_4 = randn(1);
w10_5 = randn(1); w10_6 = randn(1); w10_7 = randn(1); w10_8 = randn(1);
w10_9 = randn(1); w10_10 = randn(1); w10_11 = randn(1); w10_12 = randn(1);
b10 = randn(1);

% Output neuron 11 - K
w11_1 = randn(1); w11_2 = randn(1); w11_3 = randn(1); w11_4 = randn(1);
w11_5 = randn(1); w11_6 = randn(1); w11_7 = randn(1); w11_8 = randn(1);
w11_9 = randn(1); w11_10 = randn(1); w11_11 = randn(1); w11_12 = randn(1);
b11 = randn(1);

%% 5. Training and testing
% During training, update weights after each sample.
% The final two passes evaluate the fixed trained network.
loss = zeros(1,epochs);
for epoch = 1:epochs+2
    if epoch <= epochs
        data = P;
        labels = trainLabels;
        order = randperm(numSamples);
    elseif epoch == epochs+1
        data = P;
        labels = trainLabels;
        order = 1:numSamples;
    else
        data = P_test;
        labels = actualCharacters;
        order = 1:size(P_test,2);
    end
    totalError = 0;
    predictions = repmat(' ',1,numel(labels));
    for i = order
        % Hidden layer: sum of squared differences
        d1 = 0; d2 = 0; d3 = 0; d4 = 0; d5 = 0; d6 = 0;
        d7 = 0; d8 = 0; d9 = 0; d10 = 0; d11 = 0; d12 = 0;
        for f = 1:35
            x = data(f,i);
            d1 = d1 + (x - c1(f))^2;
            d2 = d2 + (x - c2(f))^2;
            d3 = d3 + (x - c3(f))^2;
            d4 = d4 + (x - c4(f))^2;
            d5 = d5 + (x - c5(f))^2;
            d6 = d6 + (x - c6(f))^2;
            d7 = d7 + (x - c7(f))^2;
            d8 = d8 + (x - c8(f))^2;
            d9 = d9 + (x - c9(f))^2;
            d10 = d10 + (x - c10(f))^2;
            d11 = d11 + (x - c11(f))^2;
            d12 = d12 + (x - c12(f))^2;
        end

        % Gaussian radial basis functions
        y1_1 = exp(-d1/(2*r1^2));
        y2_1 = exp(-d2/(2*r2^2));
        y3_1 = exp(-d3/(2*r3^2));
        y4_1 = exp(-d4/(2*r4^2));
        y5_1 = exp(-d5/(2*r5^2));
        y6_1 = exp(-d6/(2*r6^2));
        y7_1 = exp(-d7/(2*r7^2));
        y8_1 = exp(-d8/(2*r8^2));
        y9_1 = exp(-d9/(2*r9^2));
        y10_1 = exp(-d10/(2*r10^2));
        y11_1 = exp(-d11/(2*r11^2));
        y12_1 = exp(-d12/(2*r12^2));

        % Output layer: individual weighted sums
        y1_2 = w1_1*y1_1 + w1_2*y2_1 + w1_3*y3_1 + w1_4*y4_1 + ...
               w1_5*y5_1 + w1_6*y6_1 + w1_7*y7_1 + w1_8*y8_1 + ...
               w1_9*y9_1 + w1_10*y10_1 + w1_11*y11_1 + w1_12*y12_1 + b1;
        y2_2 = w2_1*y1_1 + w2_2*y2_1 + w2_3*y3_1 + w2_4*y4_1 + ...
               w2_5*y5_1 + w2_6*y6_1 + w2_7*y7_1 + w2_8*y8_1 + ...
               w2_9*y9_1 + w2_10*y10_1 + w2_11*y11_1 + w2_12*y12_1 + b2;
        y3_2 = w3_1*y1_1 + w3_2*y2_1 + w3_3*y3_1 + w3_4*y4_1 + ...
               w3_5*y5_1 + w3_6*y6_1 + w3_7*y7_1 + w3_8*y8_1 + ...
               w3_9*y9_1 + w3_10*y10_1 + w3_11*y11_1 + w3_12*y12_1 + b3;
        y4_2 = w4_1*y1_1 + w4_2*y2_1 + w4_3*y3_1 + w4_4*y4_1 + ...
               w4_5*y5_1 + w4_6*y6_1 + w4_7*y7_1 + w4_8*y8_1 + ...
               w4_9*y9_1 + w4_10*y10_1 + w4_11*y11_1 + w4_12*y12_1 + b4;
        y5_2 = w5_1*y1_1 + w5_2*y2_1 + w5_3*y3_1 + w5_4*y4_1 + ...
               w5_5*y5_1 + w5_6*y6_1 + w5_7*y7_1 + w5_8*y8_1 + ...
               w5_9*y9_1 + w5_10*y10_1 + w5_11*y11_1 + w5_12*y12_1 + b5;
        y6_2 = w6_1*y1_1 + w6_2*y2_1 + w6_3*y3_1 + w6_4*y4_1 + ...
               w6_5*y5_1 + w6_6*y6_1 + w6_7*y7_1 + w6_8*y8_1 + ...
               w6_9*y9_1 + w6_10*y10_1 + w6_11*y11_1 + w6_12*y12_1 + b6;
        y7_2 = w7_1*y1_1 + w7_2*y2_1 + w7_3*y3_1 + w7_4*y4_1 + ...
               w7_5*y5_1 + w7_6*y6_1 + w7_7*y7_1 + w7_8*y8_1 + ...
               w7_9*y9_1 + w7_10*y10_1 + w7_11*y11_1 + w7_12*y12_1 + b7;
        y8_2 = w8_1*y1_1 + w8_2*y2_1 + w8_3*y3_1 + w8_4*y4_1 + ...
               w8_5*y5_1 + w8_6*y6_1 + w8_7*y7_1 + w8_8*y8_1 + ...
               w8_9*y9_1 + w8_10*y10_1 + w8_11*y11_1 + w8_12*y12_1 + b8;
        y9_2 = w9_1*y1_1 + w9_2*y2_1 + w9_3*y3_1 + w9_4*y4_1 + ...
               w9_5*y5_1 + w9_6*y6_1 + w9_7*y7_1 + w9_8*y8_1 + ...
               w9_9*y9_1 + w9_10*y10_1 + w9_11*y11_1 + w9_12*y12_1 + b9;
        y10_2 = w10_1*y1_1 + w10_2*y2_1 + w10_3*y3_1 + w10_4*y4_1 + ...
               w10_5*y5_1 + w10_6*y6_1 + w10_7*y7_1 + w10_8*y8_1 + ...
               w10_9*y9_1 + w10_10*y10_1 + w10_11*y11_1 + w10_12*y12_1 + b10;
        y11_2 = w11_1*y1_1 + w11_2*y2_1 + w11_3*y3_1 + w11_4*y4_1 + ...
               w11_5*y5_1 + w11_6*y6_1 + w11_7*y7_1 + w11_8*y8_1 + ...
               w11_9*y9_1 + w11_10*y10_1 + w11_11*y11_1 + w11_12*y12_1 + b11;

        if epoch <= epochs
            % One-hot targets and LMS updates
            t1 = double(labels(i) == 'A');
            e1 = t1 - y1_2;
            w1_1 = w1_1 + eta*e1*y1_1;
            w1_2 = w1_2 + eta*e1*y2_1;
            w1_3 = w1_3 + eta*e1*y3_1;
            w1_4 = w1_4 + eta*e1*y4_1;
            w1_5 = w1_5 + eta*e1*y5_1;
            w1_6 = w1_6 + eta*e1*y6_1;
            w1_7 = w1_7 + eta*e1*y7_1;
            w1_8 = w1_8 + eta*e1*y8_1;
            w1_9 = w1_9 + eta*e1*y9_1;
            w1_10 = w1_10 + eta*e1*y10_1;
            w1_11 = w1_11 + eta*e1*y11_1;
            w1_12 = w1_12 + eta*e1*y12_1;
            b1 = b1 + eta*e1;
            totalError = totalError + e1^2;

            t2 = double(labels(i) == 'B');
            e2 = t2 - y2_2;
            w2_1 = w2_1 + eta*e2*y1_1;
            w2_2 = w2_2 + eta*e2*y2_1;
            w2_3 = w2_3 + eta*e2*y3_1;
            w2_4 = w2_4 + eta*e2*y4_1;
            w2_5 = w2_5 + eta*e2*y5_1;
            w2_6 = w2_6 + eta*e2*y6_1;
            w2_7 = w2_7 + eta*e2*y7_1;
            w2_8 = w2_8 + eta*e2*y8_1;
            w2_9 = w2_9 + eta*e2*y9_1;
            w2_10 = w2_10 + eta*e2*y10_1;
            w2_11 = w2_11 + eta*e2*y11_1;
            w2_12 = w2_12 + eta*e2*y12_1;
            b2 = b2 + eta*e2;
            totalError = totalError + e2^2;

            t3 = double(labels(i) == 'C');
            e3 = t3 - y3_2;
            w3_1 = w3_1 + eta*e3*y1_1;
            w3_2 = w3_2 + eta*e3*y2_1;
            w3_3 = w3_3 + eta*e3*y3_1;
            w3_4 = w3_4 + eta*e3*y4_1;
            w3_5 = w3_5 + eta*e3*y5_1;
            w3_6 = w3_6 + eta*e3*y6_1;
            w3_7 = w3_7 + eta*e3*y7_1;
            w3_8 = w3_8 + eta*e3*y8_1;
            w3_9 = w3_9 + eta*e3*y9_1;
            w3_10 = w3_10 + eta*e3*y10_1;
            w3_11 = w3_11 + eta*e3*y11_1;
            w3_12 = w3_12 + eta*e3*y12_1;
            b3 = b3 + eta*e3;
            totalError = totalError + e3^2;

            t4 = double(labels(i) == 'D');
            e4 = t4 - y4_2;
            w4_1 = w4_1 + eta*e4*y1_1;
            w4_2 = w4_2 + eta*e4*y2_1;
            w4_3 = w4_3 + eta*e4*y3_1;
            w4_4 = w4_4 + eta*e4*y4_1;
            w4_5 = w4_5 + eta*e4*y5_1;
            w4_6 = w4_6 + eta*e4*y6_1;
            w4_7 = w4_7 + eta*e4*y7_1;
            w4_8 = w4_8 + eta*e4*y8_1;
            w4_9 = w4_9 + eta*e4*y9_1;
            w4_10 = w4_10 + eta*e4*y10_1;
            w4_11 = w4_11 + eta*e4*y11_1;
            w4_12 = w4_12 + eta*e4*y12_1;
            b4 = b4 + eta*e4;
            totalError = totalError + e4^2;

            t5 = double(labels(i) == 'E');
            e5 = t5 - y5_2;
            w5_1 = w5_1 + eta*e5*y1_1;
            w5_2 = w5_2 + eta*e5*y2_1;
            w5_3 = w5_3 + eta*e5*y3_1;
            w5_4 = w5_4 + eta*e5*y4_1;
            w5_5 = w5_5 + eta*e5*y5_1;
            w5_6 = w5_6 + eta*e5*y6_1;
            w5_7 = w5_7 + eta*e5*y7_1;
            w5_8 = w5_8 + eta*e5*y8_1;
            w5_9 = w5_9 + eta*e5*y9_1;
            w5_10 = w5_10 + eta*e5*y10_1;
            w5_11 = w5_11 + eta*e5*y11_1;
            w5_12 = w5_12 + eta*e5*y12_1;
            b5 = b5 + eta*e5;
            totalError = totalError + e5^2;

            t6 = double(labels(i) == 'F');
            e6 = t6 - y6_2;
            w6_1 = w6_1 + eta*e6*y1_1;
            w6_2 = w6_2 + eta*e6*y2_1;
            w6_3 = w6_3 + eta*e6*y3_1;
            w6_4 = w6_4 + eta*e6*y4_1;
            w6_5 = w6_5 + eta*e6*y5_1;
            w6_6 = w6_6 + eta*e6*y6_1;
            w6_7 = w6_7 + eta*e6*y7_1;
            w6_8 = w6_8 + eta*e6*y8_1;
            w6_9 = w6_9 + eta*e6*y9_1;
            w6_10 = w6_10 + eta*e6*y10_1;
            w6_11 = w6_11 + eta*e6*y11_1;
            w6_12 = w6_12 + eta*e6*y12_1;
            b6 = b6 + eta*e6;
            totalError = totalError + e6^2;

            t7 = double(labels(i) == 'G');
            e7 = t7 - y7_2;
            w7_1 = w7_1 + eta*e7*y1_1;
            w7_2 = w7_2 + eta*e7*y2_1;
            w7_3 = w7_3 + eta*e7*y3_1;
            w7_4 = w7_4 + eta*e7*y4_1;
            w7_5 = w7_5 + eta*e7*y5_1;
            w7_6 = w7_6 + eta*e7*y6_1;
            w7_7 = w7_7 + eta*e7*y7_1;
            w7_8 = w7_8 + eta*e7*y8_1;
            w7_9 = w7_9 + eta*e7*y9_1;
            w7_10 = w7_10 + eta*e7*y10_1;
            w7_11 = w7_11 + eta*e7*y11_1;
            w7_12 = w7_12 + eta*e7*y12_1;
            b7 = b7 + eta*e7;
            totalError = totalError + e7^2;

            t8 = double(labels(i) == 'H');
            e8 = t8 - y8_2;
            w8_1 = w8_1 + eta*e8*y1_1;
            w8_2 = w8_2 + eta*e8*y2_1;
            w8_3 = w8_3 + eta*e8*y3_1;
            w8_4 = w8_4 + eta*e8*y4_1;
            w8_5 = w8_5 + eta*e8*y5_1;
            w8_6 = w8_6 + eta*e8*y6_1;
            w8_7 = w8_7 + eta*e8*y7_1;
            w8_8 = w8_8 + eta*e8*y8_1;
            w8_9 = w8_9 + eta*e8*y9_1;
            w8_10 = w8_10 + eta*e8*y10_1;
            w8_11 = w8_11 + eta*e8*y11_1;
            w8_12 = w8_12 + eta*e8*y12_1;
            b8 = b8 + eta*e8;
            totalError = totalError + e8^2;

            t9 = double(labels(i) == 'I');
            e9 = t9 - y9_2;
            w9_1 = w9_1 + eta*e9*y1_1;
            w9_2 = w9_2 + eta*e9*y2_1;
            w9_3 = w9_3 + eta*e9*y3_1;
            w9_4 = w9_4 + eta*e9*y4_1;
            w9_5 = w9_5 + eta*e9*y5_1;
            w9_6 = w9_6 + eta*e9*y6_1;
            w9_7 = w9_7 + eta*e9*y7_1;
            w9_8 = w9_8 + eta*e9*y8_1;
            w9_9 = w9_9 + eta*e9*y9_1;
            w9_10 = w9_10 + eta*e9*y10_1;
            w9_11 = w9_11 + eta*e9*y11_1;
            w9_12 = w9_12 + eta*e9*y12_1;
            b9 = b9 + eta*e9;
            totalError = totalError + e9^2;

            t10 = double(labels(i) == 'J');
            e10 = t10 - y10_2;
            w10_1 = w10_1 + eta*e10*y1_1;
            w10_2 = w10_2 + eta*e10*y2_1;
            w10_3 = w10_3 + eta*e10*y3_1;
            w10_4 = w10_4 + eta*e10*y4_1;
            w10_5 = w10_5 + eta*e10*y5_1;
            w10_6 = w10_6 + eta*e10*y6_1;
            w10_7 = w10_7 + eta*e10*y7_1;
            w10_8 = w10_8 + eta*e10*y8_1;
            w10_9 = w10_9 + eta*e10*y9_1;
            w10_10 = w10_10 + eta*e10*y10_1;
            w10_11 = w10_11 + eta*e10*y11_1;
            w10_12 = w10_12 + eta*e10*y12_1;
            b10 = b10 + eta*e10;
            totalError = totalError + e10^2;

            t11 = double(labels(i) == 'K');
            e11 = t11 - y11_2;
            w11_1 = w11_1 + eta*e11*y1_1;
            w11_2 = w11_2 + eta*e11*y2_1;
            w11_3 = w11_3 + eta*e11*y3_1;
            w11_4 = w11_4 + eta*e11*y4_1;
            w11_5 = w11_5 + eta*e11*y5_1;
            w11_6 = w11_6 + eta*e11*y6_1;
            w11_7 = w11_7 + eta*e11*y7_1;
            w11_8 = w11_8 + eta*e11*y8_1;
            w11_9 = w11_9 + eta*e11*y9_1;
            w11_10 = w11_10 + eta*e11*y10_1;
            w11_11 = w11_11 + eta*e11*y11_1;
            w11_12 = w11_12 + eta*e11*y12_1;
            b11 = b11 + eta*e11;
            totalError = totalError + e11^2;

        else
            % Choose the output with the largest score
            outputs = [y1_2,y2_2,y3_2,y4_2,y5_2,y6_2,y7_2,y8_2,y9_2,y10_2,y11_2];
            [~,index] = max(outputs);
            predictions(i) = letters(index);
        end
    end
    if epoch <= epochs
        loss(epoch) = totalError/(11*numSamples);
    elseif epoch == epochs+1
        trainingAccuracy = 100*mean(predictions == labels);
    else
        testingAccuracy = 100*mean(predictions == labels);
        predictedCharacters = predictions;
    end
end

%% 6. Display results
fprintf('Training accuracy: %.2f%%\n',trainingAccuracy);
fprintf('Testing accuracy: %.2f%%\n',testingAccuracy);
startIndex = 1;
for r = 1:numel(actualWords)
    lastIndex = startIndex + testCounts(r)-1;
    fprintf('Expected: %s | Recognized: %s\n', ...
        actualWords{r}, predictedCharacters(startIndex:lastIndex));
    startIndex = lastIndex+1;
end
figure;
plot(1:epochs,loss);
xlabel('Epoch'); ylabel('Mean squared error');
title('Manual RBF training'); grid on;
function [features, rowCounts] = extract_features(imageName)
% Extract 35 foreground-density features per handwritten character.
image = imread(imageName);
figure; imshow(image); title(['Original: ', imageName]);
if size(image,3)==3
    grayImage = rgb2gray(image);
else
    grayImage = image;
end
binaryImage = bwareaopen(~imbinarize(grayImage),10);
figure; imshow(binaryImage); title('Binary Image');
rowEdges = diff([false; any(binaryImage,2); false]);
rowStart = find(rowEdges==1);
rowEnd = find(rowEdges==-1)-1;
numberOfRows = numel(rowStart);
assert(numberOfRows > 0, 'No handwritten rows detected.');
characters = {};
rowCounts = zeros(1,numberOfRows);
for r = 1:numberOfRows
    rowImage = binaryImage(rowStart(r):rowEnd(r),:);
    columnEdges = diff([false, any(rowImage,1), false]);
    columnStart = find(columnEdges==1);
    columnEnd = find(columnEdges==-1)-1;
    rowCounts(r) = numel(columnStart);
    for c = 1:rowCounts(r)
        character = rowImage(:,columnStart(c):columnEnd(c));
        [y,x] = find(character);
        character = character(min(y):max(y),min(x):max(x));
        characters{end+1} = imresize(character,[70 50],'nearest');
    end
end
features = zeros(35,numel(characters));
for k = 1:numel(characters)
    character = characters{k};
    featureIndex = 1;
    for r = 1:7
        for c = 1:5
            block = character((r-1)*10+1:r*10,(c-1)*10+1:c*10);
            features(featureIndex,k) = mean(block(:));
            featureIndex = featureIndex+1;
        end
    end
end
figure('Name',['Segmented Characters: ',imageName]);
numberOfColumns = max(rowCounts);
k = 1;
for r = 1:numberOfRows
    for c = 1:rowCounts(r)
        subplot(numberOfRows,numberOfColumns,(r-1)*numberOfColumns+c);
        imshow(characters{k}); title(num2str(k)); k=k+1;
    end
end
fprintf('\nImage: %s\nDetected rows: %d\nDetected characters: %d\n',imageName,numberOfRows,size(features,2));
end
