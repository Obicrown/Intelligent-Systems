
%% Setup
% Network structure 05
% Input: 2 inputs
% Layer 1: 4 neurons, tanh
% Layer 2: 2 neurons, sigmoid

%% Clear
clear; clc; close all;

%% Training data (10 examples)

x1 = [0 0 0 1 1 1 0 0 1 1];
x2 = [0 1 0 1 0 1 0 1 1 0];

% Desired outputs / target
t1 = [0 1 0 0 1 0 0 1 0 1];
t2 = [1 0 1 1 0 1 1 0 1 0];

%% Test data (10 examples)

x1test = [0.1 0.1 0.9 0.9 0.1 0.1 0.9 0.9 0.1 0.1];
x2test = [0.1 0.9 0.1 0.9 0.1 0.9 0.1 0.9 0.1 0.9];

% Desired test outputs
t1test = [0 1 1 0 0 1 1 0 0 1];
t2test = [1 0 0 1 1 0 0 1 1 0];

%% Learning rate
eta = 0.5;

%% Randomly assign weights and biases

% Layer 1
w11_1 = randn(1);
w21_1 = randn(1);
w31_1 = randn(1);
w41_1 = randn(1);

w12_1 = randn(1);
w22_1 = randn(1);
w32_1 = randn(1);
w42_1 = randn(1);

b1_1 = randn(1);
b2_1 = randn(1);
b3_1 = randn(1);
b4_1 = randn(1);

% Layer 2
w11_2 = randn(1);
w21_2 = randn(1);

w12_2 = randn(1);
w22_2 = randn(1);

w13_2 = randn(1);
w23_2 = randn(1);

w14_2 = randn(1);
w24_2 = randn(1);

b1_2 = randn(1);
b2_2 = randn(1);

%% Training

for i = 1:10000
    for n = 1:length(x1)

        %% Weighted sums and outputs

        % Layer 1: tanh
        v1_1 = w11_1*x1(n) + w12_1*x2(n) + b1_1;
        y1_1 = tanh(v1_1);

        v2_1 = w21_1*x1(n) + w22_1*x2(n) + b2_1;
        y2_1 = tanh(v2_1);

        v3_1 = w31_1*x1(n) + w32_1*x2(n) + b3_1;
        y3_1 = tanh(v3_1);

        v4_1 = w41_1*x1(n) + w42_1*x2(n) + b4_1;
        y4_1 = tanh(v4_1);


        % Layer 2: sigmoid
        v1_2 = w11_2*y1_1 + w12_2*y2_1 ...
             + w13_2*y3_1 + w14_2*y4_1 + b1_2;

        y1_2 = 1/(1 + exp(-v1_2));

        v2_2 = w21_2*y1_1 + w22_2*y2_1 ...
             + w23_2*y3_1 + w24_2*y4_1 + b2_2;

        y2_2 = 1/(1 + exp(-v2_2));


        %% Calculate errors

        e1 = t1(n) - y1_2;
        e2 = t2(n) - y2_2;

        % Cost function
        % E = 0.5*(e1^2 + e2^2);


        %% Local gradients
        % gd = delta

        % Layer 2: sigmoid
        gd1_2 = e1 * exp(-v1_2)/(1 + exp(-v1_2))^2;
        gd2_2 = e2 * exp(-v2_2)/(1 + exp(-v2_2))^2;


        % Layer 1: tanh
        gd1_1 = (w11_2*gd1_2 + w21_2*gd2_2) ...
              * (1 - (tanh(v1_1))^2);

        gd2_1 = (w12_2*gd1_2 + w22_2*gd2_2) ...
              * (1 - (tanh(v2_1))^2);

        gd3_1 = (w13_2*gd1_2 + w23_2*gd2_2) ...
              * (1 - (tanh(v3_1))^2);

        gd4_1 = (w14_2*gd1_2 + w24_2*gd2_2) ...
              * (1 - (tanh(v4_1))^2);


        %% Update parameters
        % w = w + eta * gd * INPUT
        % b = b + eta * gd

        % Layer 1: weights connected to x1
        w11_1 = w11_1 + eta*gd1_1*x1(n);
        w21_1 = w21_1 + eta*gd2_1*x1(n);
        w31_1 = w31_1 + eta*gd3_1*x1(n);
        w41_1 = w41_1 + eta*gd4_1*x1(n);

        % Layer 1: weights connected to x2
        w12_1 = w12_1 + eta*gd1_1*x2(n);
        w22_1 = w22_1 + eta*gd2_1*x2(n);
        w32_1 = w32_1 + eta*gd3_1*x2(n);
        w42_1 = w42_1 + eta*gd4_1*x2(n);

        % Layer 1: biases
        b1_1 = b1_1 + eta*gd1_1;
        b2_1 = b2_1 + eta*gd2_1;
        b3_1 = b3_1 + eta*gd3_1;
        b4_1 = b4_1 + eta*gd4_1;


        % Layer 2: weights connected to y1_1
        w11_2 = w11_2 + eta*gd1_2*y1_1;
        w21_2 = w21_2 + eta*gd2_2*y1_1;

        % Layer 2: weights connected to y2_1
        w12_2 = w12_2 + eta*gd1_2*y2_1;
        w22_2 = w22_2 + eta*gd2_2*y2_1;

        % Layer 2: weights connected to y3_1
        w13_2 = w13_2 + eta*gd1_2*y3_1;
        w23_2 = w23_2 + eta*gd2_2*y3_1;

        % Layer 2: weights connected to y4_1
        w14_2 = w14_2 + eta*gd1_2*y4_1;
        w24_2 = w24_2 + eta*gd2_2*y4_1;

        % Layer 2: biases
        b1_2 = b1_2 + eta*gd1_2;
        b2_2 = b2_2 + eta*gd2_2;

    end
end


%% Evaluate using training data

y_train1 = zeros(1, length(x1));
y_train2 = zeros(1, length(x1));

for n = 1:length(x1)

    % Layer 1: tanh
    v1_1 = w11_1*x1(n) + w12_1*x2(n) + b1_1;
    y1_1 = tanh(v1_1);

    v2_1 = w21_1*x1(n) + w22_1*x2(n) + b2_1;
    y2_1 = tanh(v2_1);

    v3_1 = w31_1*x1(n) + w32_1*x2(n) + b3_1;
    y3_1 = tanh(v3_1);

    v4_1 = w41_1*x1(n) + w42_1*x2(n) + b4_1;
    y4_1 = tanh(v4_1);


    % Layer 2: sigmoid
    v1_2 = w11_2*y1_1 + w12_2*y2_1 ...
         + w13_2*y3_1 + w14_2*y4_1 + b1_2;

    y1_2 = 1/(1 + exp(-v1_2));

    v2_2 = w21_2*y1_1 + w22_2*y2_1 ...
         + w23_2*y3_1 + w24_2*y4_1 + b2_2;

    y2_2 = 1/(1 + exp(-v2_2));


    % Store training outputs
    y_train1(n) = y1_2;
    y_train2(n) = y2_2;

end


%% Evaluate using test data

y_test1 = zeros(1, length(x1test));
y_test2 = zeros(1, length(x1test));

for n = 1:length(x1test)

    % Layer 1: tanh
    v1_1 = w11_1*x1test(n) + w12_1*x2test(n) + b1_1;
    y1_1 = tanh(v1_1);

    v2_1 = w21_1*x1test(n) + w22_1*x2test(n) + b2_1;
    y2_1 = tanh(v2_1);

    v3_1 = w31_1*x1test(n) + w32_1*x2test(n) + b3_1;
    y3_1 = tanh(v3_1);

    v4_1 = w41_1*x1test(n) + w42_1*x2test(n) + b4_1;
    y4_1 = tanh(v4_1);


    % Layer 2: sigmoid
    v1_2 = w11_2*y1_1 + w12_2*y2_1 ...
         + w13_2*y3_1 + w14_2*y4_1 + b1_2;

    y1_2 = 1/(1 + exp(-v1_2));

    v2_2 = w21_2*y1_1 + w22_2*y2_1 ...
         + w23_2*y3_1 + w24_2*y4_1 + b2_2;

    y2_2 = 1/(1 + exp(-v2_2));


    % Store test outputs
    y_test1(n) = y1_2;
    y_test2(n) = y2_2;

end


%% Errors using mean square error

fprintf('Output 1 Training MSE\t= %.3e\n', ...
    mean((t1 - y_train1).^2));

fprintf('Output 1 Test MSE\t= %.3e\n', ...
    mean((t1test - y_test1).^2));

fprintf('Output 2 Training MSE\t= %.3e\n', ...
    mean((t2 - y_train2).^2));

fprintf('Output 2 Test MSE\t= %.3e\n', ...
    mean((t2test - y_test2).^2));


%% Display results

disp('Training results:');

disp(table(x1', x2', t1', y_train1', t2', y_train2', ...
    'VariableNames', ...
    {'x1','x2','t1','y1','t2','y2'}));

disp('Test results:');

disp(table(x1test', x2test', t1test', y_test1', ...
    t2test', y_test2', ...
    'VariableNames', ...
    {'x1','x2','t1','y1','t2','y2'}));


%% Plot output neuron 1

figure;

plot(1:length(t1), t1, 'b-x');
hold on;

plot(1:length(y_train1), y_train1, 'r-o');

plot(1:length(t1test), t1test, 'gs');

plot(1:length(y_test1), y_test1, 'm--o');

legend('Training data (t1)', ...
       'MLP training output', ...
       'Test data (t1test)', ...
       'MLP test output', ...
       'Location', 'best');

xlabel('Sample number');
ylabel('Output');
title('Output Neuron 1');
grid on;
hold off;


%% Plot output neuron 2

figure;

plot(1:length(t2), t2, 'b-x');
hold on;

plot(1:length(y_train2), y_train2, 'r-o');

plot(1:length(t2test), t2test, 'gs');

plot(1:length(y_test2), y_test2, 'm--o');

legend('Training data (t2)', ...
       'MLP training output', ...
       'Test data (t2test)', ...
       'MLP test output', ...
       'Location', 'best');

xlabel('Sample number');
ylabel('Output');
title('Output Neuron 2');
grid on;
hold off;
