% IS Lab 2: Multi-Layer Perceptron approximator trained with Back-propagation
% Structure: 1 input -> K tanh hidden neurons -> 1 linear output
clear; clc; close all;

%% Training data (20 examples)
x = 0.1:1/22:1;
y = ((1 + 0.6*sin(2*pi*x/0.7)) + 0.3*sin(2*pi*x))/2;
N = length(x);

%% Network parameters
K = 6;          % hidden neurons (allowed range: 4-8)
eta = 0.05;       % learning rate
maxEpochs = 20000;
goal = 1e-5;      % stop when MSE falls below this

rng(1);           % reproducible initial weights
w1 = randn(K,1)*0.5;   % input -> hidden weights
b1 = randn(K,1)*0.5;   % hidden biases
w2 = randn(1,K)*0.5;   % hidden -> output weights
b2 = randn(1)*0.5;     % output bias

%% Training (online back-propagation)
mseHistory = zeros(maxEpochs,1);
for ep = 1:maxEpochs
    %eta = 0.1 * (1 - 0.95*ep/maxEpochs);   % goes from 0.1 down to about 0.005
    for i = randperm(N)
        xi = x(i);

        % forward pass
        h = tanh(w1*xi + b1);      % hidden outputs (Kx1)
        yhat = w2*h + b2;             % linear output

        % error and local gradients
        e = y(i) - yhat;
        delta2 = e;                           % linear output neuron
        delta1 = (w2' * delta2) .* (1 - h.^2); % tanh derivative

        % weight updates
        w2 = w2 + eta*delta2*h';
        b2 = b2 + eta*delta2;
        w1 = w1 + eta*delta1*xi;
        b1 = b1 + eta*delta1;
    end

    % MSE over the whole training set after this epoch
    yAll = w2*tanh(w1*x + b1) + b2;
    mseHistory(ep) = mean((y - yAll).^2);
    if mseHistory(ep) < goal
        mseHistory = mseHistory(1:ep);
        break;
    end
end
fprintf('Stopped after %d epochs, MSE = %.3e\n', length(mseHistory), mseHistory(end));

%% Results
xt = 0:0.01:1;                          % dense grid to check generalization
yt = ((1 + 0.6*sin(2*pi*xt/0.7)) + 0.3*sin(2*pi*xt))/2;
yn = w2*tanh(w1*xt + b1) + b2;

figure;
subplot(2,1,1);
plot(xt, yt, 'b-', x, y, 'ko', xt, yn, 'r--', 'LineWidth', 1.2);
legend('Target function', 'Training points', 'MLP output', 'Location', 'best');
xlabel('x'); ylabel('y'); title('MLP approximation'); grid on;

subplot(2,1,2);
semilogy(mseHistory);
xlabel('Epoch'); ylabel('MSE'); title('Training error'); grid on;

%% Final parameters
disp('w1 ='); disp(w1');
disp('b1 ='); disp(b1');
disp('w2 ='); disp(w2);
disp('b2 ='); disp(b2);