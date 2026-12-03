% IS Lab 3: Radial Basis Function network approximator
% Structure: 1 input -> 2 Gaussian RBF neurons -> 1 linear output
clear; clc; close all;

%% Training data (20 examples)
x = 0.1:1/22:1;
d = ((1 + 0.6*sin(2*pi*x/0.7)) + 0.3*sin(2*pi*x))/2;
plot(x, d, 'b-x');
hold on;

%% Test data
xtest = (0.1 + 1/44):1/22:1;
dtest = ((1 + 0.6*sin(2*pi*xtest/0.7)) + 0.3*sin(2*pi*xtest))/2;

%% RBF centers and radii => selected manually
c1 = 0.2;   r1 = 0.15;
c2 = 0.9;   r2 = 0.15;

%% Output layer (initial weights)
rng(1); % reproducible initial weights
w1 = rand(1);
w2 = rand(1);
b1 = rand(1);

%% learning rate
eta = 0.1;

%% ================= MAIN TASK =================
% centers and radii fixed, only w1, w2, w0 are trained (perceptron/LMS rule)
for i = 1:20000
    for j = 1:length(x)
        % Gaussian radial basis fxn
        y1_1 = exp(-(x(j)-c1)^2 / (2*r1^2));
        y2_1 = exp(-(x(j)-c2)^2 / (2*r2^2));

        % output layer = linear fxn
        y1_2 = w1*y1_1 + w2*y2_1 + b1;
        y = y1_2;

        % error
        e = d(j) - y;

        % update output layer weights
        w1 = w1 + eta * e * y1_1;
        w2 = w2 + eta * e * y2_1;
        b1 = b1 + eta * e;
    end
end

%% network output on training and test data
y_new  = zeros(1, length(x));
for i = 1:length(x)
    y1_1 = exp(-(x(i)-c1)^2 / (2*r1^2));
    y2_1 = exp(-(x(i)-c2)^2 / (2*r2^2));
    y_new(i) = w1*y1_1 + w2*y2_1 + b1;
end

y_test = zeros(1, length(xtest));
for i = 1:length(xtest)
    y1_1 = exp(-(xtest(i)-c1)^2 / (2*r1^2));
    y2_1 = exp(-(xtest(i)-c2)^2 / (2*r2^2));
    y_test(i) = w1*y1_1 + w2*y2_1 + b1;
end

%% errors using mean square error
fprintf('--- Main task (fixed c, r) ---\n');
fprintf('w1 = %.4f, w2 = %.4f, w0 = %.4f\n', w1, w2, b1);
fprintf('Training MSE\t= %.3e\n', mean((d - y_new).^2));
fprintf('Test MSE\t= %.3e\n', mean((dtest - y_test).^2));

%% plot
plot(x, y_new, 'r')
plot(xtest, dtest, 'gs')
plot(xtest, y_test, 'm--o')
legend('Training data (d)', 'RBF output on training data (y\_new)', ...
       'Test data', 'RBF output on test data', 'Location', 'best');
xlabel('x');
ylabel('y');
grid on;
hold off;