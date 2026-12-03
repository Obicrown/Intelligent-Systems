% IS Lab 3: Radial Basis Function network approximator
% Structure: 1 input -> 2 Gaussian RBF neurons -> 1 linear output
clear; clc; close all;

%% Training data (20 examples)
x = 0.1:1/22:1;
d = ((1 + 0.6*sin(2*pi*x/0.7)) + 0.3*sin(2*pi*x))/2;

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
% centers and radii fixed, only w1, w2, b1 are trained (perceptron/LMS rule)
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


%% ================= ADDITIONAL TASK =================
% gradient descent: c1, c2, r1, r2 are updated together with w1, w2, b1
c1a = c1; 
r1a = r1; 
c2a = c2; 
r2a = r2;

rng(1);
w1a = rand(1); 
w2a = rand(1); 
b1a = rand(1);
eta_c = 0.01; % learning rate for centers and radii

for i = 1:20000
    for j = 1:length(x)
        y1_1 = exp(-(x(j)-c1a)^2 / (2*r1a^2));
        y2_1 = exp(-(x(j)-c2a)^2 / (2*r2a^2));

        y1_2 = w1a*y1_1 + w2a*y2_1 + b1a;
        y = y1_2;
        e = d(j) - y;

        % update centers and radii (use old w1a, w2a)
        dc1 = eta_c * e * w1a * y1_1 * (x(j)-c1a)   / r1a^2;
        dr1 = eta_c * e * w1a * y1_1 * (x(j)-c1a)^2 / r1a^3;
        dc2 = eta_c * e * w2a * y2_1 * (x(j)-c2a)   / r2a^2;
        dr2 = eta_c * e * w2a * y2_1 * (x(j)-c2a)^2 / r2a^3;

        % update output layer weights
        w1a = w1a + eta * e * y1_1;
        w2a = w2a + eta * e * y2_1;
        b1a = b1a + eta * e;

        % apply center / radius updates
        c1a = c1a + dc1;  r1a = r1a + dr1;
        c2a = c2a + dc2;  r2a = r2a + dr2;
    end
end

y_new2 = zeros(1, length(x));
for i = 1:length(x)
    y_new2(i) = w1a*exp(-(x(i)-c1a)^2/(2*r1a^2)) ...
              + w2a*exp(-(x(i)-c2a)^2/(2*r2a^2)) + b1a;
end
y_test2 = zeros(1, length(xtest));
for i = 1:length(xtest)
    y_test2(i) = w1a*exp(-(xtest(i)-c1a)^2/(2*r1a^2)) ...
               + w2a*exp(-(xtest(i)-c2a)^2/(2*r2a^2)) + b1a;
end

fprintf('--- Additional task (c, r trained) ---\n');
fprintf('c1 = %.4f, r1 = %.4f, c2 = %.4f, r2 = %.4f\n', c1a, r1a, c2a, r2a);
fprintf('w1 = %.4f, w2 = %.4f, w0 = %.4f\n', w1a, w2a, b1a);
fprintf('Training MSE\t= %.3e\n', mean((d - y_new2).^2));
fprintf('Test MSE\t= %.3e\n', mean((dtest - y_test2).^2));

%% plot
xx = 0.1:0.003:1;
figure;
subplot(1,2,1);
plot(x, d, 'b-x'); hold on;
plot(xtest, dtest, 'gs');
plot(x, y_new, 'r');
plot(xtest, y_test, 'm--o');
legend('Training data (d)', 'Test data', 'RBF output on training data', ...
       'RBF output on test data', 'Location', 'best');
title('Main task: fixed c, r'); xlabel('x'); ylabel('y'); grid on; hold off;

subplot(1,2,2);
plot(x, d, 'b-x'); hold on;
plot(xtest, dtest, 'gs');
plot(x, y_new2, 'r');
plot(xtest, y_test2, 'm--o');
legend('Training data (d)', 'Test data', 'RBF output on training data', ...
       'RBF output on test data', 'Location', 'best');
title('Additional task: c, r trained'); xlabel('x'); ylabel('y'); grid on; hold off;
