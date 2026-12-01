
% IS Lab 2: Multi-Layer Perceptron approximator trained with Back-propagation
% Structure: 1 input -> 6 tanh hidden neurons -> 1 linear output
clear; clc; close all;

%% Training data (20 examples)
x = 0.1:1/22:1;
d = ((1 + 0.6*sin(2*pi*x/0.7)) + 0.3*sin(2*pi*x))/2;
plot(x, d, 'b-x');
hold on;

%% Test data 
xtest = (0.1 + 1/44):1/22:1;
dtest = ((1 + 0.6*sin(2*pi*xtest/0.7)) + 0.3*sin(2*pi*xtest))/2;

%% hidden layer
rng(1);                 % reproducible initial weights
w11_1 = rand(1);  b1_1 = rand(1);
w21_1 = rand(1);  b2_1 = rand(1);
w31_1 = rand(1);  b3_1 = rand(1);
w41_1 = rand(1);  b4_1 = rand(1);
w51_1 = rand(1);  b5_1 = rand(1);
w61_1 = rand(1);  b6_1 = rand(1);

%% Output layer
w11_2 = rand(1);
w12_2 = rand(1);
w13_2 = rand(1);
w14_2 = rand(1);
w15_2 = rand(1);
w16_2 = rand(1);
b1_2  = rand(1);

%% learning rate
eta = 0.1;

%% training
for i = 1:20000
    for j = 1:length(x)
        % weighted sums of hidden layer
        v1_1 = w11_1 * x(j) + b1_1;
        v2_1 = w21_1 * x(j) + b2_1;
        v3_1 = w31_1 * x(j) + b3_1;
        v4_1 = w41_1 * x(j) + b4_1;
        v5_1 = w51_1 * x(j) + b5_1;
        v6_1 = w61_1 * x(j) + b6_1;

        % activation function
        y1_1 = tanh(v1_1);
        y2_1 = tanh(v2_1);
        y3_1 = tanh(v3_1);
        y4_1 = tanh(v4_1);
        y5_1 = tanh(v5_1);
        y6_1 = tanh(v6_1);

        % output layer
        v1_2 = w11_2*y1_1 + w12_2*y2_1 + w13_2*y3_1 ...
            + w14_2*y4_1 + w15_2*y5_1 + w16_2*y6_1 + b1_2;
        y1_2 = v1_2;

        % output
        y = y1_2;

        % error
        e = d(j) - y;

        % local gradients
        delta1_2 = e;
        delta1_1 = delta1_2 * w11_2 * (1 - tanh(v1_1)^2);
        delta2_1 = delta1_2 * w12_2 * (1 - tanh(v2_1)^2);
        delta3_1 = delta1_2 * w13_2 * (1 - tanh(v3_1)^2);
        delta4_1 = delta1_2 * w14_2 * (1 - tanh(v4_1)^2);
        delta5_1 = delta1_2 * w15_2 * (1 - tanh(v5_1)^2);
        delta6_1 = delta1_2 * w16_2 * (1 - tanh(v6_1)^2);

        % update output layer weights
        w11_2 = w11_2 + eta * delta1_2 * y1_1;
        w12_2 = w12_2 + eta * delta1_2 * y2_1;
        w13_2 = w13_2 + eta * delta1_2 * y3_1;
        w14_2 = w14_2 + eta * delta1_2 * y4_1;
        w15_2 = w15_2 + eta * delta1_2 * y5_1;
        w16_2 = w16_2 + eta * delta1_2 * y6_1;
        b1_2  = b1_2  + eta * delta1_2;

        % update hidden layer weights
        w11_1 = w11_1 + eta * delta1_1 * x(j);   b1_1 = b1_1 + eta * delta1_1;
        w21_1 = w21_1 + eta * delta2_1 * x(j);   b2_1 = b2_1 + eta * delta2_1;
        w31_1 = w31_1 + eta * delta3_1 * x(j);   b3_1 = b3_1 + eta * delta3_1;
        w41_1 = w41_1 + eta * delta4_1 * x(j);   b4_1 = b4_1 + eta * delta4_1;
        w51_1 = w51_1 + eta * delta5_1 * x(j);   b5_1 = b5_1 + eta * delta5_1;
        w61_1 = w61_1 + eta * delta6_1 * x(j);   b6_1 = b6_1 + eta * delta6_1;
    end
end

%% network output on the training data
y_new = zeros(1, length(x));
for i = 1:length(x)
    % weighted sum
    v1_1 = w11_1 * x(i) + b1_1;
    v2_1 = w21_1 * x(i) + b2_1;
    v3_1 = w31_1 * x(i) + b3_1;
    v4_1 = w41_1 * x(i) + b4_1;
    v5_1 = w51_1 * x(i) + b5_1;
    v6_1 = w61_1 * x(i) + b6_1;

    % activation function of hidden layer
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    y5_1 = tanh(v5_1);
    y6_1 = tanh(v6_1);

    % weighted sum of hidden layer output
    v1_2 = w11_2*y1_1 + w12_2*y2_1 + w13_2*y3_1 ...
         + w14_2*y4_1 + w15_2*y5_1 + w16_2*y6_1 + b1_2;
    y1_2 = v1_2;

    % output
    y_new(i) = y1_2;
end

%% network output on the test data (never used for training)
y_test = zeros(1, length(xtest));
for i = 1:length(xtest)
    v1_1 = w11_1 * xtest(i) + b1_1;
    v2_1 = w21_1 * xtest(i) + b2_1;
    v3_1 = w31_1 * xtest(i) + b3_1;
    v4_1 = w41_1 * xtest(i) + b4_1;
    v5_1 = w51_1 * xtest(i) + b5_1;
    v6_1 = w61_1 * xtest(i) + b6_1;
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    y5_1 = tanh(v5_1);
    y6_1 = tanh(v6_1);
    v1_2 = w11_2*y1_1 + w12_2*y2_1 + w13_2*y3_1 + w14_2*y4_1 + w15_2*y5_1 + w16_2*y6_1 + b1_2;
    y_test(i) = v1_2;
end

%% errors using mean square error
fprintf('Training MSE\t= %.3e\n', mean((d - y_new ).^2));
fprintf('Test MSE\t= %.3e\n', mean((dtest - y_test).^2));

%% plot
plot(x, y_new, 'r')
plot(xtest, dtest, 'gs')
plot(xtest, y_test, 'm--o')
legend('Training data (d)', 'MLP output on training data (y\_new)', ...
       'Test data', 'MLP output on test data', 'Location', 'best');
xlabel('x'); 
ylabel('y'); 
grid on;
hold off