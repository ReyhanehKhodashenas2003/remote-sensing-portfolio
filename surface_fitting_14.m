clear;
close all;
clc;

format short g;

load('data_msc.mat','X','Y','z');

x = X(:);
y = Y(:);
z = z(:);

n = length(z);
u = 6;
L = z;

A = [ ...
    x, ...
    y, ...
    x.^2, ...
    y.^2, ...
    x.*y, ...
    ones(n,1)];

P = eye(n);

disp('============================================================');
disp('Step 1: Compact Display of Matrices');
disp('============================================================');

disp('--- Design Matrix A (first 5 rows) ---');
disp(A(1:5,:));

disp('--- Observation Vector L (first 10 values) ---');
disp(L(1:10));

disp('--- Weight Matrix P (first 5x5 block) ---');
disp(P(1:5,1:5));

fprintf('Dimensions of A : %d x %d\n', size(A,1), size(A,2));
fprintf('Dimensions of L : %d x %d\n', size(L,1), size(L,2));
fprintf('Dimensions of P : %d x %d\n', size(P,1), size(P,2));

rank_A = rank(A);

disp(' ');
disp('============================================================');
disp('Step 2: Rank of Design Matrix');
disp('============================================================');
fprintf('Rank(A) = %d\n', rank_A);

if rank_A < u
    warning('Design matrix A is rank deficient. The solution may not be unique.');
end

N = A' * P * A;
U = A' * P * L;

X_ls = N \ U;

V_ls = L - A * X_ls;

sigma0_sq_ls = (V_ls' * P * V_ls) / (n - u);

Cx_ls = sigma0_sq_ls * (N \ eye(u));

[X_lscov, stdx_lscov, mse_lscov, Cx_lscov] = lscov(A, L, diag(P));

V_lscov = L - A * X_lscov;

sigma0_sq_lscov = (V_lscov' * P * V_lscov) / (n - u);

R = chol(N);

y_chol = R' \ U;
X_chol = R \ y_chol;

V_chol = L - A * X_chol;

sigma0_sq_chol = (V_chol' * P * V_chol) / (n - u);

Cx_chol = sigma0_sq_chol * (N \ eye(u));

alpha = 10;

N_tikh = N + alpha * eye(u);

X_tikh = N_tikh \ U;

V_tikh = L - A * X_tikh;

sigma0_sq_tikh = (V_tikh' * P * V_tikh) / (n - u);

Cx_tikh = sigma0_sq_tikh * ((N_tikh \ eye(u)) * N * (N_tikh \ eye(u)));

param_names = {'a','b','c','d','e','f'};

disp(' ');
disp('============================================================');
disp('Estimated Parameters in Four Methods');
disp('============================================================');

fprintf('%8s %15s %15s %15s %15s\n', ...
    'Param', 'OLS', 'lscov', 'Cholesky', 'Tikhonov');

for i = 1:u
    fprintf('%8s %15.8f %15.8f %15.8f %15.8f\n', ...
        param_names{i}, X_ls(i), X_lscov(i), X_chol(i), X_tikh(i));
end


disp(' ');
disp('============================================================');
disp('Comparison of Estimated Parameters');
disp('============================================================');

fprintf('Max Diff (OLS vs lscov)   : %e\n', max(abs(X_ls - X_lscov)));
fprintf('Max Diff (OLS vs Cholesky): %e\n', max(abs(X_ls - X_chol)));
fprintf('Max Diff (OLS vs Tikhonov): %e\n', max(abs(X_ls - X_tikh)));


disp(' ');
disp('============================================================');
disp('A Posteriori Variance Factors');
disp('============================================================');

fprintf('OLS      : %f\n', sigma0_sq_ls);
fprintf('lscov    : %f\n', mse_lscov);
fprintf('Cholesky : %f\n', sigma0_sq_chol);
fprintf('Tikhonov : %f\n', sigma0_sq_tikh);

disp(' ');
disp('============================================================');
disp('Variance-Covariance Matrices of Unknown Parameters');
disp('============================================================');

disp(' ');
disp('--- OLS Covariance Matrix ---');
for i = 1:u
    fprintf('%12.4e  %12.4e  %12.4e  %12.4e  %12.4e  %12.4e\n', Cx_ls(i,:));
end

disp(' ');
disp('--- lscov Covariance Matrix ---');
for i = 1:u
    fprintf('%12.4e  %12.4e  %12.4e  %12.4e  %12.4e  %12.4e\n', Cx_lscov(i,:));
end

disp(' ');
disp('--- Cholesky Covariance Matrix ---');
for i = 1:u
    fprintf('%12.4e  %12.4e  %12.4e  %12.4e  %12.4e  %12.4e\n', Cx_chol(i,:));
end

disp(' ');
disp('--- Tikhonov Covariance Matrix ---');
for i = 1:u
    fprintf('%12.4e  %12.4e  %12.4e  %12.4e  %12.4e  %12.4e\n', Cx_tikh(i,:));
end

disp(' ');
disp('============================================================');
disp('Numerical Comparison of Covariance Matrices');
disp('============================================================');

fprintf('Trace Cx OLS      : %e\n', trace(Cx_ls));
fprintf('Trace Cx lscov    : %e\n', trace(Cx_lscov));
fprintf('Trace Cx Cholesky : %e\n', trace(Cx_chol));
fprintf('Trace Cx Tikhonov : %e\n', trace(Cx_tikh));

disp(' ');

fprintf('Max Diff Cx (OLS vs lscov)    : %e\n', max(abs(Cx_ls(:) - Cx_lscov(:))));
fprintf('Max Diff Cx (OLS vs Cholesky) : %e\n', max(abs(Cx_ls(:) - Cx_chol(:))));
fprintf('Max Diff Cx (OLS vs Tikhonov) : %e\n', max(abs(Cx_ls(:) - Cx_tikh(:))));

figure;

subplot(2,2,1);
heatmap(param_names, param_names, Cx_ls);
title('OLS Covariance');

subplot(2,2,2);
heatmap(param_names, param_names, Cx_lscov);
title('lscov Covariance');

subplot(2,2,3);
heatmap(param_names, param_names, Cx_chol);
title('Cholesky Covariance');

subplot(2,2,4);
heatmap(param_names, param_names, Cx_tikh);
title('Tikhonov Covariance');

figure;

x_range = linspace(min(x), max(x), 50);
y_range = linspace(min(y), max(y), 50);

[Xg, Yg] = meshgrid(x_range, y_range);

Z_ls = X_ls(1)*Xg + X_ls(2)*Yg + X_ls(3)*Xg.^2 + ...
       X_ls(4)*Yg.^2 + X_ls(5)*Xg.*Yg + X_ls(6);

Z_lscov = X_lscov(1)*Xg + X_lscov(2)*Yg + X_lscov(3)*Xg.^2 + ...
          X_lscov(4)*Yg.^2 + X_lscov(5)*Xg.*Yg + X_lscov(6);

Z_chol = X_chol(1)*Xg + X_chol(2)*Yg + X_chol(3)*Xg.^2 + ...
         X_chol(4)*Yg.^2 + X_chol(5)*Xg.*Yg + X_chol(6);

Z_tikh = X_tikh(1)*Xg + X_tikh(2)*Yg + X_tikh(3)*Xg.^2 + ...
         X_tikh(4)*Yg.^2 + X_tikh(5)*Xg.*Yg + X_tikh(6);

subplot(2,2,1);
scatter3(x, y, z, 30, z, 'filled');
hold on;
surf(Xg, Yg, Z_ls, 'EdgeColor', 'none', 'FaceAlpha', 0.5);
title('OLS Surface');
xlabel('x');
ylabel('y');
zlabel('z');
grid on;

subplot(2,2,2);
scatter3(x, y, z, 30, z, 'filled');
hold on;
surf(Xg, Yg, Z_lscov, 'EdgeColor', 'none', 'FaceAlpha', 0.5);
title('lscov Surface');
xlabel('x');
ylabel('y');
zlabel('z');
grid on;

subplot(2,2,3);
scatter3(x, y, z, 30, z, 'filled');
hold on;
surf(Xg, Yg, Z_chol, 'EdgeColor', 'none', 'FaceAlpha', 0.5);
title('Cholesky Surface');
xlabel('x');
ylabel('y');
zlabel('z');
grid on;

subplot(2,2,4);
scatter3(x, y, z, 30, z, 'filled');
hold on;
surf(Xg, Yg, Z_tikh, 'EdgeColor', 'none', 'FaceAlpha', 0.5);
title('Tikhonov Surface');
xlabel('x');
ylabel('y');
zlabel('z');
grid on;

disp(' ');
disp('Done.');
