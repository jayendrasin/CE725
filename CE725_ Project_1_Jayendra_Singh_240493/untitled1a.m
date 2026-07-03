clc; clear; close all;
%% Given Parameters
N  = 2453;         
dt = 0.01;        
g  = 9.81;
%% State Space model
Ad = [1 dt 0 0;
      0 1  0 0;
      0 0  1 dt;
      0 0  0 1];
Bd = [0;
      0;
     -0.5*g*dt^2;
     -g*dt];
Cd = [1 0 0 0;
      0 0 1 0];
R = [100 0;
     0 100];
Q = zeros(4);   
%% Initial True State
x_true = zeros(4,N);
x_true(:,1) = [300; 100; 200; 60];
%% Generate True Trajectory
for k = 2:N
    x_true(:,k) = Ad*x_true(:,k-1) + Bd;
end
%% Load measurement noise vk from file
data = load('HW1_Q1_Displacement_Measurements.txt');
vk = [data(:,2) data(:,3)]';   % 2×N noise matrix
%% Construct Measurement using: zk = Cd*xk + vk
z = zeros(2,N);        %storage
for k = 1:N
    z(:,k) = Cd*x_true(:,k) + vk(:,k);
end
%% Initial KF parameters
x1_hat = zeros(4,N);
x1_hat(:,1) = x_true(:,1);  
P1 = eye(4)*1e4;
%% Kalman Filter Loop
for k = 2:N
    % -------- Prediction --------
    x_pred = Ad*x1_hat(:,k-1) + Bd;
    P1_pred = Ad*P1*Ad' + Q;
    % -------- Kalman Gain --------
    K = P1_pred*Cd'/(Cd*P1_pred*Cd' + R);
    % -------- Update --------
    x1_hat(:,k) = x_pred + K*( z(:,k) - Cd*x_pred );
    P1 = (eye(4) - K*Cd)*P1_pred*(eye(4) - K*Cd)' + K*R*K';

end
%% another covarience 
x2_hat = zeros(4,N);
x2_hat(:,1) = x_true(:,1);
P2 = eye(4)*1e8;
for k = 2:N
    % -------- Prediction --------
    x_pred = Ad*x2_hat(:,k-1) + Bd;
    P2_pred = Ad*P2*Ad' + Q;
    % -------- Kalman Gain --------
    K = P2_pred*Cd'/(Cd*P2_pred*Cd' + R);
    % -------- Update --------
    x2_hat(:,k) = x_pred + K*( z(:,k) - Cd*x_pred );
    P2 = (eye(4) - K*Cd)*P2_pred*(eye(4) - K*Cd)' + K*R*K';

end
%% Plot Results
figure;
plot(x_true(1,:), x_true(3,:), 'k','LineWidth',2); hold on;
plot(x1_hat(1,:), x1_hat(3,:), 'b','LineWidth',2); 
plot(x2_hat(1,:), x2_hat(3,:), '--r','LineWidth',2); 
grid on;
xlabel('X'); ylabel('Y');
legend('True Trajectory','KF Estimate cov1','KF Estimate cov2');
title('Projectile Tracking using Kalman Filter');