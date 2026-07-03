close all; clear; clc;

%% LOAD DATA
data{1} = load("HW1_Q2_El_Centro.txt");
data{2} = load("HW1_Q2_Measurements.txt");

timestep_elcentro = data{1}(:,1);
ground_motion_raw = data{1}(:,2);

timestep_measurements = data{2}(:,1);

% Interpolate ground motion to measurement time
ground_motion = interp1(timestep_elcentro, ground_motion_raw, ...
                        timestep_measurements, 'linear', 'extrap');

Noisy_displacement_of_Story_1 = data{2}(:,2);
Noisy_displacement_of_Story_2 = data{2}(:,3);

Noisy_absolute_acceleration_of_Story_1 = data{2}(:,4);
Noisy_absolute_acceleration_of_Story_2 = data{2}(:,5);

%% SYSTEM PARAMETERS
m1 = 10;  m2 = 10;
k1 = 10000;  k2 = 10000;
c1 = 31.76;  c2 = 31.76;

M = [m1 0; 0 m2];

K = [k1+k2  -k2;
     -k2      k2];

C = [c1+c2  -c2;
     -c2      c2];

Z = zeros(2);
I = eye(2);

%% CONTINUOUS STATE SPACE
A = [ Z        I;
     -M\K    -M\C];

B = [ zeros(2,1);
     -ones(2,1)];

%% DISCRETIZATION
t = timestep_measurements;
dt = t(2) - t(1);
N  = length(t);

sys_d = c2d(ss(A,B,eye(4),zeros(4,1)),dt,'zoh');
Ad = sys_d.A;
Bd = sys_d.B;

%% MEASUREMENT MATRICES

% Acceleration measurement
C_acc = [-M\K  -M\C];
D_acc = -ones(2,1);

% Displacement measurement
C_disp = [eye(2) zeros(2)];

%% NOISE MATRICES (FIXED)

Q = 1e-6 * eye(4);        % small process noise
R_acc  = 1e-3 * eye(2);   % acceleration noise
R_disp = 1e-5 * eye(2);   % displacement noise

%% INITIAL CONDITIONS
x_acc  = zeros(4,N);
x_disp = zeros(4,N);

x_acc_pred  = zeros(4,N);
x_disp_pred = zeros(4,N);

P_acc  = eye(4);
P_disp = eye(4);

%% ============================
%% KALMAN FILTER (ACCELERATION)
%% ============================

for k = 2:N
    
    % Prediction
    x_pred = Ad * x_acc(:,k-1) + Bd * ground_motion(k-1);
    P_pred = Ad * P_acc * Ad' + Q;
    
    x_acc_pred(:,k) = x_pred;
    
    % Measurement
    z = [Noisy_absolute_acceleration_of_Story_1(k);
         Noisy_absolute_acceleration_of_Story_2(k)];
    
    z_pred = C_acc * x_pred + D_acc * ground_motion(k);
    
    % Kalman Gain (numerically stable)
    S = C_acc * P_pred * C_acc' + R_acc;
    Kk = P_pred * C_acc' / S;
    
    % Update
    x_acc(:,k) = x_pred + Kk * (z - z_pred);
    P_acc = (eye(4) - Kk*C_acc) * P_pred;
end

%% ============================
%% KALMAN FILTER (DISPLACEMENT)
%% ============================

for k = 2:N
    
    % Prediction
    x_pred = Ad * x_disp(:,k-1) + Bd * ground_motion(k-1);
    P_pred = Ad * P_disp * Ad' + Q;
    
    x_disp_pred(:,k) = x_pred;
    
    % Measurement
    z = [Noisy_displacement_of_Story_1(k);
         Noisy_displacement_of_Story_2(k)];
    
    z_pred = C_disp * x_pred;
    
    % Kalman Gain
    S = C_disp * P_pred * C_disp' + R_disp;
    Kk = P_pred * C_disp' / S;
    
    % Update
    x_disp(:,k) = x_pred + Kk * (z - z_pred);
    P_disp = (eye(4) - Kk*C_disp) * P_pred;
end

%% COMPUTE ACCELERATION FROM STATES
acc_est_pred = C_acc * x_acc_pred + D_acc * ground_motion';

%% ============================
%% PLOTS
%% ============================

figure
plot(t,Noisy_absolute_acceleration_of_Story_1,'b'); hold on
plot(t,acc_est_pred(1,:),'r');
xlabel('Time (s)')
ylabel('Story acceleration (m/s^2)')
legend('Measured S1','Predicted S1')
title('Storey 1 Acceleration')

figure
plot(t,Noisy_absolute_acceleration_of_Story_2,'b'); hold on
plot(t,acc_est_pred(2,:),'r');
xlabel('Time (s)')
ylabel('Story acceleration (m/s^2)')
legend('Measured S2','Predicted S2')
title('Storey 2 Acceleration')

figure
plot(t,Noisy_displacement_of_Story_1,'b'); hold on
plot(t,x_disp_pred(1,:),'r');
xlabel('Time (s)')
ylabel('Story Displacement (m)')
legend('Measured S1','Predicted S1')
title('Storey 1 Displacement')

figure
plot(t,Noisy_displacement_of_Story_2,'b'); hold on
plot(t,x_disp_pred(2,:),'r');
xlabel('Time (s)')
ylabel('Story Displacement (m)')
legend('Measured S2','Predicted S2')
title('Storey 2 Displacement')