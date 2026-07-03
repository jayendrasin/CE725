close all; clear all; clc;

data{1} = load("HW1_Q2_El_Centro.txt");
data{2} = load("HW1_Q2_Measurements.txt");

timestep_elcentro = data{1}(:,1);
ground_motion_raw = data{1}(:,2);

timestep_measurements = data{2}(:,1);

% Fix: interpolate ground motion
ground_motion = interp1(timestep_elcentro, ground_motion_raw, timestep_measurements, 'linear', 'extrap');

Noisy_displacement_of_Story_1 = data{2}(:,2);
Noisy_displacement_of_Story_2 = data{2}(:,3);

Noisy_absolute_acceleration_of_Story_1 = data{2}(:,4);
Noisy_absolute_acceleration_of_Story_2 = data{2}(:,5);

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

% continuous space model

A = [ Z        I;
     -M\K    -M\C];

B = [ zeros(2,1);
     -ones(2,1)];

% DISCRETIZATION

t = timestep_measurements;
dt = t(2) - t(1);
N  = length(t);

sys_d = c2d(ss(A,B,eye(4),zeros(4,1)),dt,'zoh');

Ad = sys_d.A;
Bd = sys_d.B;

% STEP 6: MEASUREMENT MATRICES

% ---- Acceleration only (absolute acceleration) ----
C_acc = [-M\K  -M\C];
D_acc = -ones(2,1);
R_acc = diag([0.105 0.162]);

% ---- Displacement only ----
C_disp = [eye(2) zeros(2)];
R_disp = diag([2.642e-4 4.251e-4]);

% PROCESS NOISE
Q = 1e-6 * eye(4);

% INITIAL CONDITIONS

x_acc  = zeros(4,N);
x_disp = zeros(4,N);

% FIX ADDED: store predicted states
x_acc_pred  = zeros(4,N);
x_disp_pred = zeros(4,N);

P_acc  = eye(4);
P_disp = eye(4);

% KALMAN FILTER (ACCELERATION ONLY)

for k = 2:N
    
    % Prediction 
    a_pred = Ad * x_acc(:,k-1) + Bd * ground_motion(k-1);
    
    % FIX ADDED: store prediction
    x_acc_pred(:,k) = a_pred;
    
    P_pred = Ad * P_acc * Ad' + Q;
    
    % Measurement 
    z = [Noisy_absolute_acceleration_of_Story_1(k);
         Noisy_absolute_acceleration_of_Story_2(k)];
    
    z_pred = C_acc * a_pred + D_acc * ground_motion(k);
    
    % Kalman Gain 
    Kk = P_pred * C_acc' / (C_acc * P_pred * C_acc' + R_acc);
    
    % Update
    x_acc(:,k) = a_pred + Kk * (z - z_pred);
    
    P_acc = (eye(4) - Kk*C_acc) * P_pred * (eye(4) - Kk*C_acc)' ...
            + Kk * R_acc * Kk';
end

% STEP 10: KALMAN FILTER (DISPLACEMENT ONLY)

for k = 2:N
    
    % Prediction 
    x_pred = Ad * x_disp(:,k-1) + Bd * ground_motion(k-1);
    
    % FIX ADDED: store prediction
    x_disp_pred(:,k) = x_pred;
    
    P_pred = Ad * P_disp * Ad' + Q;
    
    % Measurement 
    z = [Noisy_displacement_of_Story_1(k);
         Noisy_displacement_of_Story_2(k)];
    
    z_pred = C_disp * x_pred;
    
    % Kalman Gain
    Kk = P_pred * C_disp' / (C_disp * P_pred * C_disp' + R_disp);
    
    % Update 
    x_disp(:,k) = x_pred + Kk * (z - z_pred);
    
    P_disp = (eye(4) - Kk*C_disp) * P_pred * (eye(4) - Kk*C_disp)' ...
             + Kk * R_disp * Kk';
end

% COMPUTE ACCELERATION FROM STATES (FIX ADDED)

acc_est      = C_acc * x_acc + D_acc * ground_motion';
acc_est_pred = C_acc * x_acc_pred + D_acc * ground_motion';

% plots

t = timestep_measurements;

figure
plot(t,Noisy_absolute_acceleration_of_Story_1,'b'); hold on
plot(t,acc_est_pred(1,:),'r');
xlabel('Time (s)')
ylabel('Story acceleration(m/s^2)')
legend('Acceleration_storey1_measured','Acceleration_storey1_predicted')
title('Storey acceleration')

figure
plot(t,Noisy_absolute_acceleration_of_Story_2,'b'); hold on
plot(t,acc_est_pred(2,:),'r');
xlabel('Time (s)')
ylabel('Story acceleration(m/s^2)')
legend('Acceleration_storey2_measured','Acceleration_storey2_predicted')
title('Storey acceleration')

figure
plot(t,Noisy_displacement_of_Story_1,'b'); hold on
plot(t,x_disp_pred(1,:),'r');
xlabel('Time (s)')
ylabel('Story Displacement (m)')
legend('displacement_storey1_measured','Displacement_storey1_predicted')
title('Storey Displacement')

figure
plot(t,Noisy_displacement_of_Story_2,'b'); hold on
plot(t,x_disp_pred(2,:),'r');
xlabel('Time (s)')
ylabel('Story Displacement (m)')
legend('displacement_storey2_measured','Displacement_storey2_predicted')
title('Storey Displacement')
