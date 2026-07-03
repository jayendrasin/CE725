clear;
close all;
clc;

data = arx_utils('load_esii_data');
rootDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(rootDir, 'outputs', 'part_d');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

p = 6;
initialSeconds = 1;
initialEnd = initialSeconds * data.fs;
kInitial = (p + 1):initialEnd;
kUpdate = (initialEnd + 1):data.nTrain;

[ThetaOld, Y_initial, V_initial, Yhat_initial, batchState] = ...
    arx_utils('estimate_arx_batch', data.U, data.Y, p, kInitial);
P_initial = batchState.P;
Q_old = batchState.Q;
Q_initial = Q_old;

nSteps = numel(kUpdate) + 1;
thetaHistory = zeros(size(ThetaOld, 1), size(ThetaOld, 2), nSteps);
beta0History = zeros(data.nOutputs, data.nInputs, nSteps);
alpha1History = zeros(data.nOutputs, data.nOutputs, nSteps);
timeUsed = [initialEnd, kUpdate] / data.fs;

thetaHistory(:, :, 1) = ThetaOld;
blocks = arx_utils('split_theta_blocks', ThetaOld, data.nInputs, p);
beta0History(:, :, 1) = blocks.beta0;
alpha1History(:, :, 1) = blocks.alpha{1};

for idx = 1:numel(kUpdate)
    k = kUpdate(idx);
    [y_new, v_new] = arx_utils('build_arx_regressor', data.U, data.Y, p, k);
    [ThetaOld, Q_old] = arx_utils('recursive_arx_update', ThetaOld, Q_old, y_new, v_new);

    thetaHistory(:, :, idx + 1) = ThetaOld;
    blocks = arx_utils('split_theta_blocks', ThetaOld, data.nInputs, p);
    beta0History(:, :, idx + 1) = blocks.beta0;
    alpha1History(:, :, idx + 1) = blocks.alpha{1};
end

arx_utils( ...
    'make_plots', ...
    'matrix_evolution', ...
    fullfile(outputDir, 'beta0_evolution.png'), ...
    timeUsed, ...
    beta0History, ...
    'Recursive ARX Convergence of \beta_0 (Order 6)', ...
    'Data used up to time (s)', ...
    '\beta_0');

arx_utils( ...
    'make_plots', ...
    'matrix_evolution', ...
    fullfile(outputDir, 'alpha1_evolution.png'), ...
    timeUsed, ...
    alpha1History, ...
    'Recursive ARX Convergence of \alpha_1 (Order 6)', ...
    'Data used up to time (s)', ...
    '\alpha_1');

kBatch = (p + 1):data.nTrain;
[ThetaBatchFinal, ~, ~, ~] = arx_utils('estimate_arx_batch', data.U, data.Y, p, kBatch);
recursiveBatchMaxAbsDiff = max(abs(ThetaOld(:) - ThetaBatchFinal(:)));

summaryFile = fullfile(outputDir, 'part_d_summary.txt');
fid = fopen(summaryFile, 'w');
fprintf(fid, 'Part (d): Recursive order-6 MIMO ARX identification\n\n');
fprintf(fid, 'Initial model estimated from samples 1:%d (1 second)\n', initialEnd);
fprintf(fid, 'Recursive updates applied for samples %d:%d\n', initialEnd + 1, data.nTrain);
fprintf(fid, 'Stored updates: %d\n', nSteps);
fprintf(fid, '\nInitial beta0 = %s\n', mat2str(beta0History(:, :, 1), 8));
fprintf(fid, 'Final beta0   = %s\n', mat2str(beta0History(:, :, end), 8));
fprintf(fid, '\nInitial alpha1 = %s\n', mat2str(alpha1History(:, :, 1), 8));
fprintf(fid, 'Final alpha1   = %s\n', mat2str(alpha1History(:, :, end), 8));
fprintf(fid, '\nFinal recursive vs batch (samples %d:%d) max abs diff = %.3e\n', ...
    p + 1, data.nTrain, recursiveBatchMaxAbsDiff);
fclose(fid);

save( ...
    fullfile(outputDir, 'part_d_results.mat'), ...
    'p', 'kInitial', 'kUpdate', 'Y_initial', 'V_initial', 'Yhat_initial', ...
    'P_initial', 'Q_initial', 'thetaHistory', 'beta0History', 'alpha1History', ...
    'timeUsed', 'ThetaBatchFinal', 'recursiveBatchMaxAbsDiff');

disp('Part (d) complete.');
disp(['Summary written to: ' summaryFile]);
fprintf('Recursive vs batch (final) max abs diff: %.3e\n', recursiveBatchMaxAbsDiff);

if recursiveBatchMaxAbsDiff > 1e-12
    error('Recursive ARX update failed the batch-equivalence check (diff = %.3e).', ...
        recursiveBatchMaxAbsDiff);
end
