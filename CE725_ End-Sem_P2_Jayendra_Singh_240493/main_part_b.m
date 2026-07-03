clear;
close all;
clc;

data = arx_utils('load_esii_data');
rootDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(rootDir, 'outputs', 'part_b');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

orders = 4:103;
nOrders = numel(orders);
aicValues = zeros(1, nOrders);
bicValues = zeros(1, nOrders);
nValues = zeros(1, nOrders);
nParamValues = zeros(1, nOrders);

r = data.nInputs;
m = data.nOutputs;

for idx = 1:nOrders
    p = orders(idx);
    kTrain = (p + 1):data.nTrain;

    [~, Y_train, ~, Yhat_train] = ...
        arx_utils('estimate_arx_batch', data.U, data.Y, p, kTrain);
    E_train = Y_train - Yhat_train;

    N = numel(kTrain);
    n_p = r + p * (m + r);

    nValues(idx) = N;
    nParamValues(idx) = n_p;
    [aicValues(idx), bicValues(idx)] = ...
        arx_utils('compute_aic_bic', E_train, n_p, N);
end

[minBIC, minIdx] = min(bicValues);
minBICOrder = orders(minIdx);

arx_utils( ...
    'make_plots', ...
    'curve', ...
    fullfile(outputDir, 'aic_vs_order.png'), ...
    orders, ...
    aicValues, ...
    'Model order', ...
    'AIC', ...
    'AIC vs ARX Model Order', ...
    {'AIC'});

arx_utils( ...
    'make_plots', ...
    'curve', ...
    fullfile(outputDir, 'bic_vs_order.png'), ...
    orders, ...
    bicValues, ...
    'Model order', ...
    'BIC', ...
    'BIC vs ARX Model Order', ...
    {'BIC'});

summaryFile = fullfile(outputDir, 'part_b_summary.txt');
fid = fopen(summaryFile, 'w');
fprintf(fid, 'Part (b): AIC/BIC sweep for ARX model orders 4 to 103\n\n');
fprintf(fid, 'Minimum BIC order = %d\n', minBICOrder);
fprintf(fid, 'Minimum BIC value = %.12f\n', minBIC);
fclose(fid);

save( ...
    fullfile(outputDir, 'part_b_results.mat'), ...
    'orders', 'aicValues', 'bicValues', 'nValues', 'nParamValues', ...
    'minBIC', 'minBICOrder');

disp('Part (b) complete.');
disp(['Summary written to: ' summaryFile]);
fprintf('Minimum-BIC model order: %d\n', minBICOrder);
