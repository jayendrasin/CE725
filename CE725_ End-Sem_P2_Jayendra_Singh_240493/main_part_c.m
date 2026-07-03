clear;
close all;
clc;

data = arx_utils('load_esii_data');
rootDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(rootDir, 'outputs', 'part_c');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

orders = 4:103;
nOrders = numel(orders);
residualRatios = zeros(1, nOrders);
predictionRatios = zeros(1, nOrders);

for idx = 1:nOrders
    p = orders(idx);
    kTrain = (p + 1):data.nTrain;
    kTest = (data.nTrain + 1):data.nSamples;

    [Theta, Y_train, ~, Yhat_train] = ...
        arx_utils('estimate_arx_batch', data.U, data.Y, p, kTrain);
    [Yhat_test, Y_test] = ...
        arx_utils('predict_arx_window', Theta, data.U, data.Y, p, kTest);

    residualMetrics = arx_utils('compute_error_ratios', Y_train, Yhat_train);
    predictionMetrics = arx_utils('compute_error_ratios', Y_test, Yhat_test);

    residualRatios(idx) = residualMetrics.ratio;
    predictionRatios(idx) = predictionMetrics.ratio;
end

arx_utils( ...
    'make_plots', ...
    'curve', ...
    fullfile(outputDir, 'error_ratios_vs_order.png'), ...
    orders, ...
    [residualRatios; predictionRatios], ...
    'Model order', ...
    'det(\Sigma_\epsilon) / det(\Sigma_Y)', ...
    'Residual and Prediction Ratios vs Model Order', ...
    {'Residual ratio', 'Prediction ratio'});

[~, minResIdx] = min(residualRatios);
[~, minPredIdx] = min(predictionRatios);

summaryFile = fullfile(outputDir, 'part_c_summary.txt');
fid = fopen(summaryFile, 'w');
fprintf(fid, 'Part (c): det-ratio sweep for ARX model orders 4 to 103 (ARX.pdf slide 13)\n\n');
fprintf(fid, 'Min residual   det(Sigma_eps)/det(Sigma_Y) = %.12f at order %d\n', ...
    residualRatios(minResIdx), orders(minResIdx));
fprintf(fid, 'Min prediction det(Sigma_eps)/det(Sigma_Y) = %.12f at order %d\n', ...
    predictionRatios(minPredIdx), orders(minPredIdx));
fclose(fid);

save( ...
    fullfile(outputDir, 'part_c_results.mat'), ...
    'orders', 'residualRatios', 'predictionRatios');

disp('Part (c) complete.');
disp(['Summary written to: ' summaryFile]);
