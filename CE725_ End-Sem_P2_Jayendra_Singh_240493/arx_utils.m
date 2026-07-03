function varargout = arx_utils(action, varargin)
 if nargin < 1 || isempty(action) %#ok<ALIGN>
        action = 'load_esii_data'; 
    end

switch lower(action)
    case 'load_esii_data'
        varargout{1} = load_esii_data_local();

    case 'build_arx_regressor'
        [varargout{1:nargout}] = build_arx_regressor_local(varargin{:});

    case 'estimate_arx_batch'
        [varargout{1:nargout}] = estimate_arx_batch_local(varargin{:});

    case 'split_theta_blocks'
        varargout{1} = split_theta_blocks_local(varargin{:});

    case 'predict_arx_window'
        [varargout{1:nargout}] = predict_arx_window_local(varargin{:});

    case 'compute_error_ratios'
        varargout{1} = compute_error_ratios_local(varargin{:});

    case 'compute_aic_bic'
        [varargout{1:nargout}] = compute_aic_bic_local(varargin{:});

    case 'recursive_arx_update'
        [varargout{1:nargout}] = recursive_arx_update_local(varargin{:});

    case 'make_plots'
        varargout{1} = make_plots_local(varargin{:});

    otherwise
        error('Unsupported arx_utils action: %s', action);
end
end

function data = load_esii_data_local()
rootDir = fileparts(mfilename('fullpath'));
dataFile = fullfile(rootDir, 'ES_II_data.mat');
raw = load(dataFile);

f2 = raw.force_story2(:).';
f5 = raw.force_story5(:).';
a3 = raw.acceleration_story3(:).';
a5 = raw.acceleration_story5(:).';

data.fs = 100;
data.dt = 1 / data.fs;
data.nSamples = numel(f2);
data.nTrain = 1000;
data.nTest = data.nSamples - data.nTrain;

data.U = [f2; f5];
data.Y = [a3; a5];

data.nInputs = size(data.U, 1);
data.nOutputs = size(data.Y, 1);

data.t = (0:(data.nSamples - 1)) * data.dt;
data.trainIdx = 1:data.nTrain;
data.testIdx = (data.nTrain + 1):data.nSamples;

data.inputNames = {'F_2', 'F_5'};
data.outputNames = {'a_3', 'a_5'};
end

function [Y_target, V, k_indices] = build_arx_regressor_local(U, Y, p, k_indices)
if nargin < 4 || isempty(k_indices)
    k_indices = (p + 1):size(Y, 2);
end

if any(k_indices <= p)
    error('All regression samples must satisfy k >= p + 1.');
end

r = size(U, 1);
m = size(Y, 1);
nCols = numel(k_indices);
nPhi = r + p * (r + m);

V = zeros(nPhi, nCols);
Y_target = Y(:, k_indices);

for col = 1:nCols
    k = k_indices(col);
    phi = zeros(nPhi, 1);
    next = 1;

    phi(next:(next + r - 1)) = U(:, k);
    next = next + r;

    for lag = 1:p
        phi(next:(next + r - 1)) = U(:, k - lag);
        next = next + r;

        phi(next:(next + m - 1)) = Y(:, k - lag);
        next = next + m;
    end

    V(:, col) = phi;
end
end

function [Theta, Y_target, V, Y_hat, batchState] = estimate_arx_batch_local(U, Y, p, k_indices)
[Y_target, V, k_indices] = build_arx_regressor_local(U, Y, p, k_indices);

P = Y_target * V.';
R = V * V.';
Q = R \ eye(size(R, 1));

Theta = P / R;
Y_hat = Theta * V;

batchState.P = P;
batchState.R = R;
batchState.Q = Q;
batchState.k_indices = k_indices;
end

function blocks = split_theta_blocks_local(Theta, r, p)
m = size(Theta, 1);

blocks.Theta = Theta;
blocks.beta0 = Theta(:, 1:r);
blocks.beta = cell(1, p);
blocks.alpha = cell(1, p);

next = r + 1;
for lag = 1:p
    blocks.beta{lag} = Theta(:, next:(next + r - 1));
    next = next + r;

    blocks.alpha{lag} = -Theta(:, next:(next + m - 1));
    next = next + m;
end
end

function [Y_hat, Y_true, V, k_indices] = predict_arx_window_local(Theta, U, Y, p, k_indices)
[Y_true, V, k_indices] = build_arx_regressor_local(U, Y, p, k_indices);
Y_hat = Theta * V;
end

function metrics = compute_error_ratios_local(Y_true, Y_hat)
E = Y_true - Y_hat;
N = size(E, 2);

Sigma_e = (E * E.') / N;
Sigma_Y = (Y_true * Y_true.') / N;
detSigmaE = det(Sigma_e);
detSigmaY = det(Sigma_Y);
if detSigmaE <= 0 || detSigmaY <= 0
    error('Determinants must be positive for the lecture-form ratio.');
end

metrics.error   = E;
metrics.Sigma_e = Sigma_e;
metrics.Sigma_Y = Sigma_Y;
metrics.ratio   = detSigmaE / detSigmaY;
end

function [aicValue, bicValue] = compute_aic_bic_local(E, n_p, N)
Sigma_e = (E * E.') / N;
detSigmaE = det(Sigma_e);
if detSigmaE <= 0
    error('det(Sigma_e) must be positive for the lecture-form AIC/BIC.');
end
logDet = log(detSigmaE);

aicValue = logDet + 2       * n_p / N;
bicValue = logDet + log(N)  * n_p / N;
end

function [Theta_new, Q_new, innovation, gain] = recursive_arx_update_local(Theta_old, Q_old, y_new, v_new)
denominator = 1 + v_new.' * Q_old * v_new;
gain = (Q_old * v_new) / denominator;
innovation = y_new - Theta_old * v_new;
Theta_new = Theta_old + innovation * gain.';
Q_new = Q_old - (Q_old * v_new * v_new * Q_old) / denominator;
end

function fig = make_plots_local(plotType, outputPath, varargin)
fig = figure('Color', 'w', 'Position', [120, 120, 1000, 700]);

switch lower(plotType)
    case 'comparison'
        t = varargin{1};
        measured = varargin{2};
        estimate = varargin{3};
        outputNames = varargin{4};
        titleText = varargin{5};
        yLabelText = varargin{6};
        legendLabels = varargin{7};

        nOutputs = size(measured, 1);
        tiledlayout(nOutputs, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
        for idx = 1:nOutputs
            nexttile;
            hold on;
            plot(t, measured(idx, :), 'k', 'LineWidth', 1.1);
            plot(t, estimate(idx, :), 'r--', 'LineWidth', 1.2);
            grid on;
            ylabel(yLabelText);
            title(outputNames{idx}, 'Interpreter', 'none');
            if idx == 1
                legend(legendLabels{:}, 'Location', 'best');
            end
        end
        xlabel('Time (s)');
        sgtitle(titleText, 'FontWeight', 'bold');

    case 'curve'
        x = varargin{1};
        ySeries = varargin{2};
        xLabelText = varargin{3};
        yLabelText = varargin{4};
        titleText = varargin{5};
        seriesLabels = varargin{6};

        if isvector(ySeries)
            ySeries = ySeries(:).';
        end
        if size(ySeries, 2) ~= numel(x) && size(ySeries, 1) == numel(x)
            ySeries = ySeries.';
        end

        hold on;
        grid on;
        colors = lines(size(ySeries, 1));
        for idx = 1:size(ySeries, 1)
            plot(x, ySeries(idx, :), 'LineWidth', 1.4, 'Color', colors(idx, :));
        end
        xlabel(xLabelText);
        ylabel(yLabelText);
        title(titleText, 'FontWeight', 'bold');
        if ~isempty(seriesLabels)
            legend(seriesLabels{:}, 'Location', 'best');
        end

    case 'matrix_evolution'
        x = varargin{1};
        matrixHistory = varargin{2};
        titleText = varargin{3};
        xLabelText = varargin{4};
        matrixName = varargin{5};

        [nRows, nCols, ~] = size(matrixHistory);
        tiledlayout(nRows, nCols, 'TileSpacing', 'compact', 'Padding', 'compact');
        for row = 1:nRows
            for col = 1:nCols
                nexttile;
                plot(x, squeeze(matrixHistory(row, col, :)), 'b', 'LineWidth', 1.3);
                grid on;
                xlabel(xLabelText);
                ylabel('Value');
                title(sprintf('%s(%d,%d)', matrixName, row, col), 'Interpreter', 'tex');
            end
        end
        sgtitle(titleText, 'FontWeight', 'bold');

    otherwise
        error('Unsupported plot type: %s', plotType);
end

if ~isempty(outputPath)
    [folderPath, baseName, ~] = fileparts(outputPath);
    if ~isempty(folderPath) && ~exist(folderPath, 'dir')
        mkdir(folderPath);
    end
    saveas(fig, outputPath);
    savefig(fig, fullfile(folderPath, [baseName '.fig']));
end
end
