clear; clc; close all;

%% Configuration
fs         = 10;
dt         = 1/fs;
nMark      = 100;
nRowB      = 40;
nColB      = 40;
modelOrder = [];

dataDir = fileparts(mfilename('fullpath'));
if isempty(dataDir)
    dataDir = pwd;
end

%% Load Reference Data
T  = load(fullfile(dataDir,'Q1_TrueMarkovPara.mat'));
TM = load(fullfile(dataDir,'Q1_TrueModalPara.mat'));
trueMark = T.mark_para;
trueFreq = TM.freq(:);
trueDamp = TM.damp(:);
trueMS   = TM.MS;

%% Clean Data
D = load(fullfile(dataDir,'ES_Q1_Data.mat'));
runCase(D.f, D.Y, trueMark, trueFreq, trueDamp, trueMS, ...
        fs, dt, nMark, nRowB, nColB, modelOrder, 'CLEAN');

%% Q1(h): Noisy Data
DN = load(fullfile(dataDir,'ES_Q1_NoisyData.mat'));
runCase(DN.f_noisy, DN.Y_noisy, trueMark, trueFreq, trueDamp, trueMS, ...
        fs, dt, nMark, nRowB, nColB, modelOrder, 'NOISY');


%% Main Pipeline
function runCase(u, y, trueMark, trueFreq, trueDamp, trueMS, ...
                 fs, dt, nMark, nRowB, nColB, modelOrder, caseTag)
    fprintf('\n================= CASE : %s =================\n', caseTag);
    [N, nIn] = size(u);
    [~, nOut] = size(y);
    fprintf('N = %d samples, nIn = %d, nOut = %d\n', N, nIn, nOut);

    % Q1(a)
    Mid = identifyMarkovDirect(u, y, nMark);
    fprintf('(a) error vs truth : %.3e\n', ...
        norm(squeeze(Mid) - trueMark, 'fro') / norm(trueMark, 'fro'));

    % Q1(b)
    plotMarkovComparison(Mid, trueMark, dt, ...
        sprintf('Q1(b): Markov parameters - %s data (true vs identified)', caseTag));

    % Q1(c)
    [Ad, ~, Cd, ~, ~, modelOrder] = ...
        eraRealization(Mid, nRowB, nColB, modelOrder, caseTag);
    fprintf('(c) ERA model order used = %d\n', modelOrder);

    % Q1(d)
    modes = extractComplexModes(Ad, Cd, dt);
    printComplexModalParameters(modes, caseTag);

    % Q1(e)
    modes = addRealModes(modes, fs);

    % Q1(f)
    compareModalParameters(modes, trueFreq, trueDamp, trueMS, caseTag);
end


%% Local Functions

function M = identifyMarkovDirect(u, y, p)
    [N, nIn] = size(u);
    [Ny, nOut] = size(y);
    assert(N == Ny, 'u and y must have same #samples.');

    Upsilon = y.';
    uT = u.';

    U = zeros(p*nIn, N);
    for l = 0:p-1
        U(l*nIn + (1:nIn), l+1:N) = uT(:, 1:N-l);
    end

    Mrow = Upsilon / U;

    M = zeros(nOut, nIn, p);
    for l = 0:p-1
        M(:,:,l+1) = Mrow(:, l*nIn + (1:nIn));
    end
end


function plotMarkovComparison(M, trueMark, dt, figTitle)
    [nOut, nIn, p] = size(M);
    t = (0:p-1) * dt;

    if isequal(size(trueMark), [nOut, p]) && nIn == 1
        trueBlocks = reshape(trueMark, nOut, 1, p);
    elseif isequal(size(trueMark), [nOut, p*nIn])
        trueBlocks = zeros(nOut, nIn, p);
        for l = 0:p-1
            trueBlocks(:,:,l+1) = trueMark(:, l*nIn + (1:nIn));
        end
    else
        error('Unexpected shape for true Markov parameters.');
    end

    figure('Name', figTitle, 'Color','w', ...
           'Units','normalized','Position',[0.05 0.05 0.9 0.85]);
    for i = 1:nOut
        for j = 1:nIn
            idx = (i-1)*nIn + j;
            subplot(nOut, nIn, idx); hold on; grid on; box on;
            hT = plot(t, squeeze(trueBlocks(i,j,:)), ...
                      '-', 'Color',[0 0.2 0.8], 'LineWidth', 2.5);
            hI = plot(t, squeeze(M(i,j,:)), ...
                      '--', 'Color',[0.85 0.1 0.1], 'LineWidth', 1.2);
            xlabel('Time (s)');
            ylabel(sprintf('Y_{%d%d}(t)', i, j));
            title(sprintf('Output %d, Input %d', i, j));
            if idx == 1
                legend([hT hI], {'True','Identified'}, 'Location','best');
            end
        end
    end
    sgtitle(figTitle, 'FontWeight','bold');
    saveCurrentFigure(figTitle);
end


function [Ad, Bd, Cd, Dd, sigVals, r] = eraRealization(M, nRowB, nColB, r, caseTag)
    [nOut, nIn, p] = size(M);
    assert(p >= nRowB + nColB, ...
        nRowB + nColB, nRowB, nColB);

    H1 = buildBlockHankel(M, nRowB, nColB, 1);
    H2 = buildBlockHankel(M, nRowB, nColB, 2);

    [Uh, S, Vh] = svd(H1, 'econ');
    sigVals = diag(S);

    if isempty(r)
        r = chooseModelOrderFromSpectrum(sigVals, caseTag);
    end

    plotSingularValues(sigVals, r, caseTag);

    Us = Uh(:, 1:r);
    Vs = Vh(:, 1:r);
    Ss = sigVals(1:r);
    sH = sqrt(Ss);

    P  = Us .* sH.';
    Q  = sH .* Vs.';

    Ad = (Us.' * H2 * Vs) ./ (sH * sH.');
    Cd = P(1:nOut, :);
    Bd = Q(:, 1:nIn);
    Dd = M(:,:,1);
end


function H = buildBlockHankel(M, nRowB, nColB, startIdx)
    [nOut, nIn, ~] = size(M);
    H = zeros(nRowB*nOut, nColB*nIn);
    for i = 1:nRowB
        for j = 1:nColB
            k = startIdx + i + j - 2;
            H((i-1)*nOut + (1:nOut), (j-1)*nIn + (1:nIn)) = M(:,:,k+1);
        end
    end
end


function plotSingularValues(sigVals, r, caseTag)
    n  = numel(sigVals);
    nn = min(40, n);
    k  = min(10, n);

    fprintf('\n    Leading singular values of H1:');
    fprintf(' %.3e', sigVals(1:k));
    fprintf('\n');

    figure('Name', sprintf('Q1(c): Hankel H1 singular values - %s', caseTag), ...
           'Color','w');
    semilogy(1:nn, sigVals(1:nn), 'b*', 'MarkerSize', 8, 'LineWidth', 1.2);
    hold on; grid on; box on;
    if ~isempty(r)
        xline(r + 0.5, 'r--', 'LineWidth', 1.2, ...
              'Label', sprintf('model order = %d', r), ...
              'LabelVerticalAlignment','bottom');
    end
    xlabel('Singular value index');
    ylabel('Singular value magnitude');
    if isempty(r)
        title(sprintf('Singular values of H_1 - %s data', caseTag));
    else
        title(sprintf('Singular values of H_1 - %s data (model order = %d)', caseTag, r));
    end
    saveCurrentFigure(sprintf('Q1(c)_H1_singular_values_%s', caseTag));
end


function r = chooseModelOrderFromSpectrum(sigVals, caseTag)
    nLead = min(15, numel(sigVals) - 1);
    dropRatio = sigVals(1:nLead) ./ sigVals(2:nLead+1);
    [~, r] = max(dropRatio);

    fprintf(['    Model order selected from the %s H1 spectrum by the ' ...
             'largest adjacent singular-value drop: r = %d\n'], caseTag, r);
end


function modes = extractComplexModes(Ad, Cd, dt)
    [phi, Lam] = eig(Ad);
    lambda_d = diag(Lam);
    s_cont = log(lambda_d) / dt;
    psi = Cd * phi;

    modes.lambda_d = lambda_d;
    modes.s_cont = s_cont;
    modes.phi = phi;
    modes.psi = psi;
end


function printComplexModalParameters(modes, caseTag)
    fprintf('\n  (d) Complex modal parameters (%s data):\n', caseTag);
    fprintf('    k    lambda_d                         s\n');
    for k = 1:numel(modes.lambda_d)
        fprintf('    %d   %+.5f%+.5fi   %+.5f%+.5fi\n', ...
            k, real(modes.lambda_d(k)), imag(modes.lambda_d(k)), ...
            real(modes.s_cont(k)), imag(modes.s_cont(k)));
    end
end


function modes = addRealModes(modes, fs)
    s = modes.s_cont;
    psi = modes.psi;
    f_all = abs(s) ./ (2*pi);
    fNyq = fs/2;

    keep = imag(s) > 1e-6 & abs(modes.lambda_d) < 1.01 ...
           & isfinite(s) & f_all < fNyq;
    idxK = find(keep);

    [~, ord] = sort(f_all(idxK));
    idxK = idxK(ord);

    modes.keepIdx = idxK;
    modes.f_Hz = f_all(idxK);
    modes.zeta = -real(s(idxK)) ./ abs(s(idxK));

    realMS = zeros(size(psi,1), numel(idxK));
    for q = 1:numel(idxK)
        psi_q = psi(:, idxK(q));
        alpha = 0.5 * angle(sum(psi_q.^2));
        re = real(psi_q * exp(-1i*alpha));
        [~, k] = max(abs(re));
        re = re * sign(re(k));
        re = re / max(abs(re));
        realMS(:, q) = re;
    end
    modes.realMS = realMS;
end


function compareModalParameters(modes, trueFreq, trueDamp, trueMS, caseTag)
    fprintf('\n  (f) Modal comparison  (%s data) :\n', caseTag);
    fprintf('    idx | f_id(Hz) |  zeta_id | match | f_true(Hz) | %%f err | %%zeta err |  MAC\n');
    fprintf('    ----+----------+----------+-------+------------+--------+-----------+-------\n');

    nTrue = numel(trueFreq);
    matched = false(nTrue,1);
    modeMatch = matchModesToTruth(modes, trueFreq, trueMS);

    for q = 1:numel(modes.f_Hz)
        f_id = modes.f_Hz(q);
        z_id = modes.zeta(q);
        j = modeMatch.trueIdx(q);
        macv = modeMatch.mac(q);

        f_err = (f_id - trueFreq(j)) / trueFreq(j) * 100;
        z_err = (z_id - trueDamp(j)) / trueDamp(j) * 100;
        matched(j) = true;

        fprintf('    %3d | %8.4f | %8.4f | %5d | %10.4f | %6.3f | %9.3f | %5.4f\n', ...
                q, f_id, z_id, j, trueFreq(j), f_err, z_err, macv);
    end

    fprintf('\n    Identified modes correspond to true modes : ');
    fprintf('%d ', modeMatch.trueIdx);
    fprintf('\n');

    nonMatch = find(~matched);
    if ~isempty(nonMatch)
        fprintf('\n    True modes NOT identified :\n');
        for k = nonMatch.'
            fprintf('      true mode %d  (f = %.4f Hz, zeta = %.3f)\n', ...
                    k, trueFreq(k), trueDamp(k));
        end
    end

    plotModeShapeComparison(modeMatch, trueFreq, caseTag);
end


function modeMatch = matchModesToTruth(modes, trueFreq, trueMS)
    nId = numel(modes.f_Hz);
    nTrue = numel(trueFreq);

    trueMSn = zeros(size(trueMS));
    for j = 1:nTrue
        v = trueMS(:, j);
        v = v / max(abs(v));
        [~, k] = max(abs(v));
        v = v * sign(v(k));
        trueMSn(:, j) = v;
    end

    used = false(nTrue, 1);
    trueIdx = zeros(nId, 1);
    macVals = zeros(nId, 1);
    idMS = zeros(size(modes.realMS));
    trueSel = zeros(size(modes.realMS));

    for q = 1:nId
        bestScore = inf;
        bestIdx = 1;
        bestMac = -inf;
        bestIdMode = modes.realMS(:, q);
        bestTrueMode = trueMSn(:, 1);

        for j = 1:nTrue
            if used(j)
                continue;
            end

            v_id = modes.realMS(:, q);
            v_true = trueMSn(:, j);
            macPlus = macVal(v_id, v_true);
            macMinus = macVal(-v_id, v_true);

            if macMinus > macPlus
                v_id = -v_id;
                macv = macMinus;
            else
                macv = macPlus;
            end

            freqTerm = abs(modes.f_Hz(q) - trueFreq(j)) / max(trueFreq(j), eps);
            score = freqTerm + (1 - macv);

            if score < bestScore
                bestScore = score;
                bestIdx = j;
                bestMac = macv;
                bestIdMode = v_id;
                bestTrueMode = v_true;
            end
        end

        used(bestIdx) = true;
        trueIdx(q) = bestIdx;
        macVals(q) = bestMac;
        idMS(:, q) = bestIdMode;
        trueSel(:, q) = bestTrueMode;
    end

    modeMatch.trueIdx = trueIdx;
    modeMatch.mac = macVals;
    modeMatch.idMS = idMS;
    modeMatch.trueMS = trueSel;
end


function plotModeShapeComparison(modeMatch, trueFreq, caseTag)
    if isempty(modeMatch.trueIdx)
        return;
    end

    nPlot = numel(modeMatch.trueIdx);
    nCols = min(3, nPlot);
    nRows = ceil(nPlot / nCols);
    dof = (1:size(modeMatch.idMS, 1)).';

    figure('Name', sprintf('Q1(f): Mode shapes - %s', caseTag), ...
           'Color', 'w', ...
           'Units', 'normalized', ...
           'Position', [0.08 0.18 0.84 0.58]);

    for q = 1:nPlot
        subplot(nRows, nCols, q); hold on; grid on; box on;

        plot(modeMatch.trueMS(:, q), dof, 'o-', ...
             'Color', [0 0.2 0.8], ...
             'LineWidth', 1.8, ...
             'MarkerFaceColor', [0 0.2 0.8], ...
             'DisplayName', 'True');

        plot(modeMatch.idMS(:, q), dof, 's--', ...
             'Color', [0.85 0.35 0.1], ...
             'LineWidth', 1.6, ...
             'MarkerFaceColor', [0.85 0.35 0.1], ...
             'DisplayName', 'Identified');

        xlabel('Mode Shape Amplitude');
        ylabel('DOF');
        set(gca, 'YDir', 'normal');
        title(sprintf('Mode %d\nf = %.4f Hz\nMAC = %.5f', ...
              modeMatch.trueIdx(q), trueFreq(modeMatch.trueIdx(q)), modeMatch.mac(q)));

        if q == 1
            legend('Location', 'best');
        end
    end

    sgtitle(sprintf('Mode Shapes - Identified vs True (%s Data)', caseTag), ...
            'FontWeight', 'bold');

    saveCurrentFigure(sprintf('Q1f_ModeShapes_%s', upper(caseTag)));
end


function m = macVal(u, v)
    m = abs(u(:).' * v(:))^2 / (abs(u(:).' * u(:)) * abs(v(:).' * v(:)));
end


function saveCurrentFigure(baseName)
    fig = gcf;
    outDir = getPlotOutputDir();
    fileBase = sanitizeFileName(baseName);
    fig.Color = 'w';

    set(fig, 'Units', 'pixels');
    pos = get(fig, 'Position');
    pos(3) = max(pos(3), 1100);
    pos(4) = max(pos(4), 700);
    set(fig, 'Position', pos);
    drawnow;

    pngPath = fullfile(outDir, [fileBase '.png']);
    figPath = fullfile(outDir, [fileBase '.fig']);

    try
        exportgraphics(fig, pngPath, 'Resolution', 200, 'BackgroundColor', 'white');
    catch
        saveas(fig, pngPath);
    end
    savefig(fig, figPath);
end


function outDir = getPlotOutputDir()
    scriptDir = fileparts(mfilename('fullpath'));
    if isempty(scriptDir)
        scriptDir = pwd;
    end
    outDir = fullfile(scriptDir, 'generated_plots');
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end
end


function nameOut = sanitizeFileName(nameIn)
    nameOut = regexprep(nameIn, '[^A-Za-z0-9_\-]+', '_');
    nameOut = regexprep(nameOut, '_+', '_');
    nameOut = regexprep(nameOut, '^_|_$', '');
end
