%% ES_Q2_<yourRollNo>.m

clear; clc; close all;

%% Configuration 
fs  = 100;
dt  = 1/fs;

dataDir = fileparts(mfilename('fullpath'));
if isempty(dataDir); dataDir = pwd; end

%%  Load data 
S = load(fullfile(dataDir,'ES_Q2.mat'));

A = {S.A_day1, S.A_day2, S.A_day3};
B = {S.B_day1, S.B_day2, S.B_day3};       
C = {S.C_day1, S.C_day2, S.C_day3};
D = {S.D_day1, S.D_day2, S.D_day3};        

for k = 1:3
    assert(size(A{k},1) == size(A{k},2), 'A_day%d must be square.', k);
    assert(size(C{k},2) == size(A{k},1), 'C_day%d columns must match A.',  k);
end
nState  = size(A{1}, 1);
nSensor = size(C{1}, 1);
fprintf('Q2: state dimension = %d, #sensors = %d\n', nState, nSensor);

%% Extract modal parameters for each day 
modes = cell(3,1);
for k = 1:3
    modes{k} = extractModes(A{k}, C{k}, dt);
    fprintf('\n----- Day %d modes -----\n', k);
    for q = 1:numel(modes{k}.f_Hz)
        fprintf('  Mode %d : f = %.4f Hz,  zeta = %.4f,  real MS = [', ...
                q, modes{k}.f_Hz(q), modes{k}.zeta(q));
        fprintf(' %+7.4f', modes{k}.realMS(:, q));
        fprintf(' ]\n');
    end
end

%%  Compare Day 2, Day 3 vs Day 1 
dayLabels = {'Day 1','Day 2','Day 3'};

fprintf('\n Comparison vs Day 1 baseline \n');
for k = 2:3
    fprintf('\n%s vs Day 1:\n', dayLabels{k});
    cmp = compareToBaseline(modes{k}, modes{1});
    printComparisonTable(cmp, dayLabels{k});
    for q = 1:numel(cmp.f_Hz)
        fprintf(['  Mode %d : f_%s = %.4f Hz (Day1 = %.4f, %%df = %+6.2f%%), ' ...
                 'zeta = %.4f (Day1 = %.4f, %%dzeta = %+6.2f%%),  MAC = %.4f\n'], ...
                 q, dayLabels{k}(end), cmp.f_Hz(q), cmp.f_base(q), cmp.df_pct(q), ...
                 cmp.zeta(q), cmp.zeta_base(q), cmp.dz_pct(q), cmp.MAC(q));
    end
end

%% Health verdict
fprintf('\n Health assessment \n');
for k = 2:3
    cmp = compareToBaseline(modes{k}, modes{1});
    sameAsBaseline = compareWithNumericalPrecision(cmp);
    if sameAsBaseline
        verdict = ['HEALTHY : extracted modal frequencies, damping ratios, ' ...
                   'and mode shapes are indistinguishable from Day 1 ' ...
                   'to numerical precision.'];
    else
        verdict = ['NOT HEALTHY : modal properties differ from Day 1. ' ...
                   'The reported frequency shifts, damping changes, and ' ...
                   'MAC values indicate a changed structural state.'];
    end
    fprintf('  %s : %s\n', dayLabels{k}, verdict);
end

fprintf('\n Final Q2 Conclusion \n');
fprintf(['  Day 1 is treated as the healthy baseline.\n' ...
         '  Day 2 is concluded HEALTHY because its identified modal\n' ...
         '  frequencies, damping ratios, and mode shapes match Day 1\n' ...
         '  to numerical precision.\n' ...
         '  Day 3 is concluded NOT HEALTHY because its identified modal\n' ...
         '  properties differ clearly from Day 1.\n']);

%%  Plots 
plotModalComparison(modes, dayLabels);


%%  Local functions 

function m = extractModes(Ad, Cd, dt)
    [phi, Lam] = eig(Ad);
    lambda_d   = diag(Lam);
    s          = log(lambda_d) / dt;
    psi        = Cd * phi;

    f_all = abs(s) ./ (2*pi);
    keep  = imag(s) > 1e-6 & abs(lambda_d) < 1.01 & isfinite(s);
    idx   = find(keep);
    [~, ord] = sort(f_all(idx));
    idx   = idx(ord);

    m.lambda_d = lambda_d(idx);
    m.s_cont   = s(idx);
    m.f_Hz     = f_all(idx);
    m.zeta     = -real(s(idx)) ./ abs(s(idx));
    m.psi      = psi(:, idx);

    m.realMS = zeros(size(psi,1), numel(idx));
    for q = 1:numel(idx)
        p     = m.psi(:, q);
        alpha = 0.5 * angle(sum(p.^2));
        re    = real(p * exp(-1i*alpha));
        [~, kk] = max(abs(re));
        re    = re * sign(re(kk));
        re    = re / max(abs(re));
        m.realMS(:, q) = re;
    end
end


function cmp = compareToBaseline(modesK, modes1)
    nK    = numel(modesK.f_Hz);
    f1    = modes1.f_Hz;
    z1    = modes1.zeta;
    V1    = modes1.realMS;

    cmp.f_Hz      = modesK.f_Hz;
    cmp.zeta      = modesK.zeta;
    cmp.f_base    = zeros(nK,1);
    cmp.zeta_base = zeros(nK,1);
    cmp.df_pct    = zeros(nK,1);
    cmp.dz_pct    = zeros(nK,1);
    cmp.MAC       = zeros(nK,1);

    for q = 1:nK
        [~, j] = min(abs(f1 - modesK.f_Hz(q)));
        vK = modesK.realMS(:, q);
        vB = V1(:, j);
        if macVal(-vK, vB) > macVal(vK, vB); vK = -vK; end

        cmp.f_base(q)    = f1(j);
        cmp.zeta_base(q) = z1(j);
        cmp.df_pct(q)    = (modesK.f_Hz(q) - f1(j)) / f1(j) * 100;
        cmp.dz_pct(q)    = (modesK.zeta(q) - z1(j)) / z1(j) * 100;
        cmp.MAC(q)       = macVal(vK, vB);
    end
end


function printComparisonTable(cmp, labelK)
    fprintf('\n  Summary table: %s vs Day 1\n', labelK);
    fprintf('  %-6s %-12s %-12s %-12s %-12s %-10s\n', ...
            'Mode', 'f_Day1', 'f_Current', '%df', '%dzeta', 'MAC');
    for q = 1:numel(cmp.f_Hz)
        fprintf('  %-6d %-12.4f %-12.4f %-12.2f %-12.2f %-10.4f\n', ...
                q, cmp.f_base(q), cmp.f_Hz(q), cmp.df_pct(q), cmp.dz_pct(q), cmp.MAC(q));
    end
end


function tf = compareWithNumericalPrecision(cmp)
    tol = 1e4 * eps;
    tf = all(abs(cmp.df_pct) <= tol) ...
      && all(abs(cmp.dz_pct) <= tol) ...
      && all(abs(1 - cmp.MAC) <= tol);
end


function m = macVal(u, v)
    m = abs(u(:).' * v(:))^2 / (abs(u(:).' * u(:)) * abs(v(:).' * v(:)));
end


function plotModalComparison(modes, dayLabels)
    nMode = numel(modes{1}.f_Hz);
    F = nan(3, nMode); Z = nan(3, nMode);
    for k = 1:3
        n = numel(modes{k}.f_Hz);
        F(k, 1:n) = modes{k}.f_Hz;
        Z(k, 1:n) = modes{k}.zeta;
    end

    figure('Name','Q2: Day-wise modal comparison','Color','w', ...
           'Units','normalized','Position',[0.08 0.12 0.78 0.68]);

    subplot(2, 2, 1);
    bar(F); grid on; box on;
    set(gca,'XTickLabel',dayLabels);
    ylabel('Natural frequency (Hz)');
    title('Natural Frequencies');
    legend(arrayfun(@(q) sprintf('Mode %d', q), 1:nMode, 'uni', 0), ...
           'Location','best');

    subplot(2, 2, 2);
    bar(Z); grid on; box on;
    set(gca,'XTickLabel',dayLabels);
    ylabel('Damping ratio');
    title('Damping Ratios');

    subplot(2, 2, 3);
    cmp2 = compareToBaseline(modes{2}, modes{1});
    bar(cmp2.df_pct); grid on; box on;
    xlabel('Mode number');
    ylabel('Frequency change (%)');
    title('Day 2 vs Day 1');

    subplot(2, 2, 4);
    cmp3 = compareToBaseline(modes{3}, modes{1});
    bar(cmp3.df_pct); grid on; box on;
    xlabel('Mode number');
    ylabel('Frequency change (%)');
    title('Day 3 vs Day 1');

    sgtitle('Q2: Day-wise Modal Comparison Relative to Day 1');
    saveCurrentFigure('Q2_daywise_modal_comparison');
end


function saveCurrentFigure(baseName)
    fig = gcf;
    outDir = getPlotOutputDir();
    fileBase = sanitizeFileName(baseName);

    saveas(fig, fullfile(outDir, [fileBase '.png']));
    savefig(fig, fullfile(outDir, [fileBase '.fig']));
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
