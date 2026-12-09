%% run_hybrid_cloud_ids_v5.m
%  Hybrid Stacking Ensemble for Cloud-Edge Intrusion Detection
%  Dataset : Edge-IIoTset, RAW file ML-EdgeIIoT-dataset.csv
%  Models  : ANN (19-16-1, Levenberg-Marquardt)
%            Gradient Boosting (LogitBoost) on all features
%            Gradient Boosting (LogitBoost) on 19 selected features (baseline only)
%            Hybrid A: equal-weight soft voting of ANN + GB (all features)
%            Hybrid B (proposed): logistic-regression stacking of ANN + GB (all features)
%
%  Protocol (all fixes from the earlier versions are kept):
%    * raw-file preprocessing with numeric-looking categories canonicalised
%      ("0" and "0.0" are the same category) + label-proxy guard
%    * 60/10/15/15 stratified split: TRAIN (base learners + feature selection),
%      EARLY-STOP (ANN validation, GB early stopping), META (meta-learner only),
%      TEST (reporting only)
%    * 5 repeated splits, mean +/- std; fixed decision threshold 0.5
%    * real timing (training and inference), exact McNemar test on every run
%    * stacking input (logit vs probability) chosen on META rows by 5-fold CV log loss
%
%  FILES NEEDED IN THE SAME FOLDER:
%    ML-EdgeIIoT-dataset.csv, run_hybrid_cloud_ids_v5.m, correlation_feature_selection.m
%  Requires: Statistics and Machine Learning Toolbox, Deep Learning Toolbox.

clear; clc; close all;

%% ------------------------------------------------------------
%  SETTINGS
%  ------------------------------------------------------------
dataFile      = 'ML-EdgeIIoT-dataset.csv';
sampleSize    = 30000;   % stratified subset; [] = all rows
nRuns         = 5;       % repeated stratified splits
numTrees      = 200;     % max boosting rounds
learnRate     = 0.1;
maxSplits     = 20;
numKeep       = 19;      % selected features for the "19 feat" models
hiddenN       = 16;
annEpochs     = 300;
baseSeed      = 1;
logitEps      = 1e-3;    % probability clipping before the logit (stacking input)
maxCats       = 30;      % categories kept per one-hot column
leakThresh    = 0.95;    % drop any feature with |r| to label above this
dropArtifacts = false;   % true = also drop tcp.seq / checksums / ... (robustness run)
extraKeep     = {};      % optional: re-include author-dropped columns, e.g. {'tcp.dstport'}
verbose       = false;   % true = print feature lists, category profile, stack weights

modelNames = {'ANN', 'GB (19 feat)', 'GB (all feat)', 'Soft voting (ANN+GB)', 'Stacking (ANN+GB)'};
nM  = numel(modelNames);
ens = [1 3];             % ensemble members: ANN and GB (all features). GB (19 feat) is a baseline only.
iVote = 4;  iStack = 5;  iGB = 3;  iANN = 1;
metricNames = {'Accuracy','BalancedAcc','Precision','Recall','FAR','AUC','TrainSec','InferMsPerSample'};
nMet = numel(metricNames);

%% ------------------------------------------------------------
%  1. Load RAW data and preprocess
%  ------------------------------------------------------------
if ~isfile(dataFile)
    error('%s not found in the current folder (%s).', dataFile, pwd);
end
[X, y, atype, featNames] = loadRawEdgeIIoT(dataFile, dropArtifacts, maxCats, extraKeep, verbose);

% label-proxy guard
r1 = abs(corr(X, y));  r1(isnan(r1)) = 0;
leak = r1 > leakThresh;
if any(leak)
    warning('Dropping %d feature(s) with |r| > %.2f (label proxy): %s', ...
        nnz(leak), leakThresh, strjoin(featNames(leak), ', '));
    X(:, leak) = [];  featNames(leak) = [];
end

rng(baseSeed);
if ~isempty(sampleSize) && sampleSize < size(X,1)
    cvS = cvpartition(y, 'HoldOut', sampleSize / numel(y));
    k = find(test(cvS));
    X = X(k,:);  y = y(k);  atype = atype(k);
end
fprintf('\nDataset used: %d rows x %d features | Normal = %d, Attack = %d (%.1f%% attacks)\n', ...
    size(X,1), size(X,2), sum(y==0), sum(y==1), 100*mean(y==1));
fprintf('Settings: %d runs, 60/10/15/15 split, decision threshold 0.5, dropArtifacts = %d\n\n', ...
    nRuns, dropArtifacts);

%% ------------------------------------------------------------
%  2. Repeated runs
%  ------------------------------------------------------------
res      = zeros(nRuns, nM, nMet);
cm       = zeros(2, 2, nM);              % pooled confusion counts [TN FP; FN TP]
typeList = unique(atype);
typeCorr = zeros(numel(typeList), nM);   % pooled per-type correct counts
typeCnt  = zeros(numel(typeList), 1);
mcB = zeros(nRuns,1);  mcC = zeros(nRuns,1);  mcP = zeros(nRuns,1);
D = struct();
variants = {'logit', 'prob'};          % candidate stacking input representations
selLL  = zeros(nRuns, 2);  selAUC = zeros(nRuns, 2);  selVar = zeros(nRuns, 1);

for r = 1:nRuns
    rng(baseSeed + r - 1);
    [trainIdx, esIdx, metaIdx, testIdx] = split4(y);
    yTr = y(trainIdx);  yEs = y(esIdx);  yMeta = y(metaIdx);  yTest = y(testIdx);

    [idxSel, namesSel, scoresSel] = correlation_feature_selection( ...
        X(trainIdx,:), yTr, featNames, numKeep, 0.9);
    if verbose && r == 1
        fprintf('Selected %d features (Pearson |r|, train rows):\n', numel(idxSel));
        for i = 1:numel(idxSel), fprintf('  %-36s : %.4f\n', namesSel{i}, scoresSel(i)); end
    end

    trainSec = zeros(1, nM);  infMs = zeros(1, nM);
    Smeta = zeros(numel(metaIdx), nM);
    Stest = zeros(numel(testIdx), nM);
    warm  = testIdx(1:min(20, numel(testIdx)));   % warm-up rows (avoids JIT cost in timing)

    % ---- ANN ---------------------------------------------------------
    tic;
    ann = trainANN(X(:, idxSel), y, hiddenN, trainIdx, esIdx, annEpochs);
    trainSec(1) = toc;
    Smeta(:,1) = annScore(ann, X(metaIdx, idxSel));
    annScore(ann, X(warm, idxSel));
    tic;  Stest(:,1) = annScore(ann, X(testIdx, idxSel));
    infMs(1) = toc / numel(testIdx) * 1000;

    % ---- GB, 19 features ---------------------------------------------
    gb19 = trainBoost(X(trainIdx, idxSel), yTr, X(esIdx, idxSel), yEs, numTrees, learnRate, maxSplits);
    trainSec(2) = gb19.trainSeconds;
    Smeta(:,2) = predictBoost(gb19, X(metaIdx, idxSel));
    predictBoost(gb19, X(warm, idxSel));
    tic;  Stest(:,2) = predictBoost(gb19, X(testIdx, idxSel));
    infMs(2) = toc / numel(testIdx) * 1000;

    % ---- GB, all features --------------------------------------------
    gbAll = trainBoost(X(trainIdx,:), yTr, X(esIdx,:), yEs, numTrees, learnRate, maxSplits);
    trainSec(3) = gbAll.trainSeconds;
    Smeta(:,3) = predictBoost(gbAll, X(metaIdx,:));
    predictBoost(gbAll, X(warm,:));
    tic;  Stest(:,3) = predictBoost(gbAll, X(testIdx,:));
    infMs(3) = toc / numel(testIdx) * 1000;

    baseTrain = sum(trainSec(ens));
    baseInf   = sum(infMs(ens));

    % ---- Hybrid A: equal-weight soft voting (ANN + GB-all) -----------
    tic;
    Smeta(:,iVote) = mean(Smeta(:,ens), 2);
    Stest(:,iVote) = mean(Stest(:,ens), 2);
    voteMs = toc / numel(testIdx) * 1000;
    trainSec(iVote) = baseTrain;
    infMs(iVote)    = baseInf + voteMs;

    % ---- Hybrid B: stacking (logistic meta-learner) --------------------
    % Input representation (logit vs probability) is chosen on the META rows only,
    % by 5-fold cross-validated log loss. TEST rows play no part in this choice.
    Pmeta = Smeta(:,ens);  Ptest = Stest(:,ens);
    tic;
    for v = 1:2
        [selLL(r,v), selAUC(r,v)] = cvStackScore(Pmeta, yMeta, variants{v}, logitEps, 5);
    end
    [~, selVar(r)] = min(selLL(r,:));
    selSec = toc;
    tic;
    stackMdl = fitStack(Pmeta, yMeta, variants{selVar(r)}, logitEps);
    metaSec = toc + selSec;
    Smeta(:,iStack) = predictStack(stackMdl, Pmeta);
    tic;
    Stest(:,iStack) = predictStack(stackMdl, Ptest);
    stackMs = toc / numel(testIdx) * 1000;
    trainSec(iStack) = baseTrain + metaSec;
    infMs(iStack)    = baseInf + stackMs;
    if verbose
        fprintf('Run %d stack input = %s | weights: ANN = %.3f | GB = %.3f | bias = %.3f\n', ...
            r, variants{selVar(r)}, stackMdl.Beta(1), stackMdl.Beta(2), stackMdl.Bias);
    end

    % ---- Evaluate on TEST rows at threshold 0.5 ----------------------
    pred = false(numel(testIdx), nM);
    for m = 1:nM
        [v, p] = classMetrics(yTest, Stest(:,m), 0.5);
        res(r,m,:) = [v, trainSec(m), infMs(m)];
        pred(:,m)  = p;
        cm(:,:,m)  = cm(:,:,m) + confCounts(yTest, p);
    end

    % per-traffic-type pooled counts
    tt = atype(testIdx);
    for t = 1:numel(typeList)
        mask = (tt == typeList(t));
        want = double(typeList(t) ~= "Normal");
        typeCnt(t) = typeCnt(t) + nnz(mask);
        for m = 1:nM
            typeCorr(t,m) = typeCorr(t,m) + sum(double(pred(mask,m)) == want);
        end
    end

    % McNemar: stacking vs GB (all features), this run
    cA = (pred(:,iStack) == (yTest > 0.5));
    cB = (pred(:,iGB)    == (yTest > 0.5));
    mcB(r) = sum(cA & ~cB);  mcC(r) = sum(~cA & cB);
    mcP(r) = mcnemarP(mcB(r), mcC(r));

    if r == 1
        D.yTest = yTest;  D.Stest = Stest;  D.pred = pred;  D.Xtest = X(testIdx,:);
    end
    fprintf('Run %d/%d done | accuracy: ANN %.2f%% | GB(all) %.2f%% | Stacking %.2f%%\n', ...
        r, nRuns, res(r,iANN,1), res(r,iGB,1), res(r,iStack,1));
end

%% ------------------------------------------------------------
%  3. Main results table
%  ------------------------------------------------------------
fprintf('\n=============================================================================================\n');
fprintf(' MAIN RESULT: ANN baseline vs proposed hybrid stacking, threshold 0.5, mean +/- std over %d runs (%d test rows per run)\n', nRuns, numel(testIdx));
fprintf('=============================================================================================\n');
printMain(res(:,[iANN iStack],:), modelNames([iANN iStack]));
fprintf('FAR = false alarm rate on Normal traffic. Latency in ms per sample; training in seconds.\n');

mAcc = squeeze(mean(res(:,:,1),1));  mBal = squeeze(mean(res(:,:,2),1));  mFar = squeeze(mean(res(:,:,5),1));
fprintf('\nStacking vs ANN baseline : accuracy %+.2f pp | balanced accuracy %+.2f pp | FAR %+.2f pp\n', ...
    mAcc(iStack)-mAcc(iANN), mBal(iStack)-mBal(iANN), mFar(iStack)-mFar(iANN));

%% ------------------------------------------------------------
%  4. Per-traffic-type detection (pooled over all runs)
%  ------------------------------------------------------------
fprintf('\nCorrect-classification rate per traffic type (pooled over %d runs):\n', nRuns);
fprintf('  %-24s %8s %9s %20s\n', 'Traffic type', 'Count', 'ANN', 'Stacking (ANN+GB)');
for t = 1:numel(typeList)
    flag = ' ';  if typeCnt(t) < 100, flag = '*'; end
    fprintf('  %-24s %7d%s %8.2f%% %19.2f%%\n', typeList(t), typeCnt(t), flag, ...
        100*typeCorr(t,iANN)/typeCnt(t), 100*typeCorr(t,iStack)/typeCnt(t));
end
fprintf('  * fewer than 100 pooled test rows: interpret with caution.\n');

%% ------------------------------------------------------------
%  5. Error analysis of Normal-traffic false alarms (run 1)
%  ------------------------------------------------------------
isNorm = (D.yTest == 0);
errA = isNorm & D.pred(:,iANN);
errG = isNorm & D.pred(:,iGB);
errS = isNorm & D.pred(:,iStack);
fprintf('\nFalse alarms on %d Normal test rows (run 1): ANN = %d | Stacking = %d\n', ...
    nnz(isNorm), nnz(errA), nnz(errS));
iSyn = find(strcmp(featNames, 'tcp.connection.syn'), 1);
iSa  = find(strcmp(featNames, 'tcp.connection.synack'), 1);
if ~isempty(iSyn) && ~isempty(iSa) && any(errS)
    isHs = (D.Xtest(errS, iSyn) == 1) | (D.Xtest(errS, iSa) == 1);
    fprintf('Share of Stacking false alarms that are TCP SYN / SYN-ACK packets: %.1f%%\n', 100*mean(isHs));
end

%% ------------------------------------------------------------
%  5b. ABLATION: ensemble components (report alongside the main result)
%  ------------------------------------------------------------
fprintf('\n=============================================================================================\n');
fprintf(' ABLATION: single components vs ensembles (same runs, threshold 0.5)\n');
fprintf('=============================================================================================\n');
printMain(res, modelNames);
fprintf('GB (19 feat) is a baseline only; the ensembles combine ANN and GB (all feat).\n');
fprintf('Stacking vs GB (all feat): accuracy %+.2f pp | balanced accuracy %+.2f pp | FAR %+.2f pp\n', ...
    mAcc(iStack)-mAcc(iGB), mBal(iStack)-mBal(iGB), mFar(iStack)-mFar(iGB));

fprintf('\nMcNemar test, Stacking vs GB (all feat), per run (b = stacking-only correct, c = GB-only correct):\n');
for r = 1:nRuns
    fprintf('  Run %d: b = %d, c = %d, p = %.3f\n', r, mcB(r), mcC(r), mcP(r));
end
fprintf('  Pooled over runs: b = %d, c = %d, p = %.3f  (approximate: test sets overlap across runs; significant if p < 0.05)\n', ...
    sum(mcB), sum(mcC), mcnemarP(sum(mcB), sum(mcC)));

fprintf('Share of GB (all feat) false alarms also made by Stacking (run 1): %.1f%%\n', 100*nnz(errG & errS)/max(nnz(errG),1));

fprintf('\nStacking input representation, chosen per run on 5-fold CV over the META rows (lower log loss wins):\n');
fprintf('  Run | logit: log loss / AUC | prob: log loss / AUC | chosen\n');
for r = 1:nRuns
    fprintf('  %3d | %9.4f / %.4f    | %8.4f / %.4f   | %s\n', r, selLL(r,1), selAUC(r,1), selLL(r,2), selAUC(r,2), variants{selVar(r)});
end

%% ------------------------------------------------------------
%  6. Figures (no bar chart)
%  ------------------------------------------------------------
figure('Name', 'Confusion matrices (pooled over runs)', 'NumberTitle', 'off', 'Position', [100 100 900 420]);
subplot(1,2,1);  plotCM(cm(:,:,iANN),   sprintf('ANN baseline (n = %d)', sum(cm(:,:,iANN),'all')));
subplot(1,2,2);  plotCM(cm(:,:,iStack), sprintf('Hybrid stacking (n = %d)', sum(cm(:,:,iStack),'all')));

figure('Name', 'ROC curves (run 1)', 'NumberTitle', 'off', 'Position', [100 100 900 420]);
sel = [iANN iStack];
for pnl = 1:2
    subplot(1,2,pnl);  hold on;
    for m = sel
        [fx, tx] = perfcurve(double(D.yTest), D.Stest(:,m), 1);
        plot(fx, tx, 'LineWidth', 1.5);
    end
    if pnl == 1, plot([0 1], [0 1], 'k--'); end
    hold off;  grid on;
    xlabel('False positive rate');  ylabel('True positive rate');
    if pnl == 1
        title('ROC (run 1)');  legend([modelNames(sel), {'Chance'}], 'Location', 'southeast');
    else
        xlim([0 0.2]);  ylim([0.8 1]);  title('ROC, zoomed (run 1)');
    end
end

%% ------------------------------------------------------------
%  7. Export tables
%  ------------------------------------------------------------
Mn = squeeze(mean(res, 1));  Sd = squeeze(std(res, 0, 1));
Tcsv = [table(string(modelNames(:)), 'VariableNames', {'Model'}), ...
        array2table(Mn, 'VariableNames', metricNames), ...
        array2table(Sd, 'VariableNames', strcat(metricNames, '_std'))];
writetable(Tcsv, 'hybrid_ids_results.csv');
writeLatex('hybrid_ids_main.tex', res(:,[iANN iStack],:), modelNames([iANN iStack]));
writeLatex('hybrid_ids_ablation.tex', res, modelNames);
fprintf('\nSaved: hybrid_ids_results.csv (all models), hybrid_ids_main.tex (ANN vs Stacking), hybrid_ids_ablation.tex (all models)\n');
disp('Evaluation complete.');

%% ============================================================
%  Local helper functions
%  ============================================================
function [trainIdx, esIdx, metaIdx, testIdx] = split4(y)
% Stratified 60 / 10 / 15 / 15 split.
    cv1 = cvpartition(y, 'HoldOut', 0.40);
    trainIdx = find(training(cv1));
    tmp = find(test(cv1));
    cv2 = cvpartition(y(tmp), 'HoldOut', 0.375);
    testIdx = tmp(test(cv2));
    rest = tmp(training(cv2));
    cv3 = cvpartition(y(rest), 'HoldOut', 0.60);
    metaIdx = rest(test(cv3));
    esIdx   = rest(training(cv3));
end

function ann = trainANN(Xs, y, hiddenN, trIdx, vaIdx, epochs)
% Feed-forward ANN, logsig hidden + output, Levenberg-Marquardt.
% Min-max scaling fitted on TRAIN rows only.
    [~, ps] = mapminmax(Xs(trIdx,:)', 0, 1);
    Xn = mapminmax('apply', Xs', ps);
    net = fitnet(hiddenN, 'trainlm');
    net.layers{1}.transferFcn = 'logsig';
    net.layers{2}.transferFcn = 'logsig';
    net.inputs{1}.processFcns  = {};
    net.outputs{2}.processFcns = {};
    net.divideFcn = 'divideind';
    net.divideParam.trainInd = trIdx(:)';
    net.divideParam.valInd   = vaIdx(:)';
    net.divideParam.testInd  = [];
    net.trainParam.epochs = epochs;
    net.trainParam.showWindow = false;
    net = train(net, Xn, y(:)');
    ann.net = net;  ann.ps = ps;
end

function s = annScore(ann, Xs)
    s = ann.net(mapminmax('apply', Xs', ann.ps))';
    s = s(:);
end

function out = trainBoost(Xtr, ytr, Xva, yva, numTrees, learnRate, maxSplits)
% LogitBoost; number of trees chosen on the EARLY-STOP rows only.
    tic;
    mdl = fitcensemble(Xtr, ytr, 'Method', 'LogitBoost', ...
        'NumLearningCycles', numTrees, 'LearnRate', learnRate, ...
        'Learners', templateTree('MaxNumSplits', maxSplits));
    out.trainSeconds = toc;
    nBest = numTrees;
    try
        valErr = loss(mdl, Xva, yva, 'LossFun', 'binodeviance', 'Mode', 'cumulative');
        [~, nBest] = min(valErr);
    catch
    end
    out.model = mdl;
    out.nTrees = nBest;
end

function score = predictBoost(out, Xs)
    [~, sc] = predict(out.model, Xs, 'Learners', 1:out.nTrees);
    score = sc(:, 2);
end

function mdl = fitStack(Pm, yMeta, mode, epsClip)
% Logistic-regression meta-learner on standardized base-learner scores.
% mode = 'logit' (log-odds of clipped probabilities) or 'prob' (probabilities).
    Z  = stackInput(Pm, mode, epsClip);
    mu = mean(Z, 1);  sg = std(Z, 0, 1);  sg(sg == 0) = 1;
    lm = fitclinear((Z - mu) ./ sg, yMeta, 'Learner', 'logistic', 'Regularization', 'ridge');
    mdl.mode = mode;  mdl.eps = epsClip;  mdl.mu = mu;  mdl.sg = sg;
    mdl.Beta = lm.Beta;  mdl.Bias = lm.Bias;
end

function p = predictStack(mdl, P)
    Z = (stackInput(P, mdl.mode, mdl.eps) - mdl.mu) ./ mdl.sg;
    p = 1 ./ (1 + exp(-(Z * mdl.Beta + mdl.Bias)));
end

function Z = stackInput(P, mode, epsClip)
    if strcmp(mode, 'logit')
        Z = toLogit(P, epsClip);
    else
        Z = P;
    end
end

function [ll, auc] = cvStackScore(Pm, yMeta, mode, epsClip, K)
% Out-of-fold log loss and AUC of a stacking variant, using only META rows.
    cvp = cvpartition(yMeta, 'KFold', K);
    oof = zeros(numel(yMeta), 1);
    for k = 1:K
        trk = training(cvp, k);  tek = test(cvp, k);
        m = fitStack(Pm(trk,:), yMeta(trk), mode, epsClip);
        oof(tek) = predictStack(m, Pm(tek,:));
    end
    pc = min(max(oof, 1e-12), 1 - 1e-12);
    ll = -mean(yMeta .* log(pc) + (1 - yMeta) .* log(1 - pc));
    [~, ~, ~, auc] = perfcurve(double(yMeta), oof, 1);
end

function Z = toLogit(P, epsClip)
    P = min(max(P, epsClip), 1 - epsClip);
    Z = log(P ./ (1 - P));
end

function [vec, pred] = classMetrics(yTrue, score, thr)
% vec = [accuracy balancedAcc precision recall FAR AUC]  (percent, AUC in 0-1)
    yTrue = yTrue(:) > 0.5;
    pred  = score(:) >= thr;
    TP = sum(yTrue & pred);   TN = sum(~yTrue & ~pred);
    FP = sum(~yTrue & pred);  FN = sum(yTrue & ~pred);
    acc  = (TP + TN) / numel(yTrue);
    prec = TP / max(TP + FP, 1);
    rec  = TP / max(TP + FN, 1);
    spec = TN / max(TN + FP, 1);
    [~, ~, ~, auc] = perfcurve(double(yTrue), score(:), 1);
    vec = [100*acc, 100*(rec + spec)/2, 100*prec, 100*rec, 100*(1 - spec), auc];
end

function C = confCounts(yTrue, pred)
    yTrue = yTrue(:) > 0.5;  pred = pred(:) > 0.5;
    C = [sum(~yTrue & ~pred), sum(~yTrue & pred); sum(yTrue & ~pred), sum(yTrue & pred)];
end

function p = mcnemarP(b, c)
% Exact McNemar test (two-sided binomial on the discordant pairs); suitable for small b + c.
    n = b + c;
    if n == 0
        p = 1;
    else
        p = min(1, 2 * binocdf(min(b, c), n, 0.5));
    end
end

function printMain(res, names)
    hdr = {'Accuracy (%)','Bal. Acc. (%)','Precision (%)','Recall (%)','FAR (%)','AUC','Train (s)','Infer (ms)'};
    fmt = {'%.2f+/-%.2f','%.2f+/-%.2f','%.2f+/-%.2f','%.2f+/-%.2f','%.2f+/-%.2f','%.4f+/-%.4f','%.1f+/-%.1f','%.4f+/-%.4f'};
    fprintf('%-22s', 'Model');
    for j = 1:numel(hdr), fprintf('%16s', hdr{j}); end
    fprintf('\n%s\n', repmat('-', 1, 22 + 16*numel(hdr)));
    for m = 1:numel(names)
        fprintf('%-22s', names{m});
        for j = 1:numel(hdr)
            v = res(:, m, j);
            fprintf('%16s', sprintf(fmt{j}, mean(v), std(v)));
        end
        fprintf('\n');
    end
end

function plotCM(C, ttl)
% Confusion matrix with counts and row-normalised percentages.
    P = C ./ max(sum(C, 2), 1);
    imagesc(P, [0 1]);
    colormap(gca, flipud(gray(256)) * 0.6 + 0.4);
    axis square;
    set(gca, 'XTick', 1:2, 'XTickLabel', {'Normal', 'Attack'}, ...
             'YTick', 1:2, 'YTickLabel', {'Normal', 'Attack'});
    xlabel('Predicted');  ylabel('Actual');  title(ttl);
    for i = 1:2
        for j = 1:2
            if P(i,j) > 0.5, tc = 'w'; else, tc = 'k'; end
            text(j, i, sprintf('%d\n(%.1f%%)', C(i,j), 100*P(i,j)), ...
                'HorizontalAlignment', 'center', 'Color', tc, 'FontWeight', 'bold');
        end
    end
end

function writeLatex(fname, res, names)
    fid = fopen(fname, 'w');
    fprintf(fid, '%% Accuracy-related metrics (mean $\\pm$ std over runs)\n');
    fprintf(fid, '\\begin{tabular}{lcccccc}\n\\hline\n');
    fprintf(fid, 'Model & Acc. (\\%%) & Bal. Acc. (\\%%) & Prec. (\\%%) & Rec. (\\%%) & FAR (\\%%) & AUC \\\\\n\\hline\n');
    for m = 1:numel(names)
        v = @(j) [mean(res(:,m,j)), std(res(:,m,j))];
        a = v(1); b = v(2); c = v(3); d = v(4); e = v(5); f = v(6);
        fprintf(fid, '%s & %.2f $\\pm$ %.2f & %.2f $\\pm$ %.2f & %.2f $\\pm$ %.2f & %.2f $\\pm$ %.2f & %.2f $\\pm$ %.2f & %.4f $\\pm$ %.4f \\\\\n', ...
            names{m}, a(1), a(2), b(1), b(2), c(1), c(2), d(1), d(2), e(1), e(2), f(1), f(2));
    end
    fprintf(fid, '\\hline\n\\end{tabular}\n\n');
    fprintf(fid, '%% Computational cost\n\\begin{tabular}{lcc}\n\\hline\n');
    fprintf(fid, 'Model & Training time (s) & Inference (ms/sample) \\\\\n\\hline\n');
    for m = 1:numel(names)
        t = [mean(res(:,m,7)), std(res(:,m,7))];  q = [mean(res(:,m,8)), std(res(:,m,8))];
        fprintf(fid, '%s & %.1f $\\pm$ %.1f & %.4f $\\pm$ %.4f \\\\\n', names{m}, t(1), t(2), q(1), q(2));
    end
    fprintf(fid, '\\hline\n\\end{tabular}\n');
    fclose(fid);
end

function [X, y, atype, featNames] = loadRawEdgeIIoT(f, dropArtifacts, maxCats, extraKeep, verbose)
% Raw ML-EdgeIIoT-dataset.csv -> numeric feature matrix.
% Every column is imported as TEXT (readtable's type guessing turns text into NaN),
% then converted explicitly.
    authorsDrop = {'frame.time','ip.src_host','ip.dst_host','arp.src.proto_ipv4', ...
        'arp.dst.proto_ipv4','http.file_data','http.request.full_uri', ...
        'icmp.transmit_timestamp','http.request.uri.query','tcp.options', ...
        'tcp.payload','tcp.srcport','tcp.dstport','udp.port','mqtt.msg'};
    authorsDrop = setdiff(authorsDrop, extraKeep, 'stable');
    artifactDrop = {'tcp.seq','tcp.ack_raw','tcp.checksum','icmp.checksum', ...
        'udp.stream','icmp.seq_le'};
    catCols = {'http.request.method','http.referer','http.request.version', ...
        'dns.qry.name.len','mqtt.conack.flags','mqtt.protoname','mqtt.topic'};
    labelCols = {'Attack_label','Attack_type'};

    opts = detectImportOptions(f, 'VariableNamingRule', 'preserve');
    allNames = opts.VariableNames;
    drop = authorsDrop;
    if dropArtifacts, drop = [drop, artifactDrop]; end
    keep = setdiff(allNames, drop, 'stable');
    opts = setvartype(opts, 'string');
    opts.SelectedVariableNames = keep;
    T = readtable(f, opts);
    nRaw = height(T);

    y     = str2double(T.Attack_label);
    atype = string(T.Attack_type);
    feat  = setdiff(keep, labelCols, 'stable');

    cols = {};  names = {};  nanFrac = [];
    for i = 1:numel(feat)
        nm  = feat{i};
        col = strip(T.(nm));
        if ismember(nm, catCols)
            col(ismissing(col)) = "missing";
            % "0", "0.0", "0.00" must be ONE category (text formats can act as a label proxy)
            vNum  = str2double(col);
            isNum = ~isnan(vNum);
            col(isNum) = string(compose('%g', vNum(isNum)));
            [g, cats] = findgroups(col);
            cnt = accumarray(g, 1);
            [~, ord] = sort(cnt, 'descend');
            top = cats(ord(1:min(maxCats, numel(ord))));
            col(~ismember(col, top)) = "other";
            if verbose
                fprintf('  [%s] top categories (n, attack rate):\n', nm);
                for jj = 1:min(8, numel(top))
                    mm = (col == top(jj));
                    fprintf('     %-26s n=%7d  attack=%.3f\n', top(jj), nnz(mm), mean(y(mm)));
                end
            end
            u = unique(col);
            for j = 1:numel(u)
                cols{end+1}  = double(col == u(j)); %#ok<AGROW>
                names{end+1} = sprintf('%s__%s', matlab.lang.makeValidName(nm), ...
                                       matlab.lang.makeValidName(char(u(j)))); %#ok<AGROW>
                nanFrac(end+1) = 0; %#ok<AGROW>
            end
        else
            v = str2double(col);
            isHex = startsWith(col, "0x", 'IgnoreCase', true);
            if any(isHex)
                v(isHex) = hex2dec(cellstr(extractAfter(col(isHex), 2)));
            end
            cols{end+1}  = v;  names{end+1} = nm;  %#ok<AGROW>
            nanFrac(end+1) = mean(isnan(v)); %#ok<AGROW>
        end
    end
    X = [cols{:}];
    featNames = names;

    bad = nanFrac > 0.20;
    if any(bad)
        fprintf('Dropping columns with >20%% unparseable values: %s\n', strjoin(featNames(bad), ', '));
        X = X(:, ~bad);  featNames = featNames(~bad);
    end
    badRow = any(isnan(X), 2);
    X = X(~badRow,:);  y = y(~badRow);  atype = atype(~badRow);

    constant = std(X, 0, 1) == 0;
    X = X(:, ~constant);  featNames = featNames(~constant);

    [~, ia] = unique([X, y], 'rows', 'stable');
    nDup = size(X,1) - numel(ia);
    X = X(ia,:);  y = y(ia);  atype = atype(ia);
    featNames = featNames(:)';
    fprintf('Preprocessing: %d raw rows -> %d (removed %d NaN rows, %d duplicates); %d constant columns dropped.\n', ...
        nRaw, size(X,1), nnz(badRow), nDup, nnz(constant));
end
