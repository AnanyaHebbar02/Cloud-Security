function results = train_ann_cloud_security(X, Y, hiddenLayerSize, trainIdx, valIdx, testIdx, opts)
%TRAIN_ANN_CLOUD_SECURITY  Feed-forward ANN training + evaluation,
%   reproducing Hasimi et al. Section 3.3-3.4 and Section 4.
%
%   INPUTS
%     X               : [nSamples x nFeatures] selected, imputed features (unnormalized)
%     Y               : [nSamples x 1] target (0/1 label, or continuous)
%     hiddenLayerSize : hidden neurons (paper: 16)
%     trainIdx/valIdx/testIdx : row indices of each split (made in run_pipeline.m)
%     opts.algorithms : cell array, any of 'trainlm','trainbr','trainscg'
%     opts.epochs     : maximum training epochs
%
%   Normalization is fitted on the TRAIN rows only and then applied to all rows.
%   For a 0/1 target, all reported metrics (accuracy, precision, recall, F1,
%   confusion matrix, MSE) are computed on the held-out TEST rows only.

    if nargin < 3 || isempty(hiddenLayerSize)
        hiddenLayerSize = 16;
    end
    if nargin < 6 || isempty(trainIdx)
        rng(1);
        nAll = size(X, 1);
        p = randperm(nAll);
        nTr = round(0.70 * nAll);
        nVa = round(0.15 * nAll);
        trainIdx = p(1:nTr);
        valIdx   = p(nTr+1 : nTr+nVa);
        testIdx  = p(nTr+nVa+1 : end);
    end
    if nargin < 7 || isempty(opts)
        opts = struct();
    end
    if ~isfield(opts, 'algorithms'), opts.algorithms = {'trainlm', 'trainbr', 'trainscg'}; end
    if ~isfield(opts, 'epochs'),     opts.epochs = 1000; end

    trainIdx = trainIdx(:)'; valIdx = valIdx(:)'; testIdx = testIdx(:)';

    if islogical(Y)
        Y = double(Y(:));
    elseif isstring(Y) || iscellstr(Y) || iscategorical(Y)
        Y = str2double(string(Y(:)));
    else
        Y = double(Y(:));
    end

    finiteY = Y(isfinite(Y));
    isBinaryTarget = ~isempty(finiteY) && all(ismember(unique(finiteY), [0 1]));

    %% Normalization (min-max to [0,1], per feature) - settings from TRAIN rows only
    [~, psX] = mapminmax(X(trainIdx, :)', 0, 1);
    X_norm = mapminmax('apply', X', psX)';

    if isBinaryTarget
        Y_norm = Y;   % already 0/1
    else
        [~, psY] = mapminmax(Y(trainIdx)', 0, 1);
        Y_norm = mapminmax('apply', Y', psY)';
    end

    inputs  = X_norm';   % (features x samples), as required by fitnet
    targets = Y_norm';

    %% Choose algorithms
    allFcns  = {'trainlm', 'trainbr', 'trainscg'};
    allNames = {'Levenberg-Marquardt', 'Bayesian Regularization', 'Scaled Conjugate Gradient'};
    [found, loc] = ismember(opts.algorithms, allFcns);
    if ~all(found)
        error('Unknown training algorithm in opts.algorithms. Use trainlm, trainbr and/or trainscg.');
    end
    trainFcns = allFcns(loc);
    trainFcnNames = allNames(loc);

    results = struct();

    for i = 1:numel(trainFcns)
        fprintf('\n=== Training with %s (%s) ===\n', trainFcnNames{i}, trainFcns{i});

        net = fitnet(hiddenLayerSize, trainFcns{i});

        % Sigmoid (logsig) on hidden and output layers - paper Eqs. 2-5
        net.layers{1}.transferFcn = 'logsig';
        net.layers{2}.transferFcn = 'logsig';

        % IMPORTANT: fitnet rescales targets to [-1, 1] by default, but a
        % logsig output can only produce values in (0, 1). After MATLAB
        % reverses that rescaling, every prediction lands in (0.5, 1), so
        % everything is classified "attack". We already scale the inputs
        % ourselves and the targets are already 0/1, so switch both off.
        net.inputs{1}.processFcns  = {};
        net.outputs{2}.processFcns = {};

        % Fixed split chosen in run_pipeline.m (70 / 15 / 15)
        net.divideFcn = 'divideind';
        net.divideParam.trainInd = trainIdx;
        net.divideParam.valInd   = valIdx;
        net.divideParam.testInd  = testIdx;

        net.trainParam.epochs = opts.epochs;
        net.trainParam.showWindow = false;

        [net, tr] = train(net, inputs, targets);
        outputs = net(inputs);

        oTest = outputs(testIdx);
        fprintf('Test outputs: min %.4f | mean %.4f | max %.4f | std %.4f\n', ...
            min(oTest), mean(oTest), max(oTest), std(oTest));
        if std(oTest) < 1e-3
            warning('Network output is almost constant - it did not learn anything.');
        end

        testPerf = perform(net, targets(:, testIdx), outputs(:, testIdx));
        fprintf('Test MSE: %.6f\n', testPerf);

        results.(trainFcns{i}).net = net;
        results.(trainFcns{i}).tr = tr;
        results.(trainFcns{i}).perf = testPerf;
        results.(trainFcns{i}).outputs = outputs;
        results.(trainFcns{i}).name = trainFcnNames{i};

        if isBinaryTarget
            % --- Classification metrics on the held-out TEST rows only ---
            predClass = outputs(testIdx) > 0.5;
            trueClass = targets(testIdx) > 0.5;

            C = confusionmat(trueClass(:), predClass(:), 'Order', [false true]);
            TN = C(1,1); FP = C(1,2);
            FN = C(2,1); TP = C(2,2);

            accuracy  = (TP + TN) / max(TP + TN + FP + FN, 1);
            precision = TP / max(TP + FP, 1);
            recall    = TP / max(TP + FN, 1);
            f1 = 2 * precision * recall / max(precision + recall, eps);

            trainAcc = mean((outputs(trainIdx) > 0.5) == (targets(trainIdx) > 0.5));

            fprintf('Test rows: %d\n', numel(testIdx));
            fprintf('Test accuracy  = %.4f   (train accuracy, for comparison = %.4f)\n', accuracy, trainAcc);
            fprintf('Test precision = %.4f\n', precision);
            fprintf('Test recall    = %.4f\n', recall);
            fprintf('Test F1 score  = %.4f\n', f1);

            results.(trainFcns{i}).accuracy = accuracy;
            results.(trainFcns{i}).precision = precision;
            results.(trainFcns{i}).recall = recall;
            results.(trainFcns{i}).f1 = f1;
            results.(trainFcns{i}).trainAccuracy = trainAcc;
            results.(trainFcns{i}).confusionMatrix = [TN FP; FN TP];

            figure('Name', sprintf('Confusion Matrix (test) - %s', trainFcnNames{i}), 'NumberTitle', 'off');
            confMatForPlot = [TN FP; FN TP];
            imagesc(confMatForPlot);
            colormap(flipud(gray));
            colorbar;
            set(gca, 'XTick', 1:2, 'XTickLabel', {'Normal (0)', 'Attack (1)'}, ...
                     'YTick', 1:2, 'YTickLabel', {'Normal (0)', 'Attack (1)'});
            xlabel('Predicted'); ylabel('Actual');
            title(sprintf('%s - Test accuracy %.2f%%', trainFcnNames{i}, accuracy*100));
            for r = 1:2
                for c = 1:2
                    text(c, r, num2str(confMatForPlot(r,c)), 'HorizontalAlignment', 'center', ...
                         'Color', 'red', 'FontSize', 12, 'FontWeight', 'bold');
                end
            end
        else
            % --- Regression evaluation (paper Fig. 3/4 style) ---
            trainMask = tr.trainMask{1}(:).';
            valMask   = tr.valMask{1}(:).';
            testMask  = tr.testMask{1}(:).';

            trainTargets = targets(trainMask);
            valTargets   = targets(valMask);
            testTargets  = targets(testMask);

            trainOutputs = outputs(trainMask);
            valOutputs   = outputs(valMask);
            testOutputs  = outputs(testMask);

            trainValid = isfinite(trainTargets) & isfinite(trainOutputs);
            valValid   = isfinite(valTargets) & isfinite(valOutputs);
            testValid  = isfinite(testTargets) & isfinite(testOutputs);
            allValid   = isfinite(targets) & isfinite(outputs);

            trainTargets = trainTargets(trainValid);
            trainOutputs = trainOutputs(trainValid);
            valTargets   = valTargets(valValid);
            valOutputs   = valOutputs(valValid);
            testTargets  = testTargets(testValid);
            testOutputs  = testOutputs(testValid);
            allTargets   = targets(allValid);
            allOutputs   = outputs(allValid);

            hasVar = ~isempty(trainTargets) && ~isempty(valTargets) && ~isempty(testTargets) && ...
                     numel(unique(trainTargets)) > 1 && numel(unique(trainOutputs)) > 1 && ...
                     numel(unique(valTargets)) > 1   && numel(unique(valOutputs)) > 1 && ...
                     numel(unique(testTargets)) > 1  && numel(unique(testOutputs)) > 1 && ...
                     numel(unique(allTargets)) > 1   && numel(unique(allOutputs)) > 1;

            if hasVar
                figure('Name', sprintf('Regression - %s', trainFcnNames{i}), 'NumberTitle', 'off');
                plotregression(trainTargets, trainOutputs, 'Training', ...
                               valTargets, valOutputs, 'Validation', ...
                               testTargets, testOutputs, 'Test', ...
                               allTargets, allOutputs, 'All');
            else
                warning('Skipping regression plot for %s because the data are empty or constant.', ...
                    trainFcnNames{i});
            end
        end

        figure('Name', sprintf('Training Performance - %s', trainFcnNames{i}), 'NumberTitle', 'off');
        plotperform(tr);
    end

    %% Summary
    if isBinaryTarget
        fprintf('\n=== Summary (held-out TEST rows): Accuracy / Precision / Recall / F1 ===\n');
        for i = 1:numel(trainFcns)
            r = results.(trainFcns{i});
            fprintf('%-28s : Acc = %.4f | Prec = %.4f | Rec = %.4f | F1 = %.4f | Test MSE = %.6f\n', ...
                r.name, r.accuracy, r.precision, r.recall, r.f1, r.perf);
        end
    else
        fprintf('\n=== Summary: test MSE and R by training algorithm ===\n');
        for i = 1:numel(trainFcns)
            r = results.(trainFcns{i});
            tt = targets(testIdx); oo = r.outputs(testIdx);
            if numel(unique(tt)) > 1 && numel(unique(oo)) > 1
                R = corrcoef(tt, oo);
                rVal = R(1,2);
            else
                rVal = NaN;
            end
            fprintf('%-28s : Test MSE = %.6f | R = %.5f\n', r.name, r.perf, rVal);
        end
    end
end
