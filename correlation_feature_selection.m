function [selectedIdx, selectedNames, corrScores] = correlation_feature_selection(X, y, featureNames, targetCount, redundancyThresh)
%CORRELATION_FEATURE_SELECTION  Reduce a large feature set to a smaller,
%   highly-informative, low-redundancy subset using Pearson correlation.
%
%   NOTE ON PROVENANCE: Ferrag et al. (Edge-IIoTset) describe reducing
%   1176 raw features to 61 "with high correlations," and Hasimi et al.
%   further narrow this to 19 ANN inputs. Neither paper publishes the
%   exact algorithm, threshold, or the resulting column list. This
%   function is therefore NOT a reproduction of their undisclosed method
%   — it is a standard, well-documented two-stage correlation filter
%   (relevance to target + redundancy removal) that implements the same
%   general idea described in the papers. Treat the selected columns as
%   a reasonable reconstruction, not the authors' actual 61/19 features.
%
%   INPUTS
%     X                 : [nSamples x nFeatures] raw feature matrix
%     y                 : [nSamples x 1] target/label vector (numeric;
%                         if categorical, convert to numeric codes first)
%     featureNames      : cellstr of length nFeatures with column names
%     targetCount       : how many features to keep (e.g. 61, then 19)
%     redundancyThresh  : drop a candidate feature if it correlates with
%                         an already-selected feature above this value
%                         (paper's Edge-IIoTset step; try 0.9 as default)
%
%   OUTPUTS
%     selectedIdx   : indices into original X columns, in selection order
%     selectedNames : corresponding feature names
%     corrScores    : |correlation with target| for each selected feature
%
%   USAGE (two-stage, matching the paper's 1176 -> 61 -> 19 narrative):
%     [idx61, names61, ~] = correlation_feature_selection(X, y, names, 61, 0.9);
%     X61 = X(:, idx61);
%     [idx19, names19, scores19] = correlation_feature_selection(X61, y, names61, 19, 0.9);

    if nargin < 5
        redundancyThresh = 0.9;
    end

    nFeatures = size(X, 2);
    targetCount = min(targetCount, nFeatures);

    % --- Step 1: relevance — |Pearson correlation| of each feature with target ---
    relevance = zeros(nFeatures, 1);
    for i = 1:nFeatures
        col = X(:, i);
        if std(col, 'omitnan') == 0 || any(isnan(col))
            % constant or NaN-containing columns are impute-filled by the
            % pipeline before this step; treat un-fillable ones as irrelevant
            col(isnan(col)) = mean(col, 'omitnan');
            if std(col, 'omitnan') == 0
                relevance(i) = 0;
                continue;
            end
        end
        R = corrcoef(col, y);
        relevance(i) = abs(R(1,2));
    end
    relevance(isnan(relevance)) = 0;

    % Rank features by relevance, most relevant first
    [~, rankOrder] = sort(relevance, 'descend');

    % --- Step 2: redundancy filter — greedily accept features that
    %     aren't too correlated with an already-accepted feature ---
    selectedIdx = [];
    for k = 1:numel(rankOrder)
        candidate = rankOrder(k);
        if isempty(selectedIdx)
            selectedIdx(end+1) = candidate; %#ok<AGROW>
        else
            candCol = X(:, candidate);
            isRedundant = false;
            for s = selectedIdx
                Rfeat = corrcoef(candCol, X(:, s));
                if abs(Rfeat(1,2)) > redundancyThresh
                    isRedundant = true;
                    break;
                end
            end
            if ~isRedundant
                selectedIdx(end+1) = candidate; %#ok<AGROW>
            end
        end
        if numel(selectedIdx) >= targetCount
            break;
        end
    end

    % If redundancy filtering was too aggressive to reach targetCount,
    % top up with the next-highest-relevance features regardless of redundancy
    if numel(selectedIdx) < targetCount
        remaining = setdiff(rankOrder, selectedIdx, 'stable');
        needed = targetCount - numel(selectedIdx);
        selectedIdx = [selectedIdx, remaining(1:min(needed, numel(remaining)))'];
    end

    selectedNames = featureNames(selectedIdx);
    corrScores = relevance(selectedIdx);
end
