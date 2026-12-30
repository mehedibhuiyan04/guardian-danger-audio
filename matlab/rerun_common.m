function C = rerun_common()
% Shared helpers for the leak-free rerun (Oct 2026).
% Fixes: (1) parent-ID parsing (string key = class + filename prefix),
%        (2) class-stratified recording-level 80/20 split,
%        (3) train-only z-score, (4) recording-grouped CV for ranking.
C.makeSplit   = @makeSplit;
C.groupFolds  = @groupFolds;
C.zfit        = @zfit;
C.metrics     = @metrics;
C.rankFeatures = @rankFeatures;
C.bytesOf     = @bytesOf;
end

function [keys, isOrig] = parentKeys(fileNames, labels)
n = numel(fileNames);
keys = strings(n,1); isOrig = false(n,1);
for i = 1:n
    [~, name, ~] = fileparts(fileNames{i});
    parts = split(string(name), "_");
    keys(i) = string(labels(i)) + "|" + strtrim(parts(1));
    isOrig(i) = numel(parts) == 2;   % "<rec>_<sec>.wav" = un-augmented original
end
end

function S = makeSplit(fileNames, labels, seed, testFrac)
% Class-stratified, recording-disjoint split.
[keys, isOrig] = parentKeys(fileNames, labels);
trainMask = false(numel(labels),1); testMask = trainMask;
cls = unique(labels);
for c = 1:numel(cls)
    idx = find(labels == cls(c));
    u = unique(keys(idx));
    rng(seed*100 + c);
    u = u(randperm(numel(u)));
    nTest = round(testFrac*numel(u));
    testKeys = u(1:nTest);
    inTest = ismember(keys(idx), testKeys);
    testMask(idx(inTest)) = true; trainMask(idx(~inTest)) = true;
end
S.train = trainMask; S.test = testMask; S.keys = keys; S.isOrig = isOrig;
S.nRecTrain = numel(unique(keys(trainMask))); S.nRecTest = numel(unique(keys(testMask)));
end

function fold = groupFolds(keys, labels, K, seed)
% Assign whole recordings to K folds, stratified by class.
fold = zeros(numel(keys),1);
cls = unique(labels);
for c = 1:numel(cls)
    idx = find(labels == cls(c));
    u = unique(keys(idx));
    rng(seed*1000 + c);
    u = u(randperm(numel(u)));
    f = mod(0:numel(u)-1, K)' + 1;
    [~, loc] = ismember(keys(idx), u);
    fold(idx) = f(loc);
end
end

function [Ztr, Zte, mu, sg] = zfit(Xtr, Xte)
mu = mean(Xtr,1); sg = std(Xtr,0,1); sg(sg==0) = 1;
Ztr = (Xtr - mu)./sg; Zte = (Xte - mu)./sg;
end

function M = metrics(y, yp)
cls = unique(y);
Cm = confusionmat(y, yp, 'Order', cls);
rec = diag(Cm)./sum(Cm,2); prec = diag(Cm)./max(sum(Cm,1)',1);
f1 = 2*rec.*prec./max(rec+prec, eps);
tn = zeros(numel(cls),1);
for k = 1:numel(cls)
    tn(k) = sum(Cm(:)) - sum(Cm(k,:)) - sum(Cm(:,k)) + Cm(k,k);
end
spec = tn./(tn + (sum(Cm,1)' - diag(Cm)));
M.acc = 100*mean(y==yp); M.prec = 100*mean(prec); M.rec = 100*mean(rec);
M.f1 = 100*mean(f1); M.spec = 100*mean(spec);
M.f1c = 100*f1'; M.recc = 100*rec'; M.precc = 100*prec'; M.C = Cm;
end

function [order, score] = rankFeatures(X, y, keys, K, seed)
% Univariate ranking: mean of Fine KNN (k=1) and Fine Tree (100 splits)
% accuracy, each feature alone, recording-grouped K-fold CV on TRAIN only.
fold = groupFolds(keys, y, K, seed);
p = size(X,2); accK = zeros(p,1); accT = zeros(p,1);
for j = 1:p
    yk = zeros(size(y)); yt = yk;
    for k = 1:K
        tr = fold~=k; te = fold==k;
        mk = fitcknn(X(tr,j), y(tr), 'NumNeighbors', 1);
        yk(te) = predict(mk, X(te,j));
        mt = fitctree(X(tr,j), y(tr), 'MaxNumSplits', 100);
        yt(te) = predict(mt, X(te,j));
    end
    accK(j) = mean(yk==y); accT(j) = mean(yt==y);
end
score = 100*(accK + accT)/2;
[~, order] = sort(score, 'descend');
end

function b = bytesOf(mdl) %#ok<INUSD>
w = whos('mdl'); b = w.bytes;
end
