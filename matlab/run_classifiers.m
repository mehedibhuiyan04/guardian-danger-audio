% ============================================================
% GUARDIAN leak-free rerun (handcrafted 99 -> top-40, SVM/KNN/Tree/Ensemble)
% - class-stratified, recording-disjoint 80/20 split, 10 seeds
% - z-score fitted on training partition only
% - feature ranking on training partition only, recording-grouped 5-fold CV
% - hyperparameters fixed (from earlier Classification Learner tuning)
% ============================================================
clear; clc; warning('off','all');
P0 = repo_paths(); fd = P0.fd;
C = rerun_common();
H = load(fullfile(fd, 'Danger_Audio_Features.mat'));   % FeatureMatrix (z-scored on ALL rows), mu, sig
F.fileNames = clip_names();
X = H.FeatureMatrix .* H.sig + H.mu;                     % undo full-data z-score
y = double(H.labels(:)); names = H.featureNames;
assert(numel(F.fileNames) == size(X,1));
deployedIdx = [54 53 52 55 4 56 97 95 12 49 85 90 51 48 96 91 46 50 89 86 47 5 87 8 45 9 6 60 58 59 57 11 93 7 1 44 72 68 98 14];   % subset embedded in the application
seeds = 1:10; K = 5; topN = 40;
grp = {1:84, 85:88, 89:92, 93:97, 98:99};  grpName = {'Cepstral','Pitch','Energy','Spectral','ZCR'};

mk.SVM  = @(X,y) fitcecoc(X, y, 'Coding','onevsone', 'Learners', ...
           templateSVM('KernelFunction','gaussian','KernelScale',11.955,'BoxConstraint',458.714,'Standardize',true));
mk.KNN  = @(X,y) fitcknn(X, y, 'NumNeighbors',1, 'Distance','cityblock', 'DistanceWeight','squaredinverse', 'Standardize',true);
mk.Tree = @(X,y) fitctree(X, y, 'MaxNumSplits',646, 'SplitCriterion','deviance');
mk.Ens  = @(X,y) fitcensemble(X, y, 'Method','AdaBoostM2', 'NumLearningCycles',247, 'LearnRate',0.99737, ...
           'Learners', templateTree('MaxNumSplits',264));
models = {'SVM','KNN','Tree','Ens'};

R = {};
outFile = fullfile(P0.out, 'results_guardian.mat');
for s = seeds
    t0 = tic;
    S = C.makeSplit(F.fileNames, y, s, 0.20);
    [Ztr, Zte] = C.zfit(X(S.train,:), X(S.test,:));
    ytr = y(S.train); yte = y(S.test); ktr = S.keys(S.train); origTe = S.isOrig(S.test);
    [order, score] = C.rankFeatures(Ztr, ytr, ktr, K, s);
    sel = order(1:topN)';
    r.seed = s; r.nTrain = sum(S.train); r.nTest = sum(S.test);
    r.nRecTrain = S.nRecTrain; r.nRecTest = S.nRecTest;
    r.testCounts = histcounts(yte, 0.5:1:3.5); r.order = order; r.score = score; r.sel = sel;
    r.overlapDeployed = numel(intersect(sel, deployedIdx));
    for m = 1:numel(models)
        nm = models{m};
        tt = tic; mdl = mk.(nm)(Ztr(:,sel), ytr); r.(nm).trainTime = toc(tt);
        cm = compact(mdl);
        tp = tic; yp = predict(cm, Zte(:,sel)); r.(nm).testTime = toc(tp);
        r.(nm).M = C.metrics(yte, yp);
        r.(nm).Morig = C.metrics(yte(origTe), yp(origTe));
        r.(nm).bytes = C.bytesOf(cm);
        if s == 1, r.(nm).yp = yp; end
    end
    % deployed (app) 40-feature subset, SVM only
    mdl = mk.SVM(Ztr(:,deployedIdx), ytr); yp = predict(mdl, Zte(:,deployedIdx));
    r.SVMdeployed.M = C.metrics(yte, yp); r.SVMdeployed.Morig = C.metrics(yte(origTe), yp(origTe));
    if s == 1
        r.yte = yte; r.origTe = origTe; r.testIdx = find(S.test);
        % Top-N validation curve (grouped 5-fold CV inside train, Fine KNN as originally)
        Ns = [1 5 10 15 20 25 30 40 50 60 70 80 90 99];
        fold = C.groupFolds(ktr, ytr, K, 77); va = zeros(size(Ns));
        for a = 1:numel(Ns)
            cols = order(1:Ns(a)); yv = zeros(size(ytr));
            for k = 1:K
                mm = mk.KNN(Ztr(fold~=k,cols), ytr(fold~=k));
                yv(fold==k) = predict(mm, Ztr(fold==k,cols));
            end
            va(a) = 100*mean(yv==ytr);
        end
        r.curveN = Ns; r.curveValKNN = va;
        % SVM test accuracy vs N (ablation on subset size)
        NsT = [10 20 30 40 60 99]; ta = zeros(size(NsT));
        for a = 1:numel(NsT)
            cols = order(1:NsT(a)); mm = mk.SVM(Ztr(:,cols), ytr);
            ta(a) = 100*mean(predict(mm, Zte(:,cols))==yte);
        end
        r.sizeN = NsT; r.sizeTestSVM = ta;
        % Feature-group ablation: SVM on all 99 minus one group, and each group alone
        for g = 1:numel(grp)
            keep = setdiff(1:99, grp{g});
            mm = mk.SVM(Ztr(:,keep), ytr); r.ablDrop(g) = 100*mean(predict(mm, Zte(:,keep))==yte);
            mm = mk.SVM(Ztr(:,grp{g}), ytr); r.ablOnly(g) = 100*mean(predict(mm, Zte(:,grp{g}))==yte);
        end
        r.ablNames = grpName; r.selNames = names(sel);
    end
    r.elapsed = toc(t0);
    R{end+1} = r; %#ok<SAGROW>
    save(outFile, 'R', 'seeds', 'topN', 'deployedIdx', 'names');
    fprintf('seed %d done in %.0fs | SVM %.2f KNN %.2f Tree %.2f Ens %.2f | deployed-SVM %.2f | test n=%d (%s) rec %d/%d\n', ...
        s, r.elapsed, r.SVM.M.acc, r.KNN.M.acc, r.Tree.M.acc, r.Ens.M.acc, r.SVMdeployed.M.acc, r.nTest, mat2str(r.testCounts), r.nRecTrain, r.nRecTest);
    clear r
end
disp('GUARDIAN RERUN COMPLETE');
