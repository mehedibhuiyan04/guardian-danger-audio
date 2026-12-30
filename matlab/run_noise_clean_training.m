% ============================================================
% robustness of the handcrafted SVM to additive noise
% (reference split, seed 1). The model is trained on clean training clips;
% white and pink noise are added to the TEST clips at fixed SNRs, and
% preprocessing and all 99 features are recomputed for every noisy clip.
% Output: output/results_noise.mat, console table
% ============================================================
clear; clc; warning('off','all');
P = repo_paths(); C = rerun_common();
H = load(fullfile(P.fd, 'Danger_Audio_Features.mat'));
F.fileNames = clip_names();
G = load(fullfile(P.out, 'results_guardian.mat'));
D = load(fullfile(P.fd, 'Preprocessed_Danger_Audio_Dataset.mat'));   % about 2.3 GB
X = H.FeatureMatrix .* H.sig + H.mu; y = double(H.labels(:));
s = 1; S = C.makeSplit(F.fileNames, y, s, 0.20);
[Ztr, ~, mu, sg] = C.zfit(X(S.train,:), X(S.test,:));
ytr = y(S.train); yte = y(S.test); sel = G.R{s}.sel;
mdl = fitcecoc(Ztr(:,sel), ytr, 'Coding','onevsone', 'Learners', ...
    templateSVM('KernelFunction','gaussian','KernelScale',11.955,'BoxConstraint',458.714,'Standardize',true));
teIdx = find(S.test); nTe = numel(teIdx);
snrs = [Inf 20 10 5 0]; types = {'white','pink'};
acc = nan(numel(types), numel(snrs)); f1 = acc;
rng(2026);
for t = 1:numel(types)
    for q = 1:numel(snrs)
        if isinf(snrs(q)) && t > 1, acc(t,q) = acc(1,q); f1(t,q) = f1(1,q); continue; end
        Xn = zeros(nTe, 99);
        for i = 1:nTe
            x = filter(1, [1 -0.97], D.preprocessedAudio{teIdx(i)}(:));   % undo pre-emphasis
            if ~isinf(snrs(q))
                if t == 1, nz = randn(size(x)); else, nz = pinknoise(numel(x)); end
                nz = nz * sqrt(mean(x.^2) / (mean(nz.^2) * 10^(snrs(q)/10)));
                x = x + nz;
            end
            x = x - mean(x); x = x / max(abs(x) + eps);             % re-apply DC and peak normalization
            x = filter([1 -0.97], 1, x);                             % re-apply pre-emphasis
            Xn(i,:) = features99(x, 16000);
        end
        Zn = (Xn - mu) ./ sg;
        yp = predict(mdl, Zn(:,sel)); M = C.metrics(yte, yp);
        acc(t,q) = M.acc; f1(t,q) = M.f1;
        fprintf('%-5s SNR %4g dB | acc %.2f | F1 %.2f\n', types{t}, snrs(q), M.acc, M.f1);
        save(fullfile(P.out, 'results_noise.mat'), 'acc', 'f1', 'snrs', 'types');
    end
end
fprintf('Clean reference accuracy from the rerun: %.2f\n', G.R{1}.SVM.M.acc);
disp('DONE');
