% ============================================================
% multi-condition (noise-augmented) training for the handcrafted SVM
% (reference split, seed 1). Each training clip is used clean AND once with
% white or pink noise at a random SNR in [0, 20] dB. Test conditions are the
% same as in run_noise_clean_training.m. Feature ranking (selected 40) and hyperparameters are
% unchanged; z-score statistics are refitted on the augmented training set.
% Output: output/results_noise_training.mat, console table
% ============================================================
clear; clc; warning('off','all');
P = repo_paths(); C = rerun_common();
H = load(fullfile(P.fd, 'Danger_Audio_Features.mat'));
F.fileNames = clip_names();
G = load(fullfile(P.out, 'results_guardian.mat'));
D = load(fullfile(P.fd, 'Preprocessed_Danger_Audio_Dataset.mat'));
X = H.FeatureMatrix .* H.sig + H.mu; y = double(H.labels(:));
s = 1; S = C.makeSplit(F.fileNames, y, s, 0.20); sel = G.R{s}.sel;
trIdx = find(S.train); teIdx = find(S.test); ytr = y(trIdx); yte = y(teIdx);
rng(7);
noisy = @(x, typ, snr) addnz(x, typ, snr);
Xaug = zeros(numel(trIdx), 99);
for i = 1:numel(trIdx)
    typ = 1 + (rand > 0.5); snr = 20*rand;
    Xaug(i,:) = features99(noisy(D.preprocessedAudio{trIdx(i)}, typ, snr), 16000);
    if mod(i, 3000) == 0, fprintf('train %d / %d\n', i, numel(trIdx)); end
end
Xtr = [X(trIdx,:); Xaug]; Ytr = [ytr; ytr];
mu = mean(Xtr,1); sg = std(Xtr,0,1); sg(sg==0) = 1; Ztr = (Xtr - mu)./sg;
mdl = fitcecoc(Ztr(:,sel), Ytr, 'Coding','onevsone', 'Learners', ...
    templateSVM('KernelFunction','gaussian','KernelScale',11.955,'BoxConstraint',458.714,'Standardize',true));
snrs = [Inf 20 10 5 0]; types = {'white','pink'}; acc = nan(2, numel(snrs)); f1 = acc;
rng(2026);
for t = 1:2
    for q = 1:numel(snrs)
        if isinf(snrs(q)) && t > 1, acc(t,q) = acc(1,q); f1(t,q) = f1(1,q); continue; end
        Xn = zeros(numel(teIdx), 99);
        for i = 1:numel(teIdx)
            Xn(i,:) = features99(noisy(D.preprocessedAudio{teIdx(i)}, t, snrs(q)), 16000);
        end
        yp = predict(mdl, (Xn(:,sel) - mu(sel))./sg(sel)); M = C.metrics(yte, yp);
        acc(t,q) = M.acc; f1(t,q) = M.f1;
        fprintf('%-5s SNR %4g dB | acc %.2f | F1 %.2f\n', types{t}, snrs(q), M.acc, M.f1);
        save(fullfile(P.out, 'results_noise_training.mat'), 'acc', 'f1', 'snrs', 'types');
    end
end
disp('DONE');

function x = addnz(xp, typ, snr)
x = filter(1, [1 -0.97], xp(:));                     % undo pre-emphasis
if ~isinf(snr)
    if typ == 1, nz = randn(size(x)); else, nz = pinknoise(numel(x)); end
    nz = nz * sqrt(mean(x.^2) / (mean(nz.^2) * 10^(snr/10)));
    x = x + nz;
end
x = x - mean(x); x = x / max(abs(x) + eps);
x = filter([1 -0.97], 1, x);
end
