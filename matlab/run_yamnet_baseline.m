% ============================================================
% pretrained deep baseline (YAMNet embeddings + SVM) under the
% SAME 10 class-stratified recording-disjoint splits.
% Requires Audio Toolbox and the YAMNet model
% (run "audioPretrainedNetwork('yamnet')" once; MATLAB offers the download).
% Input audio: preprocessed clips (16 kHz, trimmed); pre-emphasis is undone
% exactly with filter(1,[1 -0.97],x) so YAMNet receives plain waveforms.
% Output: output/yamnet_embeddings.mat, output/results_yamnet.mat
% ============================================================
clear; clc; warning('off','all');
P = repo_paths(); C = rerun_common();
F.fileNames = clip_names();
embFile = fullfile(P.out, 'yamnet_embeddings.mat');

%% 1. Embeddings (computed once, then cached)
if ~isfile(embFile)
    D = load(fullfile(P.fd, 'Preprocessed_Danger_Audio_Dataset.mat'));   % about 2.3 GB
    y = double(D.labels(:)); n = numel(D.preprocessedAudio);
    assert(n == numel(F.fileNames), 'Clip count differs from splits/clips.csv');
    net = audioPretrainedNetwork("yamnet");
    names = string({net.Layers.Name}); disp(names(end-5:end));
    embLayer = names(find(contains(lower(names), "global_average"), 1));   % 1024-d YAMNet embedding
    if isempty(embLayer)
        error('No embedding layer found. Check the layer names above.');
    end
    fprintf('Using layer: %s\n', embLayer);
    E = zeros(n, 1024, 'single'); tEmb = zeros(n,1);
    for i = 1:n
        x = filter(1, [1 -0.97], D.preprocessedAudio{i}(:));     % undo pre-emphasis
        if numel(x) < 15600, x(end+1:15600) = 0; end            % YAMNet frame = 0.975 s
        t = tic;
        S = yamnetPreprocess(x, 16000);                          % 96 x 64 x 1 x nFrames
        e = predict(net, dlarray(single(S), "SSCB"), Outputs=embLayer);
        e = extractdata(e); e = reshape(e, 1024, []);
        E(i,:) = mean(e, 2)';
        tEmb(i) = toc(t);
        if mod(i, 1000) == 0, fprintf('%d / %d clips\n', i, n); end
    end
    w = whos('net'); netBytes = w.bytes;
    save(embFile, 'E', 'y', 'tEmb', 'netBytes', 'embLayer', '-v7.3');
    clear D
else
    load(embFile, 'E', 'y', 'tEmb', 'netBytes');
end
E = double(E);
fprintf('YAMNet size %.2f MB | embedding time %.2f ms/clip (median %.2f)\n', ...
    netBytes/1e6, 1e3*mean(tEmb), 1e3*median(tEmb));

%% 2. Classifiers on embeddings, same splits as the handcrafted rerun
mk.SVMrbf = @(X,y) fitcecoc(X, y, 'Coding','onevsone', 'Learners', ...
    templateSVM('KernelFunction','gaussian','KernelScale','auto','Standardize',true));
mk.SVMlin = @(X,y) fitcecoc(X, y, 'Coding','onevsone', 'Learners', ...
    templateSVM('KernelFunction','linear','Standardize',true));
models = fieldnames(mk);
R = struct([]);
for s = 1:10
    S = C.makeSplit(F.fileNames, y, s, 0.20);
    [Ztr, Zte] = C.zfit(E(S.train,:), E(S.test,:));
    ytr = y(S.train); yte = y(S.test); origTe = S.isOrig(S.test);
    R(s).seed = s;
    for m = 1:numel(models)
        nm = models{m};
        mdl = compact(mk.(nm)(Ztr, ytr)); yp = predict(mdl, Zte);
        R(s).(nm).M = C.metrics(yte, yp);
        R(s).(nm).Morig = C.metrics(yte(origTe), yp(origTe));
        R(s).(nm).bytes = C.bytesOf(mdl);
        if s == 1, R(s).(nm).yp = yp; R(s).yte = yte; end
    end
    save(fullfile(P.out, 'results_yamnet.mat'), 'R', 'netBytes', 'tEmb');
    fprintf('seed %2d | YAMNet+SVM(rbf) %.2f | YAMNet+SVM(lin) %.2f\n', s, R(s).SVMrbf.M.acc, R(s).SVMlin.M.acc);
end
G = load(fullfile(P.out, 'results_guardian.mat'));
hc = cellfun(@(r) r.SVM.M.acc, G.R);
for m = 1:numel(models)
    a = arrayfun(@(r) r.(models{m}).M.acc, R); f = arrayfun(@(r) r.(models{m}).M.f1, R);
    fprintf('%s: acc %.2f +/- %.2f | F1 %.2f +/- %.2f | classifier %.2f MB | Wilcoxon vs handcrafted p = %.3f (handcrafted wins %d/10)\n', ...
        models{m}, mean(a), std(a), mean(f), std(f), R(1).(models{m}).bytes/1e6, signrank(hc, a), sum(hc > a));
end
disp('DONE');
