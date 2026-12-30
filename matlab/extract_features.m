% ============================================================
% 
% Dataset : Preprocessed_Danger_Audio_Dataset.mat
% Output  : Danger_Audio_Features.mat
%
% Rows    : 19339
% Columns : Number of normalized features
% ============================================================

clear; clc;

%% 1. LOAD DATA
P = repo_paths();
load(fullfile(P.fd, 'Preprocessed_Danger_Audio_Dataset.mat')); 
% preprocessedAudio, Fs_pre, labels

Fs = Fs_pre;
numFiles = numel(preprocessedAudio);

%% 2. FRAME PARAMETERS
frameLen = round(0.025 * Fs);   % 25 ms
hopLen   = round(0.010 * Fs);   % 10 ms
win      = hamming(frameLen,'periodic');
overlap  = frameLen - hopLen;

%% 3. INITIALIZE
FeatureMatrix = [];

%% 4. FEATURE EXTRACTION LOOP
for i = 1:numFiles

    x = preprocessedAudio{i};
    x = x(:);

    %% ---------------- MFCC + DELTA + DELTA-DELTA ----------------
    mfcc_coeffs = mfcc(x, Fs, ...
        'Window', win, ...
        'OverlapLength', overlap, ...
        'NumCoeffs', 13);

    d1 = diff(mfcc_coeffs);
    d2 = diff(d1);

    mfcc_coeffs = mfcc_coeffs(3:end,:);
    d1 = d1(2:end,:);
    d2 = d2;

    mfcc_all = [mfcc_coeffs d1 d2];

    mfcc_mean = mean(mfcc_all,1);
    mfcc_std  = std(mfcc_all,0,1);

    feat_mfcc = [mfcc_mean mfcc_std];

    %% ---------------- PITCH FEATURES ----------------
    f0 = pitch(x, Fs, ...
        'WindowLength', frameLen, ...
        'OverlapLength', overlap);

    voiced = f0(f0 > 0);

    if isempty(voiced)
        pitch_mean = 0;
        pitch_std  = 0;
        pitch_rng  = 0;
        voiced_ratio = 0;
    else
        pitch_mean = mean(voiced);
        pitch_std  = std(voiced);
        pitch_rng  = max(voiced) - min(voiced);
        voiced_ratio = numel(voiced) / numel(f0);
    end

    feat_pitch = [pitch_mean pitch_std pitch_rng voiced_ratio];

    %% ---------------- ENERGY FEATURES ----------------
    frames = buffer(x, frameLen, overlap, 'nodelay');
    ste = sum(frames.^2,1);

    energy_mean = mean(ste);
    energy_std  = std(ste);
    rms_energy  = rms(x);

    p = ste / (sum(ste) + eps);
    energy_entropy = -sum(p .* log2(p + eps));

    feat_energy = [energy_mean energy_std rms_energy energy_entropy];

    %% ---------------- SPECTRAL FEATURES ----------------
    sc = spectralCentroid(x, Fs, ...
        'Window', win, ...
        'OverlapLength', overlap);

    sf = spectralFlux(x, Fs, ...
        'Window', win, ...
        'OverlapLength', overlap);

    sr = spectralRolloffPoint(x, Fs, ...
        'Window', win, ...
        'OverlapLength', overlap);

    se = spectralEntropy(x, Fs, ...
        'Window', win, ...
        'OverlapLength', overlap);

    feat_spec = [ ...
        mean(sc) std(sc) ...
        mean(sf) ...
        mean(sr) ...
        mean(se)];

    %% ---------------- ZERO CROSSING RATE ----------------
    zcr = zerocrossrate(x, ...
        'WindowLength', frameLen, ...
        'OverlapLength', overlap);

    feat_zcr = [mean(zcr) std(zcr)];

    %% ---------------- FINAL FEATURE VECTOR ----------------
    featureVector = [ ...
        feat_mfcc ...
        feat_pitch ...
        feat_energy ...
        feat_spec ...
        feat_zcr ];

    FeatureMatrix = [FeatureMatrix; featureVector];

end

%% 5. FEATURE NAMES (FIXED ORDER)
numMFCC = size(mfcc_all,2);

featureNames = {};
for k = 1:numMFCC
    featureNames{end+1} = ['MFCCdyn_Mean_' num2str(k)];
end
for k = 1:numMFCC
    featureNames{end+1} = ['MFCCdyn_Std_' num2str(k)];
end

featureNames = [featureNames, ...
    {'Pitch_Mean','Pitch_Std','Pitch_Range','Voiced_Ratio'}, ...
    {'Energy_Mean','Energy_Std','RMS_Energy','Energy_Entropy'}, ...
    {'SpecCent_Mean','SpecCent_Std','SpecFlux_Mean','SpecRoll_Mean','SpecEntropy_Mean'}, ...
    {'ZCR_Mean','ZCR_Std'}];

%% 6. NORMALIZATION (Z-SCORE, COLUMN-WISE)
mu  = mean(FeatureMatrix,1);
sig = std(FeatureMatrix,0,1) + eps;

FeatureMatrix = (FeatureMatrix - mu) ./ sig;

%% 7. SAVE OUTPUT
save(fullfile(P.fd, 'Danger_Audio_Features.mat'), ...
    'FeatureMatrix','labels','featureNames','mu','sig','-v7.3');

disp('Feature extraction completed successfully.');
