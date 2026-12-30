% ============================================================
% PREPROCESSING SCRIPT FOR DANGER AUDIO DATASET
% Dataset: Danger_Audio_Dataset.mat
% Operations:
%   1) DC offset removal
%   2) Amplitude normalization
%   3) Resampling (40 kHz -> 16 kHz)
%   4) Light leading/trailing silence trimming
%   5) Pre-emphasis
% Output: Preprocessed_Danger_Audio_Dataset.mat
% ============================================================

targetFs = 16000;
P = repo_paths();
load(fullfile(P.fd, 'Danger_Audio_Dataset.mat'));   % audioData, labels, Fs (see README)
numFiles = numel(audioData);

preprocessedAudio = cell(numFiles,1);

%% 2. PROCESS EACH AUDIO SIGNAL
for i = 1:numFiles

    x = audioData{i};
    x = x(:);                      % ensure column vector

    % --------------------------------------------------------
    % DC OFFSET REMOVAL
    % --------------------------------------------------------
    x = x - mean(x);

    % --------------------------------------------------------
    % AMPLITUDE NORMALIZATION
    % --------------------------------------------------------
    maxVal = max(abs(x));
    if maxVal > 0
        x = x / maxVal;
    end

    % --------------------------------------------------------
    % RESAMPLING (40 kHz -> 16 kHz)
    % --------------------------------------------------------
    if Fs ~= targetFs
        x = resample(x, targetFs, Fs);
    end

    % --------------------------------------------------------
    % LIGHT SILENCE TRIMMING (LEADING & TRAILING ONLY)
    % --------------------------------------------------------
    frameLen = round(0.02 * targetFs);   % 20 ms
    hopLen   = frameLen;

    energy = buffer(x.^2, frameLen, frameLen - hopLen, 'nodelay');
    frameEnergy = mean(energy, 1);

    thresh = 0.001 * max(frameEnergy);
    idx = find(frameEnergy > thresh);

    if ~isempty(idx)
        startSample = max(1, (idx(1)-1)*hopLen + 1);
        endSample   = min(length(x), idx(end)*hopLen);
        x = x(startSample:endSample);
    end

    % --------------------------------------------------------
    % PRE-EMPHASIS
    % --------------------------------------------------------
    preEmph = 0.97;
    x = filter([1 -preEmph], 1, x);

    % --------------------------------------------------------
    % STORE PREPROCESSED SIGNAL
    % --------------------------------------------------------
    preprocessedAudio{i} = x;

end

%% 3. SAVE PREPROCESSED DATASET
Fs_pre = targetFs;
save(fullfile(P.fd, 'Preprocessed_Danger_Audio_Dataset.mat'), ...
     'preprocessedAudio', 'Fs_pre', 'labels', '-v7.3');

disp('Preprocessing completed and saved successfully.');