function f = features99(x, Fs)
% 99 handcrafted features for one preprocessed (trimmed, pre-emphasized) clip.
% Copy of the feature loop in extract_features.m (same order and settings).
x = x(:);
frameLen = round(0.025 * Fs); hopLen = round(0.010 * Fs);
win = hamming(frameLen, 'periodic'); overlap = frameLen - hopLen;
c = mfcc(x, Fs, 'Window', win, 'OverlapLength', overlap, 'NumCoeffs', 13);
d1 = diff(c); d2 = diff(d1);
A = [c(3:end,:) d1(2:end,:) d2];
fm = [mean(A,1) std(A,0,1)];
f0 = pitch(x, Fs, 'WindowLength', frameLen, 'OverlapLength', overlap);
v = f0(f0 > 0);
if isempty(v), fp = [0 0 0 0]; else, fp = [mean(v) std(v) max(v)-min(v) numel(v)/numel(f0)]; end
fr = buffer(x, frameLen, overlap, 'nodelay'); ste = sum(fr.^2, 1);
p = ste / (sum(ste) + eps);
fe = [mean(ste) std(ste) rms(x) -sum(p .* log2(p + eps))];
sc = spectralCentroid(x, Fs, 'Window', win, 'OverlapLength', overlap);
sf = spectralFlux(x, Fs, 'Window', win, 'OverlapLength', overlap);
sr = spectralRolloffPoint(x, Fs, 'Window', win, 'OverlapLength', overlap);
se = spectralEntropy(x, Fs, 'Window', win, 'OverlapLength', overlap);
fs = [mean(sc) std(sc) mean(sf) mean(sr) mean(se)];
z = zerocrossrate(x, 'WindowLength', frameLen, 'OverlapLength', overlap);
f = [fm fp fe fs mean(z) std(z)];
end
