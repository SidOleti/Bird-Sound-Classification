import numpy as np, soundfile as sf, librosa, math, hashlib

SR = 32000
N_MELS = 128
N_FFT  = 1024
HOP    = 320
SHARD  = 1024

def pcen_mel(wave):
    S = librosa.feature.melspectrogram(y=wave, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                       n_mels=N_MELS, fmin=50, fmax=12000, power=2.0)
    S = librosa.pcen(S, time_constant=0.06, eps=1e-6, power=0.5,
                     gain=0.98, bias=2.0).astype(np.float32)
    return S[None, ...]  # (1, H, W)

# map species -> idx
species = sorted(keep)
label2idx = {s:i for i,s in enumerate(species)}
(ROOT/'label2idx.json').write_text(json.dumps(label2idx), encoding='utf-8')

# helper for windows
def windows(T, L=WIN_SEC, stride=STRIDE_SEC):
    if T <= L:
        return [0.0]
    starts = []
    s = 0.0
    while s + L <= T:
        starts.append(s)
        s += stride
    if not starts or starts[-1] + L < T:
        starts.append(max(0.0, T - L))
    return starts

buf_X, buf_y, shard_idx = [], [], 0
def flush():
    global buf_X, buf_y, shard_idx
    out = SPECS_DIR / f'shard_{shard_idx:05d}.npz'
    np.savez_compressed(out, X=np.stack(buf_X), y=np.array(buf_y))
    print(f'📝 wrote {out}  ({len(buf_X)} samples)')
    shard_idx += 1; buf_X, buf_y = [], []

for wav in tqdm(list(WAV_DIR.rglob('*.wav'))):
    y, _ = sf.read(wav, dtype='float32')
    if y.ndim > 1:
        y = y.mean(axis=1)
    T = len(y)/SR
    sp = wav.parent.name  # Genus_species
    label = label2idx.get(sp)
    if label is None:
        continue
    for s in windows(T):
        start = int(s*SR); end = start + int(WIN_SEC*SR)
        wave = y[start:end]
        if len(wave) < int(WIN_SEC*SR):
            wave = np.pad(wave, (0, int(WIN_SEC*SR)-len(wave)))
        S = pcen_mel(wave)
        buf_X.append(S)
        buf_y.append(label)
        if len(buf_X) >= SHARD:
            flush()
if buf_X:
    flush()
print('Feature extraction complete')
