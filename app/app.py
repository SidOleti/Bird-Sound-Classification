# app.py (CNN-only front-end)
import json, glob, torch, librosa, numpy as np, gradio as gr
from pathlib import Path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR, N_MELS = 32_000, 128

#1 load (or rebuild) label map
ROOT        = Path.home() / "xc"
LOCAL_JSON  = Path(__file__).parent / "label2idx.json"
XC_JSON     = ROOT / "manifests" / "label2idx.json"

def get_label_map():
    if LOCAL_JSON.exists():
        with open(LOCAL_JSON) as f: return json.load(f)
    if XC_JSON.exists():
        with open(XC_JSON) as f:   mapping = json.load(f)
    else:                           # regenerate from shards
        shards = glob.glob(str(ROOT / "specs" / "shard_*.npz"))
        if not shards: raise FileNotFoundError("No shards – run preprocessing first")
        labels = set()
        for sh in shards: labels.update(np.load(sh)["y"])
        mapping = {int(l): int(l) for l in labels}
    LOCAL_JSON.write_text(json.dumps(mapping))   # cache for next run
    return mapping

label2idx = get_label_map()
idx2label = {v: k for k, v in label2idx.items()}
n_classes = len(idx2label)

#2 CNN setup
def make_resnet18(n_cls):
    import torchvision.models as tv, torch.nn as nn
    net = tv.resnet18(weights=None)
    net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    net.fc    = nn.Linear(512, n_cls)
    return net

cnn = make_resnet18(n_classes).to(DEVICE)
cnn.load_state_dict(torch.load("resnet_bird_best.pt",
                               map_location=DEVICE,
                               weights_only=True))
cnn.eval()

#3 helpers
def wav_to_logmel(wav, sr):
    if wav.ndim > 1:
        wav = wav.mean(0)
    if sr != SR:
        wav = librosa.resample(y=wav, orig_sr=sr, target_sr=SR)  # ← keywords
    S = librosa.feature.melspectrogram(
        y=wav, sr=SR, n_mels=N_MELS, hop_length=512,
        n_fft=2048, power=2.0)
    return np.log1p(S).astype(np.float32)

def prep_for_cnn(S):
    T = 313
    if S.shape[1] < T: S = np.pad(S, ((0,0),(0,T-S.shape[1])))
    else:              S = S[:, :T]
    return torch.from_numpy(S[None, None])

def top3(labels, logits):
    idx = logits.argsort()[-3:][::-1]
    return [(labels[i], float(logits[i])) for i in idx]

#4 Inference func
def classify(audio):
    if audio is None: return "Upload or record a clip first!"
    sr, wav = audio
    wav = wav.astype(np.float32) / (np.abs(wav).max()+1e-8)
    S   = wav_to_logmel(wav, sr)
    with torch.no_grad(), torch.cuda.amp.autocast():
        logits = cnn(prep_for_cnn(S).to(DEVICE))[0].cpu().numpy()
    lines = [f"**{lab}** — score {sc:.3f}" for lab, sc in top3(idx2label, logits)]
    return "\n".join(lines)

#5 Gradio UI
iface = gr.Interface(
    fn=classify,
    inputs=gr.Audio(
        sources=["upload", "microphone"],   # ← updated
        type="numpy",
        label="Upload or record bird song (≤30 s)"),
    outputs=gr.Markdown(),
    title="Bird-Song Classifier (ResNet-18)",
    description="Returns the top-3 species guesses with raw scores."
)

if __name__ == "__main__":
    iface.launch()
