import torch, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import f1_score, top_k_accuracy_score, confusion_matrix
from pathlib import Path

# 1. rebuild the SAME model skeleton 
def make_resnet18(n_cls):
    import torchvision.models as tv, torch.nn as nn
    net = tv.resnet18(weights=None)          # must match training arch
    net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    net.fc    = nn.Linear(512, n_cls)
    return net

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
n_classes = len(np.unique(y))                # y from earlier notebook
model = make_resnet18(n_classes).to(DEVICE)

# 2. load checkpoint
ckpt_path = Path("resnet_bird_best.pt")
assert ckpt_path.exists(), "checkpoint not found"
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
model.eval()
print("✓ checkpoint loaded")

# 3. run TEST set
logits_all, y_true = [], []
with torch.no_grad():
    for xb, yb in test_ld:                  
        logits = model(xb.to(DEVICE))
        logits_all.append(logits.cpu())
        y_true.extend(yb)
logits_all = torch.cat(logits_all).numpy()
y_true     = np.array(y_true)

preds      = logits_all.argmax(1)
macro_f1   = f1_score(y_true, preds, average="macro")
top3_acc   = top_k_accuracy_score(y_true, logits_all, k=3, labels=np.arange(n_classes))

print(f"TEST  macro-F1: {macro_f1:.3f}   |   top-3 acc: {top3_acc:.3f}")

# 4. confusion matrix (normalised)
cm = confusion_matrix(y_true, preds, labels=np.arange(n_classes), normalize="true")

plt.figure(figsize=(8, 6))
sns.heatmap(cm, cmap="Blues", cbar=True, square=True,
            xticklabels=False, yticklabels=False)
plt.title(f"Normalised Confusion Matrix  (macro-F1 {macro_f1:.3f})")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.tight_layout()
plt.show()
