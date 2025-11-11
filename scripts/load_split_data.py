import json, glob, random, numpy as np, torch, torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import f1_score, top_k_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV
from tqdm.auto import tqdm, trange

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device ➜", DEVICE)

ROOT       = Path.home() / "xc"      
SPECS_DIR  = ROOT / "specs"
shard_glob = sorted(glob.glob(str(SPECS_DIR / "shard_*.npz")))
assert shard_glob, "No shard_*.npz found – run the preprocessing notebook first"

X_list, y_list = [], []
for sh in shard_glob:
    d = np.load(sh, allow_pickle=False)
    X_list.append(d["X"])          # (N, 1, 128, T)
    y_list.append(d["y"])
X = np.concatenate(X_list).astype(np.float32)
y_sparse = np.concatenate(y_list).astype(np.int64)
print("windows:", X.shape, " | sparse labels:", len(np.unique(y_sparse)))

uniq = np.unique(y_sparse)
remap = {old:i for i, old in enumerate(uniq)}
y = np.vectorize(remap.get)(y_sparse)
n_classes = len(uniq)
print("dense classes:", n_classes)

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(sss.split(np.zeros(len(y)), y))
sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx   = next(sss2.split(np.zeros(len(temp_idx)), y[temp_idx]))
val_idx, test_idx   = temp_idx[val_idx], temp_idx[test_idx]
print(f"split sizes → train:{len(train_idx)} val:{len(val_idx)} test:{len(test_idx)}")
