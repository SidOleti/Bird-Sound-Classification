# labels.py  (run once to map species labels to numbers)
import json, glob, numpy as np, pathlib, shutil

APP_DIR   = pathlib.Path(__file__).parent
SPECS_DIR = pathlib.Path.home() / "xc" / "specs"

# 1) find which indices were actually used in the shards
labels_in_shards = set()
for sh in glob.glob(str(SPECS_DIR / "shard_*.npz")):
    labels_in_shards.update(np.load(sh, allow_pickle=False)["y"])
labels_in_shards = sorted(labels_in_shards)          # 0-based integers, len == 79

# 2) load the over-full mapping
j = APP_DIR / "label2idx.json"
with open(j) as f:
    label2idx = json.load(f)

# 3) keep only labels whose index is in the shard set
trimmed = {lab: idx for lab, idx in label2idx.items()
           if idx in labels_in_shards}

assert len(trimmed) == len(labels_in_shards) == 79, "trim failed!"
backup = j.with_suffix(".bak")
shutil.copy(j, backup)         
j.write_text(json.dumps(trimmed, indent=2))
print(f"✔ wrote trimmed label2idx.json with 79 species (backup → {backup.name})")
