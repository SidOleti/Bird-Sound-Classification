from collections import Counter
from tqdm.auto import tqdm
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score

# 1. weighted Cross-Entropy (sqrt-inv freq)
cls_freq = Counter(y[train_idx])
weights  = torch.tensor([1/np.sqrt(cls_freq[i]) for i in range(len(cls_freq))],
                        dtype=torch.float32, device=DEVICE)
criterion = torch.nn.CrossEntropyLoss(weight=weights)

# 2. optimiser + scheduler 
opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.3)

# 3. training loop + EARLY-STOP
EPOCHS      = 30
PATIENCE    = 3          # stop after 3 non-improving epochs
best_f1     = 0.0
best_state  = None
epochs_wait = 0          # counts epochs since last improvement

for epoch in range(1, EPOCHS + 1):
    # TRAINING 
    model.train()
    running_loss, train_preds, train_gts = 0.0, [], []

    for xb, yb in tqdm(train_ld, desc=f"Epoch {epoch:02d}/{EPOCHS}", leave=False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward(); opt.step()

        running_loss += loss.item() * xb.size(0)
        train_preds.extend(model(xb).argmax(1).cpu())
        train_gts.extend(yb.cpu())

    sched.step()

    train_loss = running_loss / len(train_ld.dataset)
    train_f1   = f1_score(train_gts, train_preds, average="macro")

    # VALIDATION
    model.eval(); val_preds, val_gts = [], []
    with torch.no_grad():
        for xb, yb in val_ld:
            logits = model(xb.to(DEVICE))
            val_preds.extend(logits.argmax(1).cpu())
            val_gts.extend(yb)
    val_f1 = f1_score(val_gts, val_preds, average="macro")

    # EARLY-STOP CHECKPOINT
    if val_f1 > best_f1 + 1e-4:          # tiny delta to ignore float noise
        best_f1, best_state = val_f1, model.state_dict()
        epochs_wait = 0
        improved = "↑"
    else:
        epochs_wait += 1
        improved = " "
    print(f"[{epoch:02d}] train_loss {train_loss:.4f} | "
          f"train_F1 {train_f1:.3f} | val_F1 {val_f1:.3f} {improved}")

    if epochs_wait >= PATIENCE:
        print(f"Early stopping: no val-F1 improvement for {PATIENCE} epochs.")
        break

# RESTORE BEST WEIGHTS & REPORT
model.load_state_dict(best_state)
print(f"\nBest validation macro-F1 = {best_f1:.3f}  (weights restored)")
torch.save(model.state_dict(), "resnet_bird_best.pt")
print("saved to resnet_bird_best.pt")
