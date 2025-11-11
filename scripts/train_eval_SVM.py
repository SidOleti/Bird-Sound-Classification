# Linear-SVM  TRAIN + EVAL
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, top_k_accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1) mean & std over time  →  (N, 256)
X_mean = X.mean(-1).squeeze(1)      # (N,128)
X_std  = X.std (-1).squeeze(1)      # (N,128)
X_flat = np.concatenate([X_mean, X_std], axis=1).astype(np.float32)  # (N,256)

# 2) standardise  →  PCA-128  (linear SVM likes more dims than RBF)
scaler = StandardScaler().fit(X_flat[train_idx])
Xp     = scaler.transform(X_flat)

pca = PCA(n_components=128, whiten=True, random_state=0).fit(Xp[train_idx])
Xp  = pca.transform(Xp)

# 3) Linear SVM with balanced class weights
param_grid = {'C': [0.1, 1, 10, 100]}
svc  = LinearSVC(class_weight='balanced', dual=False, max_iter=10_000)

gcv = GridSearchCV(
    svc, param_grid, cv=3, n_jobs=1,         # n_jobs=1 → lower RAM
    scoring='f1_macro', verbose=0
)
gcv.fit(Xp[train_idx], y[train_idx])

svm_best = gcv.best_estimator_
print("✓ best params", gcv.best_params_)

# 4) test-set metrics
preds_svm  = svm_best.predict(Xp[test_idx])
scores_svm = svm_best.decision_function(Xp[test_idx])     # signed distance

macro_svm = f1_score(y[test_idx], preds_svm, average="macro")
top3_svm  = top_k_accuracy_score(y[test_idx], scores_svm, k=3,
                                 labels=np.arange(n_classes))
print(f"SVM  macro-F1 {macro_svm:.3f}   |   top-3 acc {top3_svm:.3f}")

# 5) confusion matrix (normalised)
cm_svm = confusion_matrix(y[test_idx], preds_svm,
                          labels=np.arange(n_classes), normalize="true")

plt.figure(figsize=(8, 6))
sns.heatmap(cm_svm, cmap="Blues", square=True, cbar=True,
            xticklabels=False, yticklabels=False)
plt.title(f"Linear-SVM Normalised Confusion Matrix  (macro-F1 {macro_svm:.3f})")
plt.xlabel("Predicted label"); plt.ylabel("True label"); plt.tight_layout()
plt.show()
