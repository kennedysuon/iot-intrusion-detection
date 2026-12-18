"""
Baseline + Random Forest on the CIC-IoT2023 samples.

- Tunes max_depth on the validation set (macro-F1), plots the curve
- Retrains the best model on train + validation
- Evaluates on test vs. a most-frequent-class baseline
- Saves a confusion matrix, feature importances, and example errors

Run:  python train.py
Figures go to figures/, text results to results/

"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
                             ConfusionMatrixDisplay)

SEED = 42
N_TREES = 100
DEPTHS = [2, 4, 6, 8, 10, 15, 20, 30, None]
SUFFIX = "_noIAT"
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def load(split):
    df = pd.read_csv(f"data/{split}_sample.csv")
    return df.drop(columns=["cls"]), df["cls"]


def make_rf(depth):
    return RandomForestClassifier(n_estimators=N_TREES, max_depth=depth,
                                  class_weight="balanced", n_jobs=-1,
                                  random_state=SEED)


X_tr, y_tr = load("train")
X_va, y_va = load("validation")
X_te, y_te = load("test")
DROP = ["IAT", "Number", "Weight"]
X_tr, X_va, X_te = (X.drop(columns=DROP) for X in (X_tr, X_va, X_te))
print(f"train {X_tr.shape}, validation {X_va.shape}, test {X_te.shape}")

# ---------- 1. Tune max_depth on validation ----------
train_f1, val_f1 = [], []
for d in DEPTHS:
    rf = make_rf(d).fit(X_tr, y_tr)
    train_f1.append(f1_score(y_tr, rf.predict(X_tr), average="macro"))
    val_f1.append(f1_score(y_va, rf.predict(X_va), average="macro"))
    print(f"max_depth={str(d):>4}  train macro-F1={train_f1[-1]:.4f}  "
          f"val macro-F1={val_f1[-1]:.4f}")

best_i = int(np.argmax(val_f1))
best_depth = DEPTHS[best_i]
print(f"\nBest max_depth = {best_depth}")

labels = [str(d) for d in DEPTHS]
plt.figure(figsize=(7, 4.5))
plt.plot(labels, train_f1, marker="o", label="Training")
plt.plot(labels, val_f1, marker="o", label="Validation")
plt.scatter([labels[best_i]], [val_f1[best_i]], s=120, facecolors="none",
            edgecolors="red", label=f"Best (max_depth={best_depth})")
plt.xlabel("max_depth (None = unlimited)")
plt.ylabel("Macro-F1")
plt.title("Random Forest: macro-F1 vs. max_depth")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/val_curve_max_depth{SUFFIX}.png", dpi=150)
plt.close()

# ---------- 2. Final model on train + validation ----------
X_full = pd.concat([X_tr, X_va])
y_full = pd.concat([y_tr, y_va])
final = make_rf(best_depth).fit(X_full, y_full)
pred = final.predict(X_te)

# ---------- 3. Baseline ----------
base = DummyClassifier(strategy="most_frequent").fit(X_full, y_full)
base_pred = base.predict(X_te)

lines = [
    f"Best max_depth: {best_depth}",
    f"Baseline (always '{base.classes_[np.argmax(base.class_prior_)]}'): "
    f"macro-F1={f1_score(y_te, base_pred, average='macro'):.4f}  "
    f"accuracy={accuracy_score(y_te, base_pred):.4f}",
    f"Random Forest: macro-F1={f1_score(y_te, pred, average='macro'):.4f}  "
    f"accuracy={accuracy_score(y_te, pred):.4f}",
    "",
    classification_report(y_te, pred, digits=4),
]
report = "\n".join(lines)
print("\n" + report)
with open("results/test_results{SUFFIX}.txt", "w") as f:
    f.write(report)

# ---------- 4. Confusion matrix ----------
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_te, pred, normalize="true",
                                        values_format=".2f", ax=ax,
                                        cmap="Blues", colorbar=False)
ax.set_title("Test confusion matrix (rows normalized = recall)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("figures/confusion_matrix{SUFFIX}.png", dpi=150)
plt.close()

# ---------- 5. Feature importances ----------
imp = pd.Series(final.feature_importances_, index=X_full.columns).sort_values()
top = imp.tail(15)
plt.figure(figsize=(7, 5.5))
plt.barh(top.index, top.values)
plt.xlabel("Mean decrease in impurity")
plt.title("Top 15 feature importances")
plt.tight_layout()
plt.savefig("figures/feature_importances{SUFFIX}.png", dpi=150)
plt.close()
imp.sort_values(ascending=False).to_csv("results/feature_importances{SUFFIX}.csv")

# ---------- 6. Example errors  ----------
errs = X_te[pred != y_te].copy()
errs.insert(0, "true", y_te[pred != y_te].values)
errs.insert(1, "predicted", pred[pred != y_te])
errs.to_csv("results/misclassified{SUFFIX}.csv", index=False)
print(f"\n{len(errs)} test errors saved to results/misclassified{SUFFIX}.csv")
print("Most common confusions:")
print(errs.groupby(["true", "predicted"]).size().sort_values(ascending=False).head(8))