import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.impute import SimpleImputer

# load ur data
data = pd.read_csv("play_tennis_dataset.csv")

# preprocessing
data = data.drop("Day", axis=1)

data.replace("None", pd.NA, inplace=True)

imputer = SimpleImputer(strategy="most_frequent")

data = pd.DataFrame(
    imputer.fit_transform(data),
    columns=data.columns
)

print("\nDataset After Cleaning\n")
print(data)

# label encoding
encoders = {}

for column in data.columns:
    encoder = LabelEncoder()
    data[column] = encoder.fit_transform(data[column])
    encoders[column] = encoder

# features nd target
x = data.drop("Play", axis=1)
y = data["Play"]

# model DT
model = DecisionTreeClassifier(
    criterion="entropy",
    random_state=42
)

# train the model
model.fit(x, y)

print("\nModel Trained Successfully!")

# user input
print("\nEnter Weather Details\n")

outlook = input("Outlook (Sunny/Overcast/Rainy): ")
temperature = input("Temperature (Hot/Mild/Cool): ")
humidity = input("Humidity (High/Normal): ")
wind = input("Wind (Weak/Strong): ")

# encode the user input
outlook = encoders["Outlook"].transform([outlook])[0]
temperature = encoders["Temperature"].transform([temperature])[0]
humidity = encoders["Humidity"].transform([humidity])[0]
wind = encoders["Wind"].transform([wind])[0]

# input value dataframe
user_input = pd.DataFrame(
    [[outlook, temperature, humidity, wind]],
    columns=["Outlook", "Temperature", "Humidity", "Wind"]
)

# predict
prediction = model.predict(user_input)

# convert
result = encoders["Play"].inverse_transform(prediction)

# display
print("\nPrediction")
print("------------------------------------------------")
if result[0] == "Yes":
    print(" Yes! You can Play Tennis.")
else:
    print(" No! Don't Play Tennis.")
# =============================================================================
#  Startup Ecosystem Opportunity Prediction — Machine Learning Phase
#  Project  : Startup Ecosystem Opportunity Prediction
#  Author   : Academic Internship Project
#  Dataset  : startup_events_features.csv
# =============================================================================

# ─── Standard Library ────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

# ─── Third-Party Libraries ───────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                   # Non-interactive backend (saves to files)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# =============================================================================
# SECTION 1 — Load Dataset
# =============================================================================
print("=" * 70)
print("  STARTUP ECOSYSTEM OPPORTUNITY PREDICTION — ML PIPELINE")
print("=" * 70)

print("\n[1] Loading dataset ...")
df = pd.read_csv("startup_events_features.csv")

print(f"    ✔  Dataset loaded  |  Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
print(f"    Columns : {list(df.columns)}")

# =============================================================================
# SECTION 2 — Feature & Target Selection
# =============================================================================
print("\n[2] Selecting features and target variable ...")

# Input features used for model training
FEATURE_COLS = ["sourcecountry", "sector", "keyword_count", "Year", "Month", "Quarter"]

# Binary target variable (1 = Positive opportunity, 0 = Negative)
TARGET_COL = "target"

X = df[FEATURE_COLS].copy()
y = df[TARGET_COL].copy()

print(f"    ✔  Features : {FEATURE_COLS}")
print(f"    ✔  Target   : '{TARGET_COL}'  (Classes: {sorted(y.unique())})")
print(f"    ✔  Class distribution:\n{y.value_counts().rename({0: 'Negative (0)', 1: 'Positive (1)'}).to_string()}")

# =============================================================================
# SECTION 3 — Encode Categorical Columns
# =============================================================================
print("\n[3] Encoding categorical columns using LabelEncoder ...")

# Preserve original country and sector values for later scoring
df["Country"] = df["sourcecountry"].copy()

label_encoders = {}
CATEGORICAL_COLS = ["sourcecountry", "sector"]

for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le
    print(f"    ✔  '{col}' → encoded  |  Classes: {list(le.classes_)}")

# =============================================================================
# SECTION 4 — Train / Test Split  (80 : 20)
# =============================================================================
print("\n[4] Splitting dataset into training and testing sets (80 : 20) ...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"    ✔  Training samples : {X_train.shape[0]}")
print(f"    ✔  Testing  samples : {X_test.shape[0]}")

# =============================================================================
# SECTION 5 — Train Models
# =============================================================================
print("\n[5] Training Machine Learning models ...")

# ── Model 1 : Logistic Regression ────────────────────────────────────────────
print("\n    ▶  Training Logistic Regression ...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
print("    ✔  Logistic Regression trained successfully.")

# ── Model 2 : Random Forest Classifier ───────────────────────────────────────
print("\n    ▶  Training Random Forest Classifier ...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
print("    ✔  Random Forest Classifier trained successfully.")

# =============================================================================
# SECTION 6 — Evaluate Both Models
# =============================================================================
print("\n[6] Evaluating both models ...")

def evaluate_model(name, y_true, y_pred):
    """
    Compute and print evaluation metrics for a given model.

    Parameters
    ----------
    name   : str   — Model name for display purposes.
    y_true : array — Ground-truth labels.
    y_pred : array — Predicted labels.

    Returns
    -------
    dict containing accuracy, precision, recall, and f1.
    """
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    cr   = classification_report(y_true, y_pred,
                                 target_names=["Negative (0)", "Positive (1)"],
                                 zero_division=0)

    print(f"\n  {'─' * 60}")
    print(f"  Model         : {name}")
    print(f"  {'─' * 60}")
    print(f"  Accuracy      : {acc:.4f}")
    print(f"  Precision     : {prec:.4f}")
    print(f"  Recall        : {rec:.4f}")
    print(f"  F1-Score      : {f1:.4f}")
    print(f"\n  Confusion Matrix:\n{cm}")
    print(f"\n  Classification Report:\n{cr}")

    return {"name": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "cm": cm, "preds": y_pred}

lr_results = evaluate_model("Logistic Regression",     y_test, lr_preds)
rf_results = evaluate_model("Random Forest Classifier", y_test, rf_preds)

# =============================================================================
# SECTION 7 — Compare Models & Select the Best
# =============================================================================
print("\n[7] Comparing model performance based on Accuracy ...")

print(f"\n  {'Model':<30} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print(f"  {'─' * 70}")
for res in [lr_results, rf_results]:
    print(f"  {res['name']:<30} {res['accuracy']:>10.4f} {res['precision']:>10.4f} "
          f"{res['recall']:>10.4f} {res['f1']:>10.4f}")

# Pick the model with higher accuracy (Random Forest is likely winner)
if rf_results["accuracy"] >= lr_results["accuracy"]:
    best_model        = rf_model
    best_model_name   = "Random Forest Classifier"
    best_preds        = rf_preds
    second_model_name = "Logistic Regression"
else:
    best_model        = lr_model
    best_model_name   = "Logistic Regression"
    best_preds        = lr_preds
    second_model_name = "Random Forest Classifier"

print(f"\n  🏆  Best Model : {best_model_name}  "
      f"(Accuracy = {max(lr_results['accuracy'], rf_results['accuracy']):.4f})")

# =============================================================================
# SECTION 8 — Predict Startup Success Using Best Model
# =============================================================================
print(f"\n[8] Predicting startup success with {best_model_name} ...")

# Run the best model on the full dataset for opportunity scoring
X_full          = df[FEATURE_COLS].copy()
X_full["sourcecountry"] = label_encoders["sourcecountry"].transform(
    X_full["sourcecountry"].astype(str)
)
X_full["sector"] = label_encoders["sector"].transform(
    X_full["sector"].astype(str)
)

df["predicted_success"] = best_model.predict(X_full)

positive_count = df["predicted_success"].sum()
total_count    = len(df)
print(f"    ✔  Total samples   : {total_count}")
print(f"    ✔  Predicted +ve   : {positive_count} ({positive_count/total_count*100:.1f}%)")
print(f"    ✔  Predicted -ve   : {total_count - positive_count}")

# =============================================================================
# SECTION 9 — Startup Opportunity Score per Country–Sector Pair
# =============================================================================
print("\n[9] Calculating Startup Opportunity Score for every Country–Sector pair ...")

# Opportunity Score = (positive predictions / total predictions) × 100
# Grouped by the original (un-encoded) country and sector labels
opportunity = (
    df.groupby(["Country", "sector"])["predicted_success"]
    .agg(positive_count="sum", total_count="count")
    .reset_index()
)

opportunity["Opportunity Score"] = (
    opportunity["positive_count"] / opportunity["total_count"] * 100
).round(2)

# Build the final results DataFrame (columns as specified)
results_df = opportunity[["Country", "sector", "Opportunity Score"]].rename(
    columns={"sector": "Sector"}
)

# Sort by Opportunity Score in descending order
results_df = results_df.sort_values("Opportunity Score", ascending=False).reset_index(drop=True)

print(f"    ✔  {len(results_df)} unique Country–Sector pairs scored.")
print("\n    Top 15 Country–Sector Opportunity Scores:")
print(results_df.head(15).to_string(index=False))

# =============================================================================
# SECTION 10 — Save Results to CSV
# =============================================================================
print("\n[10] Saving opportunity scores to 'startup_opportunity_score.csv' ...")

results_df.to_csv("startup_opportunity_score.csv", index=False)
print("     ✔  File saved: startup_opportunity_score.csv")

# =============================================================================
# SECTION 11 — Visualisations
# =============================================================================
print("\n[11] Generating visualisation plots ...")

# ── Helper : Apply a consistent, clean style ──────────────────────────────────
PALETTE     = ["#4C72B0", "#DD8452"]      # Blue for LR, Orange for RF
BG_COLOR    = "#F8F9FA"
TITLE_FONT  = {"fontsize": 14, "fontweight": "bold", "pad": 12}
LABEL_FONT  = {"fontsize": 11}

sns.set_theme(style="whitegrid", font="DejaVu Sans")

# ── Plot 1 : Model Accuracy Comparison (Bar Chart) ───────────────────────────
fig1, ax1 = plt.subplots(figsize=(7, 5))
fig1.patch.set_facecolor(BG_COLOR)
ax1.set_facecolor(BG_COLOR)

model_names = ["Logistic\nRegression", "Random Forest\nClassifier"]
accuracies  = [lr_results["accuracy"], rf_results["accuracy"]]

bars = ax1.bar(model_names, accuracies, color=PALETTE, width=0.45,
               edgecolor="white", linewidth=1.2, zorder=3)

# Add value labels on top of each bar
for bar, acc in zip(bars, accuracies):
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.005,
        f"{acc:.4f}",
        ha="center", va="bottom",
        fontsize=12, fontweight="bold", color="#333333"
    )

ax1.set_title("Model Accuracy Comparison", **TITLE_FONT)
ax1.set_ylabel("Accuracy", **LABEL_FONT)
ax1.set_ylim(0, 1.10)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax1.tick_params(labelsize=11)
ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

plt.tight_layout()
plt.savefig("model_accuracy_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("     ✔  Saved: model_accuracy_comparison.png")

# ── Plot 2 : Top 10 Country-Sector Opportunity Scores ────────────────────────
top10 = results_df.head(10).copy()
top10["Label"] = top10["Country"] + " — " + top10["Sector"]

fig2, ax2 = plt.subplots(figsize=(11, 6))
fig2.patch.set_facecolor(BG_COLOR)
ax2.set_facecolor(BG_COLOR)

# Gradient colour map (high score = darker)
cmap   = plt.cm.Blues
norm   = plt.Normalize(top10["Opportunity Score"].min() - 5,
                        top10["Opportunity Score"].max())
colors = [cmap(norm(v)) for v in top10["Opportunity Score"]]

h_bars = ax2.barh(
    top10["Label"][::-1],
    top10["Opportunity Score"][::-1],
    color=colors[::-1],
    edgecolor="white", linewidth=0.8, height=0.6, zorder=3
)

# Add score labels inside / at end of each bar
for bar, score in zip(h_bars, top10["Opportunity Score"][::-1]):
    ax2.text(
        bar.get_width() - 1.5,
        bar.get_y() + bar.get_height() / 2,
        f"{score:.1f}%",
        va="center", ha="right",
        fontsize=10, fontweight="bold", color="white"
    )

ax2.set_title("Top 10 Country–Sector Startup Opportunity Scores", **TITLE_FONT)
ax2.set_xlabel("Opportunity Score (%)", **LABEL_FONT)
ax2.set_xlim(0, 115)
ax2.tick_params(labelsize=10)
ax2.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)

plt.tight_layout()
plt.savefig("top10_opportunity_scores.png", dpi=150, bbox_inches="tight")
plt.close()
print("     ✔  Saved: top10_opportunity_scores.png")

# ── Plot 3 : Confusion Matrices for both models (side-by-side) ───────────────
fig3, axes = plt.subplots(1, 2, figsize=(12, 5))
fig3.patch.set_facecolor(BG_COLOR)
fig3.suptitle("Confusion Matrices — Both Models", fontsize=15, fontweight="bold", y=1.02)

class_labels = ["Negative (0)", "Positive (1)"]
cms = [
    (lr_results["cm"], "Logistic Regression",      "#4C72B0"),
    (rf_results["cm"], "Random Forest Classifier",  "#DD8452"),
]

for ax, (cm_data, name, color) in zip(axes, cms):
    ax.set_facecolor(BG_COLOR)
    # Build a custom colour palette (light → dark) for this model's colour
    from matplotlib.colors import LinearSegmentedColormap
    cmap_model = LinearSegmentedColormap.from_list("", ["#FFFFFF", color])

    sns.heatmap(
        cm_data,
        annot=True,
        fmt="d",
        cmap=cmap_model,
        linewidths=2,
        linecolor="white",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"},
        cbar=False,
    )
    ax.set_title(name, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label",    fontsize=11)
    ax.tick_params(labelsize=9)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("     ✔  Saved: confusion_matrices.png")

# =============================================================================
# SECTION 12 — Final Summary
# =============================================================================
print("\n" + "=" * 70)
print("  PIPELINE COMPLETE — SUMMARY")
print("=" * 70)
print(f"  Best Model           : {best_model_name}")
print(f"  Best Accuracy        : {max(lr_results['accuracy'], rf_results['accuracy']):.4f}")
print(f"  Country-Sector Pairs : {len(results_df)}")
print(f"  Output CSV           : startup_opportunity_score.csv")
print(f"  Plots saved          :")
print(f"    • model_accuracy_comparison.png")
print(f"    • top10_opportunity_scores.png")
print(f"    • confusion_matrices.png")
print("=" * 70)
