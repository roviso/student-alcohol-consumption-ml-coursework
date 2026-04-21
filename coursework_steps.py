"""
CS7052NI Machine Learning Coursework
Student Alcohol Consumption Dataset
All steps: EDA -> Preprocessing -> Modelling -> Evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    classification_report, confusion_matrix, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110
RANDOM_STATE = 42

# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================

df = pd.read_csv("data/student_alcohol_consumption.csv")
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())


# =============================================================================
# STEP 2 — INITIAL DATA OVERVIEW
# =============================================================================

print("\n=== dtypes ===")
print(df.dtypes)

print("\n=== Missing values ===")
print(df.isnull().sum())

print("\n=== Duplicates ===")
print(df.duplicated().sum())

print("\n=== Descriptive statistics ===")
print(df.describe())

categorical_cols = df.select_dtypes(include="object").columns.tolist()
numeric_cols     = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
print(f"\nCategorical ({len(categorical_cols)}): {categorical_cols}")
print(f"Numeric     ({len(numeric_cols)}): {numeric_cols}")


# =============================================================================
# STEP 3 — EDA  (≥5 required for coursework; all 8 are here)
# =============================================================================

# --- EDA 1: Grade distributions (G1, G2, G3) ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, color in zip(axes, ["G1", "G2", "G3"], ["#4878D0", "#6ACC65", "#D65F5F"]):
    sns.histplot(df[col], bins=21, kde=True, ax=ax, color=color)
    ax.set_title(f"{col}  mean={df[col].mean():.1f}  std={df[col].std():.1f}",
                 fontweight="bold")
    ax.set_xlabel("Grade (0-20)")
    ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=1.2)
    ax.text(0.05, 0.88, f"G=0: n={(df[col]==0).sum()}", transform=ax.transAxes,
            color="red", fontsize=9)
plt.suptitle("EDA 1 — Grade Distributions (G1, G2, G3)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda1_grade_distributions.png", bbox_inches="tight")
plt.show()

print(f"\nG3=0 (possible dropout): {(df.G3==0).sum()} ({(df.G3==0).mean()*100:.1f}%)")
print(f"G3 < 10 (fail): {(df.G3<10).sum()} ({(df.G3<10).mean()*100:.1f}%)")
print(f"G3 >= 10 (pass): {(df.G3>=10).sum()} ({(df.G3>=10).mean()*100:.1f}%)")

# --- EDA 2: Alcohol consumption (Dalc & Walc) bar charts ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col, color in zip(axes, ["Dalc", "Walc"], ["#EE854A", "#956CB4"]):
    counts = df[col].value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values, color=color, edgecolor="white")
    ax.set_title(f"{col}  mean={df[col].mean():.2f}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Level (1=very low, 5=very high)")
    ax.set_ylabel("Students")
    ax.set_xticks(range(1, 6))
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                f"{val}\n({val/len(df)*100:.0f}%)", ha="center", va="bottom", fontsize=9)
plt.suptitle("EDA 2 — Alcohol Consumption (Dalc & Walc)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda2_alcohol_distributions.png", bbox_inches="tight")
plt.show()

# --- EDA 3: Correlation heatmap ---
corr_matrix = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(13, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            vmin=-1, vmax=1, ax=ax, linewidths=0.3, annot_kws={"size": 7})
ax.set_title("EDA 3 — Correlation Heatmap (Numeric Features)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda3_correlation_heatmap.png", bbox_inches="tight")
plt.show()

# --- EDA 4: G3 by Dalc and G3 by Walc (boxplots) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df.boxplot(column="G3", by="Dalc", ax=axes[0], patch_artist=True)
axes[0].set_title("G3 by Workday Alcohol (Dalc)", fontweight="bold")
axes[0].set_xlabel("Dalc (1=very low, 5=very high)")
axes[0].set_ylabel("Final Grade (G3)")
df.boxplot(column="G3", by="Walc", ax=axes[1], patch_artist=True)
axes[1].set_title("G3 by Weekend Alcohol (Walc)", fontweight="bold")
axes[1].set_xlabel("Walc (1=very low, 5=very high)")
axes[1].set_ylabel("Final Grade (G3)")
plt.suptitle("EDA 4 — Final Grade vs Alcohol Consumption", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda4_g3_by_alcohol.png", bbox_inches="tight")
plt.show()

# --- EDA 5: Absences outlier inspection ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].hist(df["absences"], bins=30, color="steelblue", edgecolor="white")
axes[0].set_title("absences — raw", fontweight="bold")
axes[1].boxplot(df["absences"], patch_artist=True,
                boxprops=dict(facecolor="steelblue", alpha=0.6))
axes[1].set_title("absences — boxplot", fontweight="bold")
axes[1].set_xticklabels([])
axes[2].hist(np.log1p(df["absences"]), bins=30, color="#6ACC65", edgecolor="white")
axes[2].set_title("log1p(absences)", fontweight="bold")
plt.suptitle("EDA 5 — Absences Outlier Inspection", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda5_absences_outlier.png", bbox_inches="tight")
plt.show()

print(f"\nabsences: min={df.absences.min()}, max={df.absences.max()}, "
      f"skew={df.absences.skew():.2f}, 95th pct={df.absences.quantile(0.95)}")

# --- EDA 6: G3 by sex, address, Pstatus, higher (boxplots) ---
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, col in zip(axes, ["sex", "address", "Pstatus", "higher"]):
    df.boxplot(column="G3", by=col, ax=ax, patch_artist=True)
    ax.set_title(f"G3 by {col}", fontweight="bold")
    ax.set_xlabel(col); ax.set_ylabel("G3")
plt.suptitle("EDA 6 — G3 by Demographic Variables", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda6_g3_by_demographics.png", bbox_inches="tight")
plt.show()

# --- EDA 7: Scatter plots — studytime, failures, absences vs G3 ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, ["studytime", "failures", "absences"]):
    ax.scatter(df[col], df["G3"], alpha=0.35, edgecolors="none", color="steelblue")
    m, b = np.polyfit(df[col], df["G3"], 1)
    x_line = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(x_line, m*x_line+b, color="red", linewidth=2)
    r = df[[col, "G3"]].corr().iloc[0, 1]
    ax.set_title(f"{col} vs G3  (r={r:.2f})", fontweight="bold")
    ax.set_xlabel(col); ax.set_ylabel("G3")
plt.suptitle("EDA 7 — Key Features vs Final Grade", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/eda7_feature_scatter.png", bbox_inches="tight")
plt.show()

# --- EDA 8: Top correlations with G3 (bar chart) ---
g3_corr = corr_matrix["G3"].drop("G3").sort_values(key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#D65F5F" if v < 0 else "#4878D0" for v in g3_corr.values]
ax.barh(g3_corr.index, g3_corr.values, color=colors, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("EDA 8 — Feature Correlation with G3", fontsize=12, fontweight="bold")
ax.set_xlabel("Pearson r"); ax.invert_yaxis()
plt.tight_layout()
plt.savefig("results/figures/eda8_g3_correlations.png", bbox_inches="tight")
plt.show()

print("\nTop 5 correlates with G3 (excl G1/G2):")
print(g3_corr.drop(["G1", "G2"], errors="ignore").head(5))


# =============================================================================
# STEP 4 — PREPROCESSING
# =============================================================================

# 4a. Decision on G3=0 rows (document your choice)
print(f"\nRows with G3=0: {(df.G3==0).sum()}")
# CHOICE: keep them (they represent very low achievers, not necessarily dropouts)
# To exclude instead: df = df[df.G3 > 0].copy()

# 4b. Log-transform absences before pipeline
df["absences"] = np.log1p(df["absences"])

# 4c. Define column groups
cat_cols = ["school", "sex", "address", "famsize", "Pstatus",
            "Mjob", "Fjob", "reason", "guardian"]
bin_cols = ["schoolsup", "famsup", "paid", "activities",
            "nursery", "higher", "internet", "romantic"]
num_cols = ["age", "Medu", "Fedu", "traveltime", "studytime",
            "failures", "famrel", "freetime", "goout",
            "Dalc", "Walc", "health", "absences"]

# 4d. Build preprocessor (fit on train only — no leakage)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols),
    ("bin", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), bin_cols),
])


# =============================================================================
# STEP 5 — TASK A: REGRESSION (predict G3)
# =============================================================================

# --- 5a. WITH G1 and G2 as features ---
features_with   = num_cols + cat_cols + bin_cols + ["G1", "G2"]
features_without = num_cols + cat_cols + bin_cols

num_cols_with = num_cols + ["G1", "G2"]

preprocessor_with = ColumnTransformer([
    ("num", StandardScaler(), num_cols_with),
    ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols),
    ("bin", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), bin_cols),
])

X_with    = df[features_with]
X_without = df[features_without]
y_reg     = df["G3"]

X_train_w, X_test_w, y_train, y_test = train_test_split(
    X_with, y_reg, test_size=0.2, random_state=RANDOM_STATE)
X_train_wo, X_test_wo, _, _ = train_test_split(
    X_without, y_reg, test_size=0.2, random_state=RANDOM_STATE)

# --- 5b. Define regression models ---
reg_models = {
    "Linear Regression":      LinearRegression(),
    "Decision Tree Reg":      DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest Reg":      RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    "KNN Reg":                KNeighborsRegressor(n_neighbors=5),
    "SVR":                    SVR(kernel="rbf"),
}

def evaluate_regression(models, X_train, X_test, y_train, y_test, preprocessor, label=""):
    results = []
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        r2   = r2_score(y_test, y_pred)
        cv   = cross_val_score(pipe, X_train, y_train, cv=5,
                               scoring="neg_root_mean_squared_error")
        results.append({
            "Model": name,
            "RMSE": round(rmse, 3),
            "MAE":  round(mae, 3),
            "R²":   round(r2, 3),
            "CV RMSE (mean)": round(-cv.mean(), 3),
            "CV RMSE (std)":  round(cv.std(), 3),
        })
        print(f"  {name:25s}  RMSE={rmse:.3f}  MAE={mae:.3f}  R²={r2:.3f}")
    print()
    return pd.DataFrame(results)

print("\n=== REGRESSION WITH G1 & G2 ===")
results_reg_with = evaluate_regression(
    reg_models, X_train_w, X_test_w, y_train, y_test, preprocessor_with, "WITH")

print("\n=== REGRESSION WITHOUT G1 & G2 ===")
results_reg_without = evaluate_regression(
    reg_models, X_train_wo, X_test_wo, y_train, y_test, preprocessor, "WITHOUT")

print("\nResults WITH G1/G2:")
print(results_reg_with.to_string(index=False))
print("\nResults WITHOUT G1/G2:")
print(results_reg_without.to_string(index=False))

# --- 5c. Plot: actual vs predicted for best model (Random Forest, WITH G1/G2) ---
best_reg_pipe = Pipeline([("prep", preprocessor_with),
                           ("model", RandomForestRegressor(n_estimators=100,
                                                           random_state=RANDOM_STATE))])
best_reg_pipe.fit(X_train_w, y_train)
y_pred_best = best_reg_pipe.predict(X_test_w)

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_test, y_pred_best, alpha=0.5, edgecolors="none", color="steelblue")
ax.plot([0, 20], [0, 20], "r--", linewidth=1.5)
ax.set_xlabel("Actual G3"); ax.set_ylabel("Predicted G3")
ax.set_title("Random Forest Reg — Actual vs Predicted (with G1/G2)", fontweight="bold")
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
ax.text(0.05, 0.92, f"RMSE={rmse_best:.3f}  R²={r2_score(y_test,y_pred_best):.3f}",
        transform=ax.transAxes, fontsize=9)
plt.tight_layout()
plt.savefig("results/figures/reg_actual_vs_predicted.png", bbox_inches="tight")
plt.show()

# --- 5d. Feature importance (Random Forest) ---
feature_names = (num_cols_with +
                 best_reg_pipe["prep"].named_transformers_["cat"]
                 .get_feature_names_out(cat_cols).tolist() +
                 best_reg_pipe["prep"].named_transformers_["bin"]
                 .get_feature_names_out(bin_cols).tolist())

importances = pd.Series(
    best_reg_pipe["model"].feature_importances_, index=feature_names
).sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(9, 5))
importances.plot(kind="barh", ax=ax, color="#4878D0", edgecolor="white")
ax.set_title("Top 15 Feature Importances — Random Forest Regression", fontweight="bold")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("results/figures/reg_feature_importance.png", bbox_inches="tight")
plt.show()

# --- 5e. Residuals plot ---
residuals = y_test - y_pred_best
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_pred_best, residuals, alpha=0.5, edgecolors="none", color="steelblue")
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_xlabel("Predicted G3"); axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted", fontweight="bold")
sns.histplot(residuals, kde=True, ax=axes[1], color="steelblue")
axes[1].set_title("Residual Distribution", fontweight="bold")
plt.suptitle("Regression Residual Analysis", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/reg_residuals.png", bbox_inches="tight")
plt.show()


# =============================================================================
# STEP 6 — TASK B: BINARY CLASSIFICATION (pass / fail)
# =============================================================================

df["pass_fail"] = (df["G3"] >= 10).astype(int)   # 1=pass, 0=fail
y_clf = df["pass_fail"]

X_train_cf, X_test_cf, y_train_cf, y_test_cf = train_test_split(
    X_without, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                               random_state=RANDOM_STATE),
    "Decision Tree Clf":   DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
    "Random Forest Clf":   RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
    "KNN Clf":             KNeighborsClassifier(n_neighbors=5),
    "SVM Clf":             SVC(kernel="rbf", class_weight="balanced", probability=True,
                               random_state=RANDOM_STATE),
}

print("\n=== BINARY CLASSIFICATION (pass/fail on G3) ===")
clf_results = []
trained_clf_pipes = {}

for name, model in clf_models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train_cf, y_train_cf)
    y_pred_cf = pipe.predict(X_test_cf)
    y_prob_cf = pipe.predict_proba(X_test_cf)[:, 1] if hasattr(model, "predict_proba") else None
    trained_clf_pipes[name] = pipe

    report = classification_report(y_test_cf, y_pred_cf, output_dict=True)
    auc = roc_auc_score(y_test_cf, y_prob_cf) if y_prob_cf is not None else None
    cv  = cross_val_score(pipe, X_train_cf, y_train_cf, cv=5, scoring="f1")

    clf_results.append({
        "Model":        name,
        "Accuracy":     round(report["accuracy"], 3),
        "F1 (macro)":   round(report["macro avg"]["f1-score"], 3),
        "F1 (pass)":    round(report["1"]["f1-score"], 3),
        "AUC":          round(auc, 3) if auc else "-",
        "CV F1 (mean)": round(cv.mean(), 3),
    })
    print(f"  {name:25s}  Acc={report['accuracy']:.3f}  "
          f"F1={report['macro avg']['f1-score']:.3f}  "
          f"AUC={auc:.3f if auc else 'N/A'}")
    print(classification_report(y_test_cf, y_pred_cf, target_names=["Fail","Pass"]))

clf_results_df = pd.DataFrame(clf_results)
print("\nClassification results summary:")
print(clf_results_df.to_string(index=False))

# --- Confusion matrices ---
fig, axes = plt.subplots(1, len(clf_models), figsize=(20, 4))
for ax, (name, pipe) in zip(axes, trained_clf_pipes.items()):
    y_pred_cf = pipe.predict(X_test_cf)
    ConfusionMatrixDisplay.from_predictions(
        y_test_cf, y_pred_cf, display_labels=["Fail","Pass"], ax=ax, colorbar=False)
    ax.set_title(name, fontsize=9, fontweight="bold")
plt.suptitle("Confusion Matrices — Binary Classification", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/clf_confusion_matrices.png", bbox_inches="tight")
plt.show()

# --- ROC curves ---
fig, ax = plt.subplots(figsize=(7, 6))
for name, pipe in trained_clf_pipes.items():
    if hasattr(pipe["model"], "predict_proba"):
        RocCurveDisplay.from_estimator(pipe, X_test_cf, y_test_cf, ax=ax, name=name)
ax.plot([0,1], [0,1], "k--", linewidth=0.8)
ax.set_title("ROC Curves — Binary Classification", fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/clf_roc_curves.png", bbox_inches="tight")
plt.show()


# =============================================================================
# STEP 7 — TASK C: MULTI-CLASS CLASSIFICATION (predict Walc level)
# =============================================================================

print("\n=== MULTI-CLASS CLASSIFICATION (predict Walc 1-5) ===")
print("Class distribution:")
print(df["Walc"].value_counts().sort_index())

y_walc = df["Walc"]
X_walc = df[num_cols + cat_cols + bin_cols].drop(columns=["Walc"], errors="ignore")

# Remove Walc from num_cols for this task
num_cols_walc = [c for c in num_cols if c != "Walc"]
features_walc = num_cols_walc + cat_cols + bin_cols

preprocessor_walc = ColumnTransformer([
    ("num", StandardScaler(), num_cols_walc),
    ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols),
    ("bin", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), bin_cols),
])

X_train_mc, X_test_mc, y_train_mc, y_test_mc = train_test_split(
    df[features_walc], y_walc, test_size=0.2, random_state=RANDOM_STATE, stratify=y_walc)

mc_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                               multi_class="auto", random_state=RANDOM_STATE),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
}

mc_results = []
for name, model in mc_models.items():
    pipe = Pipeline([("prep", preprocessor_walc), ("model", model)])
    pipe.fit(X_train_mc, y_train_mc)
    y_pred_mc = pipe.predict(X_test_mc)
    report = classification_report(y_test_mc, y_pred_mc, output_dict=True)
    cv = cross_val_score(pipe, X_train_mc, y_train_mc, cv=5, scoring="f1_macro")
    mc_results.append({
        "Model":           name,
        "Accuracy":        round(report["accuracy"], 3),
        "F1 Macro":        round(report["macro avg"]["f1-score"], 3),
        "CV F1 Macro":     round(cv.mean(), 3),
    })
    print(f"\n--- {name} ---")
    print(classification_report(y_test_mc, y_pred_mc))

print("\nMulti-class results:")
print(pd.DataFrame(mc_results).to_string(index=False))


# =============================================================================
# STEP 8 — TASK D: CLUSTERING (K-Means on lifestyle features)
# =============================================================================

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

print("\n=== CLUSTERING (K-Means on lifestyle/social features) ===")

lifestyle_features = ["studytime", "goout", "freetime", "Dalc", "Walc",
                      "health", "absences", "failures"]
X_cluster = df[lifestyle_features].copy()
scaler_cl = StandardScaler()
X_cluster_scaled = scaler_cl.fit_transform(X_cluster)

# Elbow + Silhouette to pick k
inertias, silhouettes = [], []
k_range = range(2, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_cluster_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_cluster_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(k_range), inertias, "bo-"); axes[0].set_xlabel("k")
axes[0].set_ylabel("Inertia"); axes[0].set_title("Elbow Method", fontweight="bold")
axes[1].plot(list(k_range), silhouettes, "go-"); axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette score"); axes[1].set_title("Silhouette Scores", fontweight="bold")
plt.suptitle("K-Means — Choosing k", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/clustering_elbow_silhouette.png", bbox_inches="tight")
plt.show()

best_k = k_range.start + int(np.argmax(silhouettes))
print(f"Best k by silhouette: {best_k}")

km_best = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
cluster_labels = km_best.fit_predict(X_cluster_scaled)
df["cluster"] = cluster_labels

# PCA for 2D visualisation
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_cluster_scaled)
fig, ax = plt.subplots(figsize=(7, 5))
for c in range(best_k):
    mask = cluster_labels == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f"Cluster {c}", alpha=0.6, edgecolors="none")
ax.set_title(f"K-Means Clusters (k={best_k}) — PCA 2D projection", fontweight="bold")
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.legend()
plt.tight_layout()
plt.savefig("results/figures/clustering_pca.png", bbox_inches="tight")
plt.show()

# Cluster profile
cluster_profile = df.groupby("cluster")[lifestyle_features + ["G3"]].mean().round(2)
print("\nCluster profiles (mean values):")
print(cluster_profile)


# =============================================================================
# STEP 9 — HYPERPARAMETER TUNING (Random Forest — best model)
# =============================================================================

print("\n=== HYPERPARAMETER TUNING — Random Forest Regression (without G1/G2) ===")
param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth":    [None, 5, 10],
    "model__min_samples_split": [2, 5],
}
rf_pipe = Pipeline([("prep", preprocessor),
                    ("model", RandomForestRegressor(random_state=RANDOM_STATE))])
grid_search = GridSearchCV(rf_pipe, param_grid, cv=5,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
grid_search.fit(X_train_wo, y_train)
print(f"Best params : {grid_search.best_params_}")
print(f"Best CV RMSE: {-grid_search.best_score_:.3f}")

y_pred_tuned = grid_search.best_estimator_.predict(X_test_wo)
print(f"Test RMSE   : {np.sqrt(mean_squared_error(y_test, y_pred_tuned)):.3f}")
print(f"Test R²     : {r2_score(y_test, y_pred_tuned):.3f}")


# =============================================================================
# STEP 10 — DECISION TREE VISUALISATION (for report)
# =============================================================================

print("\n=== DECISION TREE (Regression, max_depth=3, without G1/G2) ===")
dt_pipe = Pipeline([("prep", preprocessor),
                    ("model", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE))])
dt_pipe.fit(X_train_wo, y_train)

# Text representation
feature_names_out = (
    num_cols +
    dt_pipe["prep"].named_transformers_["cat"]
    .get_feature_names_out(cat_cols).tolist() +
    dt_pipe["prep"].named_transformers_["bin"]
    .get_feature_names_out(bin_cols).tolist()
)
print(export_text(dt_pipe["model"], feature_names=feature_names_out))

# Visual tree
from sklearn.tree import plot_tree
fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(dt_pipe["model"], feature_names=feature_names_out,
          filled=True, rounded=True, max_depth=3, fontsize=7, ax=ax)
ax.set_title("Decision Tree Regression (max_depth=3, without G1/G2)", fontweight="bold")
plt.tight_layout()
plt.savefig("results/figures/decision_tree_regression.png", bbox_inches="tight")
plt.show()


# =============================================================================
# STEP 11 — FINAL COMPARISON TABLE
# =============================================================================

print("\n" + "="*62)
print("  FINAL MODEL COMPARISON SUMMARY")
print("="*62)

print("\n--- Regression (G3 prediction) ---")
print("\nWITH G1 & G2:")
print(results_reg_with[["Model","RMSE","MAE","R²","CV RMSE (mean)"]].to_string(index=False))
print("\nWITHOUT G1 & G2:")
print(results_reg_without[["Model","RMSE","MAE","R²","CV RMSE (mean)"]].to_string(index=False))

print("\n--- Binary Classification (pass/fail) ---")
print(clf_results_df.to_string(index=False))

print("\n--- Multi-class Classification (Walc) ---")
print(pd.DataFrame(mc_results).to_string(index=False))

print("\n--- Clustering ---")
print(f"  K-Means with k={best_k}, silhouette={max(silhouettes):.3f}")
print(cluster_profile)

print("\n" + "="*62)
print("All plots saved to results/figures/")
print("="*62)
