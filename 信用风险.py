# -*- coding: utf-8 -*-
# @文件：信用风险.py
# @时间：2026/1/2 2:48
# @作者：于智淳
# @邮箱：3380065088@qq.com


from xgboost import XGBClassifier
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    roc_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, Dense, Dropout, Flatten, BatchNormalization
)
from tensorflow.keras.optimizers import Adam

import os

# 创建文件夹
output_dir = "使用sklearn实现"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 1. 读取数据
data_path = "synthetic_credit_risk.csv"
df = pd.read_csv(data_path)

# 2. 标签分布柱状图
label_counts = df["target"].value_counts().sort_index()

plt.figure(figsize=(5, 4))
label_counts.plot(kind="bar")
plt.xlabel("Label (0 = Non-risk, 1 = Risk)")
plt.ylabel("Count")
plt.title("Target Label Distribution")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "label_distribution.png"))
plt.close()

# 3. 从 type=0 中抽取 10%
df_0 = df[df["target"] == 0]
df_1 = df[df["target"] == 1]

df_0_sample = df_0.sample(frac=0.1, random_state=42)
df_sampled = pd.concat([df_0_sample, df_1]).sample(frac=1, random_state=42)

# 4. 特征 / 标签拆分
X = df_sampled.iloc[:, :-1]
y = df_sampled["target"]

# 5. 类别变量编码
categorical_cols = X.select_dtypes(include=["object"]).columns

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. 训练 / 测试集划分
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. XGBoost 建模
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# 8. 特征重要性（F-score）
booster = model.get_booster()
fscore_dict = booster.get_score(importance_type="weight")

importance_df = pd.DataFrame([
    {
        "feature": X.columns[int(k[1:])],
        "fscore": v
    }
    for k, v in fscore_dict.items()
]).sort_values(by="fscore", ascending=False)

# 9. 绘制特征重要性柱状图（F-score）
plt.figure(figsize=(8, 6))

plt.barh(
    importance_df["feature"],
    importance_df["fscore"]
)

plt.gca().invert_yaxis()
plt.xlabel("F-score (Split Count)")
plt.title("XGBoost Feature Importance (F-score)")

for i, v in enumerate(importance_df["fscore"]):
    plt.text(v, i, str(int(v)), va="center", ha="left")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_importance.png"))
plt.close()

selected_features = [
    'avg_transaction_amount',
    'last_payment_delay_days',
    'internal_score_v2',
    'monthly_income',
    'debt_ratio',
    'age',
    'credit_utilization',
    'transaction_count_30d'
]

X = X[selected_features]
y = df_sampled["target"]

# 重新编码和标准化
for col in X.select_dtypes(include="object").columns:
    X[col] = LabelEncoder().fit_transform(X[col])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 重新划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 决策树
dt_param = {
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    dt_param,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1
)
dt_grid.fit(X_train, y_train)
dt_model = dt_grid.best_estimator_

# 随机森林
rf_param = {
    "n_estimators": [200, 400],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "class_weight": ["balanced"]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_param,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1
)
rf_grid.fit(X_train, y_train)
rf_model = rf_grid.best_estimator_

# CNN
X_train_cnn = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_cnn  = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# 修复CNN模型创建错误
cnn_model = Sequential()
cnn_model.add(Conv1D(16, kernel_size=2, activation="relu", input_shape=(X_train.shape[1], 1)))
cnn_model.add(BatchNormalization())
cnn_model.add(Conv1D(32, kernel_size=2, activation="relu"))
cnn_model.add(BatchNormalization())
cnn_model.add(Flatten())
cnn_model.add(Dense(64, activation="relu"))
cnn_model.add(Dropout(0.4))
cnn_model.add(Dense(1, activation="sigmoid"))

cnn_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(weights))

cnn_model.fit(
    X_train_cnn, y_train,
    epochs=40,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=0
)

# 统一评估函数
def evaluate_model(model, X, y, is_cnn=False):
    if is_cnn:
        y_prob = model.predict(X).ravel()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)

    precision, recall, _ = precision_recall_curve(y, y_prob)
    auprc = auc(recall, precision)

    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

    sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn)
    f1 = f1_score(y, y_pred)
    auc_roc = roc_auc_score(y, y_prob)

    return {
        "Sn": sn,
        "Sp": sp,
        "F1": f1,
        "AUC": auc_roc,
        "AUPRC": auprc,
        "Acc": acc
    }, y_prob

# 模型评估
dt_metrics, dt_prob = evaluate_model(dt_model, X_test, y_test)
rf_metrics, rf_prob = evaluate_model(rf_model, X_test, y_test)
cnn_metrics, cnn_prob = evaluate_model(cnn_model, X_test_cnn, y_test, is_cnn=True)

results = pd.DataFrame.from_dict(
    {
        "Decision Tree": dt_metrics,
        "Random Forest": rf_metrics,
        "CNN": cnn_metrics
    },
    orient="index"
)

print(results)

# ROC 曲线
plt.figure(figsize=(7,6))

for name, prob in {
    "Decision Tree": dt_prob,
    "Random Forest": rf_prob,
    "CNN": cnn_prob
}.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, prob):.3f})")

plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_comparison.png"))
plt.close()

# PR 曲线
plt.figure(figsize=(7,6))

for name, prob in {
    "Decision Tree": dt_prob,
    "Random Forest": rf_prob,
    "CNN": cnn_prob
}.items():
    precision, recall, _ = precision_recall_curve(y_test, prob)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUPRC={pr_auc:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pr_comparison.png"))
plt.close()

# 决策树ROC
plt.figure(figsize=(7,4))

for name, prob in {
    "Decision Tree": dt_prob
}.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, prob):.3f})")

plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Decision Tree ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "decision_tree_roc.png"))
plt.close()

# 决策树PRC
plt.figure(figsize=(7,4))

for name, prob in {
    "Decision Tree": dt_prob
}.items():
    precision, recall, _ = precision_recall_curve(y_test, prob)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUPRC={pr_auc:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Decision Tree Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "decision_tree_pr.png"))
plt.close()