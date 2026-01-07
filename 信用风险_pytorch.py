# -*- coding: utf-8 -*-
# @文件：信用风险_pytorch.py
# @时间：2026/1/5 12:48
# @作者：于智淳
# @邮箱：3380065088@qq.com


import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import time
from collections import Counter

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    roc_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

output_dir = "result"
os.makedirs(output_dir, exist_ok=True)


# 自编码算法实现
class CustomDecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def _gini(self, y):
        counter = Counter(y)
        n = len(y)
        impurity = 1.0
        for count in counter.values():
            prob = count / n
            impurity -= prob ** 2
        return impurity

    def _split(self, X, y, feature_idx, threshold):
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        return (X[left_mask], y[left_mask]), (X[right_mask], y[right_mask])

    def _best_split(self, X, y):
        n_samples, n_features = X.shape

        if n_samples < self.min_samples_split:
            return None, None

        best_gini = float('inf')
        best_feature = None
        best_threshold = None

        # 遍历所有特征
        for feature_idx in range(n_features):
            # 获取该特征的唯一值作为候选阈值
            thresholds = np.unique(X[:, feature_idx])

            for threshold in thresholds:
                # 分裂数据
                (X_left, y_left), (X_right, y_right) = self._split(X, y, feature_idx, threshold)

                # 检查最小叶子节点样本数
                if len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf:
                    continue

                # 计算加权Gini不纯度
                n_left, n_right = len(y_left), len(y_right)
                gini_left = self._gini(y_left)
                gini_right = self._gini(y_right)
                weighted_gini = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right

                # 更新最佳分裂
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold

    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)

        # 停止条件
        if (self.max_depth is not None and depth >= self.max_depth) or \
                n_samples < self.min_samples_split or \
                len(np.unique(y)) == 1:
            # 叶子节点：返回最常见的类别
            counter = Counter(y)
            return counter.most_common(1)[0][0]

        # 找到最佳分裂点
        feature_idx, threshold = self._best_split(X, y)

        if feature_idx is None:
            # 无法分裂，返回最常见的类别
            counter = Counter(y)
            return counter.most_common(1)[0][0]

        # 分裂数据
        (X_left, y_left), (X_right, y_right) = self._split(X, y, feature_idx, threshold)

        # 递归构建左右子树
        left_subtree = self._build_tree(X_left, y_left, depth + 1)
        right_subtree = self._build_tree(X_right, y_right, depth + 1)

        return {
            'feature_idx': feature_idx,
            'threshold': threshold,
            'left': left_subtree,
            'right': right_subtree
        }

    def fit(self, X, y):
        self.tree = self._build_tree(X, y)
        return self

    def _predict_one(self, x, tree):
        if not isinstance(tree, dict):
            return tree

        if x[tree['feature_idx']] <= tree['threshold']:
            return self._predict_one(x, tree['left'])
        else:
            return self._predict_one(x, tree['right'])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])

    def predict_proba(self, X):
        predictions = self.predict(X)
        # 简单返回0/1概率
        proba = np.zeros((len(predictions), 2))
        for i, pred in enumerate(predictions):
            if pred == 0:
                proba[i] = [0.9, 0.1]
            else:
                proba[i] = [0.1, 0.9]
        return proba


# PyTorch CNN模型
class CreditRiskCNN(nn.Module):
    def __init__(self, input_dim):
        super(CreditRiskCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)

        # 计算展平后的维度
        conv_output_size = input_dim - 2 - 2 + 2  # 两次卷积后的长度
        self.fc1 = nn.Linear(32 * conv_output_size, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x


# 1. 读取数据
data_path = "synthetic_credit_risk.csv"
df = pd.read_csv(data_path)
print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df.dtypes)
print(df.describe(include='all'))
print(df.info())
print('education_level: ', df['education_level'].unique())
print('target: ', df['target'].unique())


# 2. 标签分布柱状图
label_counts = df["target"].value_counts().sort_index()

plt.figure(figsize=(5, 4))
label_counts.plot(kind="bar")
plt.xlabel("Label (0 = Non-risk, 1 = Risk)")
plt.ylabel("Count")
plt.title("Target Label Distribution")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "target_label_distribution.png"), dpi=300)
plt.show()


# 3. 从 type=0 中抽取 10%
df_0 = df[df["target"] == 0]
df_1 = df[df["target"] == 1]

df_0_sample = df_0.sample(frac=0.1, random_state=42)
df_sampled = pd.concat([df_0_sample, df_1]).sample(frac=1, random_state=42)

print("采样后标签分布：")
print(df_sampled["target"].value_counts())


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


# 7. XGBoost特征选择
from xgboost import XGBClassifier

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

booster = model.get_booster()
fscore_dict = booster.get_score(importance_type="weight")

importance_df = pd.DataFrame([
    {
        "feature": X.columns[int(k[1:])],
        "fscore": v
    }
    for k, v in fscore_dict.items()
]).sort_values(by="fscore", ascending=False)

plt.figure(figsize=(8, 6))
plt.barh(importance_df["feature"], importance_df["fscore"])
plt.gca().invert_yaxis()
plt.xlabel("F-score (Split Count)")
plt.title("XGBoost Feature Importance (F-score)")
for i, v in enumerate(importance_df["fscore"]):
    plt.text(v, i, str(int(v)), va="center", ha="left")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "xgboost_feature_importance.png"), dpi=300)
plt.show()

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

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 8. sklearn决策树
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


# 9. 自编码决策树
start_time = time.time()
custom_dt_model = CustomDecisionTree(
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2
)
custom_dt_model.fit(X_train, y_train)
custom_dt_time = time.time() - start_time
print(f"自编码决策树训练时间: {custom_dt_time:.2f}秒")


# 9.1 sklearn随机森林
rf_param = {
    "n_estimators": [100, 200],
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

start_time = time.time()
rf_grid.fit(X_train, y_train)
rf_model = rf_grid.best_estimator_
rf_time = time.time() - start_time
print(f"sklearn随机森林训练时间: {rf_time:.2f}秒")
print(f"最佳参数: {rf_grid.best_params_}")


# 10. PyTorch CNN训练

# 检查GPU是否可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 准备数据
X_train_tensor = torch.FloatTensor(X_train).unsqueeze(1)  # (N, 1, features)
X_test_tensor = torch.FloatTensor(X_test).unsqueeze(1)
y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1)
y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1)

# 创建数据集和数据加载器
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 初始化模型
cnn_model = CreditRiskCNN(input_dim=X_train.shape[1]).to(device)

# 计算类别权重处理不平衡
weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
pos_weight = torch.FloatTensor([weights[1] / weights[0]]).to(device)

# 损失函数和优化器
criterion = nn.BCELoss()
optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)

# 训练模型
start_time = time.time()
cnn_model.train()
for epoch in range(40):
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = cnn_model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/40], Loss: {epoch_loss / len(train_loader):.4f}")

cnn_time = time.time() - start_time
print(f"CNN训练时间: {cnn_time:.2f}秒")
cnn_model.eval()


# 11. 模型评估函数
def evaluate_model(model, X, y, is_cnn=False):
    if is_cnn:
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).unsqueeze(1).to(device)
            y_prob = model(X_tensor).cpu().numpy().ravel()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)

    # AUPRC
    precision, recall, _ = precision_recall_curve(y, y_prob)
    auprc = auc(recall, precision)

    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

    # 指标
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


# 12. 模型评估
dt_metrics, dt_prob = evaluate_model(dt_model, X_test, y_test)
custom_dt_metrics, custom_dt_prob = evaluate_model(custom_dt_model, X_test, y_test)
rf_metrics, rf_prob = evaluate_model(rf_model, X_test, y_test)
cnn_metrics, cnn_prob = evaluate_model(cnn_model, X_test, y_test, is_cnn=True)

results = pd.DataFrame.from_dict(
    {
        "Decision Tree (sklearn)": dt_metrics,
        "Decision Tree (Custom)": custom_dt_metrics,
        "Random Forest (sklearn)": rf_metrics,
        "CNN (PyTorch)": cnn_metrics
    },
    orient="index"
)

print(results)
results.to_csv(os.path.join(output_dir, "model_comparison_results.csv"))


# 13. ROC曲线
plt.figure(figsize=(10, 7))
for name, prob in {
    "Decision Tree (sklearn)": dt_prob,
    "Decision Tree (Custom)": custom_dt_prob,
    "Random Forest (sklearn)": rf_prob,
    "CNN (PyTorch)": cnn_prob
}.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, prob):.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curve Comparison - All Models", fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_curve_all_models.png"), dpi=300)
plt.show()

# sklearn vs 自编码 决策树对比
plt.figure(figsize=(10, 7))
for name, prob in {
    "Decision Tree (sklearn)": dt_prob,
    "Decision Tree (Custom)": custom_dt_prob
}.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, prob):.3f})", linewidth=2)

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curve - Decision Tree: sklearn vs Custom", fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_curve_dt_comparison.png"), dpi=300)
plt.show()


# 14. PR曲线
plt.figure(figsize=(10, 7))
for name, prob in {
    "Decision Tree (sklearn)": dt_prob,
    "Decision Tree (Custom)": custom_dt_prob,
    "Random Forest (sklearn)": rf_prob,
    "CNN (PyTorch)": cnn_prob
}.items():
    precision, recall, _ = precision_recall_curve(y_test, prob)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUPRC={pr_auc:.3f})", linewidth=2)

plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Precision-Recall Curve Comparison - All Models", fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pr_curve_all_models.png"), dpi=300)
plt.show()

# sklearn vs 自编码 决策树 PR曲线对比
plt.figure(figsize=(10, 7))
for name, prob in {
    "Decision Tree (sklearn)": dt_prob,
    "Decision Tree (Custom)": custom_dt_prob
}.items():
    precision, recall, _ = precision_recall_curve(y_test, prob)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUPRC={pr_auc:.3f})", linewidth=2)

plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Precision-Recall Curve - Decision Tree: sklearn vs Custom", fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pr_curve_dt_comparison.png"), dpi=300)
plt.show()


# 15. 混淆矩阵对比
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

models_for_cm = [
    ("Decision Tree (sklearn)", dt_prob),
    ("Decision Tree (Custom)", custom_dt_prob),
    ("Random Forest (sklearn)", rf_prob),
    ("CNN (PyTorch)", cnn_prob)
]

for idx, (name, prob) in enumerate(models_for_cm):
    y_pred = (prob > 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    ax = axes[idx // 2, idx % 2]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix - {name}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrices_comparison.png"), dpi=300)
plt.show()


# 16. 性能指标对比柱状图
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
metrics_to_plot = ['Sn', 'Sp', 'F1', 'AUC', 'AUPRC', 'Acc']

for idx, metric in enumerate(metrics_to_plot):
    ax = axes[idx // 3, idx % 3]

    values = results[metric].values
    labels = results.index.tolist()

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    bars = ax.bar(range(len(labels)), values, color=colors[:len(labels)])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "metrics_comparison_bars.png"), dpi=300)
plt.show()


# 17. 训练时间对比
print(f"自编码决策树训练时间: {custom_dt_time:.2f}秒")
print(f"sklearn随机森林训练时间: {rf_time:.2f}秒")
print(f"CNN (PyTorch) 训练时间: {cnn_time:.2f}秒")

# 保存训练时间对比
training_times = pd.DataFrame({
    'Model': ['Decision Tree (Custom)', 'Random Forest (sklearn)', 'CNN (PyTorch)'],
    'Training Time (s)': [custom_dt_time, rf_time, cnn_time]
})
training_times.to_csv(os.path.join(output_dir, "training_times.csv"), index=False)

