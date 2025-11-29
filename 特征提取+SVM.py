import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------------
# 参数
# ---------------------
IMG_SIZE = 224
BATCH_SIZE = 16
TRAIN_DIR = "PlantDoc/TRAIN"
TEST_DIR  = "PlantDoc/TEST"

# ---------------------
# 加载数据集
# ---------------------
print("Loading datasets...")
train_ds = image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("类别数:", num_classes)

# ---------------------
# 提取特征
# ---------------------
print("Loading MobileNetV2 base model...")
base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(IMG_SIZE, IMG_SIZE, 3))

def extract_features(dataset):
    features = []
    labels = []
    for batch_imgs, batch_labels in dataset:
        batch_imgs = preprocess_input(batch_imgs.numpy())
        batch_feats = base_model(batch_imgs, training=False).numpy()
        features.append(batch_feats)
        labels.append(batch_labels.numpy())
    features = np.vstack(features)
    labels = np.hstack(labels)
    return features, labels

print("Extracting features for training set...")
X_train, y_train = extract_features(train_ds)
print("Extracting features for test set...")
X_test, y_test = extract_features(test_ds)

print("训练集特征维度:", X_train.shape)
print("测试集特征维度:", X_test.shape)

# ---------------------
# 标准化
# ---------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------
# PCA降维（可选）
# ---------------------
pca = PCA(n_components=0.95)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
print("PCA后训练集维度:", X_train.shape)
print("PCA后测试集维度:", X_test.shape)

# ---------------------
# SVM分类器
# ---------------------
clf = SVC(C=10, kernel='rbf', gamma='scale', probability=True)
print("Training SVM...")
clf.fit(X_train, y_train)

# ---------------------
# 测试集预测
# ---------------------
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("\n最终测试集准确率：", acc)

# ---------------------
# 混淆矩阵可视化
# ---------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# ---------------------
# 分类报告
# ---------------------
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))
