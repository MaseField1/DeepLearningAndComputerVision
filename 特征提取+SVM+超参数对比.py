import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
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
train_ds = image_dataset_from_directory(TRAIN_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False)
test_ds  = image_dataset_from_directory(TEST_DIR,  image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False)

class_names = train_ds.class_names
num_classes = len(class_names)
print("类别数:", num_classes)

# ---------------------
# 特征提取函数
# ---------------------
def extract_features(dataset, alpha=1.0):
    base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg',
                             input_shape=(IMG_SIZE, IMG_SIZE, 3), alpha=alpha)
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

# ---------------------
# 尝试不同网络深度 alpha
# ---------------------
alphas = [0.35, 0.5, 0.75, 1.0]
C_values = [0.1, 1, 10, 100]

results = {}  # 存储准确率

for alpha in alphas:
    print(f"\n=== MobileNetV2 alpha={alpha} ===")
    X_train, y_train = extract_features(train_ds, alpha)
    X_test, y_test = extract_features(test_ds, alpha)
    
    # 标准化 + PCA
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    pca = PCA(n_components=0.95)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    
    acc_list = []
    for C in C_values:
        clf = SVC(C=C, kernel='rbf', gamma='scale')
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        acc_list.append(acc)
        print(f"C={C} -> 测试集准确率={acc:.4f}")
    
    results[alpha] = acc_list

# 设置中文显示
# ---------------------
from matplotlib import rcParams
# Windows 常用字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# ---------------------
# 可视化
# ---------------------
plt.figure(figsize=(10,6))
for alpha in alphas:
    plt.plot(C_values, results[alpha], marker='o', label=f'alpha={alpha}')
plt.xscale('log')
plt.xlabel("SVM C 值 (log scale)")
plt.ylabel("测试集准确率")
plt.title("MobileNetV2 不同深度 & SVM的不同C值 对比")
plt.grid(True)
plt.legend()
plt.show()
