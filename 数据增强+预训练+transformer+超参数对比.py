# ==================== 导入所有依赖 ====================
import os
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms, datasets
from torchvision.models import vit_b_16  # 预训练 ViT-B/16
# =====================================================
# ------------------------------
# 设置（根据需要修改）
# ------------------------------
data_dir = "PlantDoc"     # 包含 TRAIN/TEST
img_size = 224
batch_size = 32
num_epochs = 10
base_lr = 3e-4
weight_decay = 1e-5
warmup_epochs = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_workers = 4 if os.name != 'nt' else 0  # Windows 下避免子进程问题
mixup_alpha = 0.4
use_mixup = True
freeze_backbone = True   # 先冻结 backbone，只训练 head
save_path = "best_vit_plantdoc.pth"
log_dir = "runs/vit_plantdoc"

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
# 1. 定义数据集路径和变换 (与之前相同)
data_dir = "PlantDoc" # 确保这个路径下有 'train' 和 'test' 两个文件夹

# ------------------------------
# 数据增强与 transform
# ------------------------------
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    transforms.RandAugment(),               # torchvision >= 0.11
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(img_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# 使用两个 ImageFolder（分别带 train/val transform），再用 Subset 固定索引
train_folder = datasets.ImageFolder(f"{data_dir}/TRAIN", transform=train_transform)
test_folder  = datasets.ImageFolder(f"{data_dir}/TEST",  transform=val_transform)

train_dataset = train_folder
test_dataset  = test_folder

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

# 类别信息
num_classes = len(train_folder.classes)
class_names = train_folder.classes
print(f"类别数量: {num_classes}")
print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")

# 假设 train_loader, test_loader, num_classes, device 已定义
# -------------------------------
# 超参数列表
# -------------------------------
learning_rates = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
num_epochs = 10

# 记录结果
results = []

criterion = nn.CrossEntropyLoss()

best_overall_acc = 0.0
best_model_state = None
best_lr = None

for lr in learning_rates:
    print(f"\n=== Training with lr = {lr} ===")
    
    # 初始化模型
    model = vit_b_16(pretrained=True)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    
    best_val_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        # 训练
        model.train()
        total_correct = 0
        total_samples = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == labels.data)
            total_samples += images.size(0)
        train_acc = total_correct.double() / total_samples

        # 验证
        model.eval()
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                total_correct += torch.sum(preds == labels.data)
                total_samples += images.size(0)
        val_acc = total_correct.double() / total_samples

        # 保存该 lr 下的最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    print(f"LR={lr}, Best Val Acc={best_val_acc:.4f}")
    results.append((lr, best_val_acc.item()))

    # 如果比全局最佳还高，更新全局最佳
    if best_val_acc > best_overall_acc:
        best_overall_acc = best_val_acc
        best_model_state = best_state
        best_lr = lr

# 保存全局最佳模型
torch.save(best_model_state, f"best_vit_lr_{best_lr}.pth")
print(f"\nBest overall model saved! LR={best_lr}, Val Acc={best_overall_acc:.4f}")

# 可视化学习率 vs 最佳验证准确率
lrs, val_accs = zip(*results)
plt.figure(figsize=(8,5))
plt.plot(lrs, val_accs, marker='o')
plt.xscale('log')
plt.xlabel("Learning Rate (log scale)")
plt.ylabel("Best Validation Accuracy")
plt.title("Learning Rate vs Model Performance")
plt.grid(True)
plt.savefig("loss & lr & ACC")
plt.show()

# 加载最佳模型,具体名称以上面代码跑出来的文件名字为准
model.load_state_dict(torch.load("best_vit_plantdoc_enhanced.pth"))

# 定义验证函数
def validate(model, loader, criterion, device):
    """验证模型性能"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == labels.data)
            total_samples += images.size(0)
    
    avg_loss = total_loss / len(loader)
    accuracy = total_correct.double() / total_samples
    return avg_loss, accuracy

# 在测试集上评估
test_loss, test_acc = validate(model, test_loader, criterion, device)
print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

# 计算每个类别的准确率
def evaluate_per_class(model, loader, class_names, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating per class"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 打印分类报告
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

# 评估每个类别的性能
evaluate_per_class(model, test_loader, class_names, device)