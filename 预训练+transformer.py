import torch
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
import numpy as np

# 1. 定义数据集路径
data_dir = "PlantDoc" # 确保这个路径下有 'train' 和 'test' 两个文件夹

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. 加载完整的训练集
full_train_dataset = datasets.ImageFolder(f"{data_dir}/TRAIN", transform=train_transform)
test_dataset = datasets.ImageFolder(f"{data_dir}/TEST", transform=val_transform)
batch_size = 32
train_loader = DataLoader(full_train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
num_classes = len(full_train_dataset.classes)
class_names = full_train_dataset.classes
print(f"类别数量: {num_classes}")
print(f"训练集大小: {len(full_train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")

import torch
import torch.nn as nn
from torchvision.models import vit_b_16  # 导入预训练的 ViT-B/16 模型

# 加载预训练的 ViT-B/16 模型，并修改最后一层以适应 PlantDoc 的类别数
model = vit_b_16(pretrained=True)  # pretrained=True 表示加载 ImageNet 预训练权重

model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"模型加载到 {device}")
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)

from tqdm import tqdm
import numpy as np

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计损失和准确率
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        total_correct += torch.sum(preds == labels.data)
        total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct.double() / total_samples
    return avg_loss, avg_acc

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 统计损失和准确率
            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == labels.data)
            total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct.double() / total_samples
    return avg_loss, avg_acc

# 训练主循环
num_epochs = 8
best_val_acc = 0.0

for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    
    # 训练
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    
    # 验证
    val_loss, val_acc = validate(model, test_loader, criterion, device)
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # 学习率调度
    scheduler.step()
    
    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_vit_plantdoc.pth")
        print(f"Best model saved with val acc: {best_val_acc:.4f}")

print(f"\nTraining finished! Best val acc: {best_val_acc:.4f}")

# 加载最佳模型
model.load_state_dict(torch.load("best_vit_plantdoc.pth"))

# 在测试集上评估
test_loss, test_acc = validate(model, test_loader, criterion, device)
print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

# 计算每个类别的准确率
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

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
    plt.savefig("transform-Confusion-Matrix.jpg")
    plt.show()

# 评估每个类别的性能
evaluate_per_class(model, test_loader, class_names, device)