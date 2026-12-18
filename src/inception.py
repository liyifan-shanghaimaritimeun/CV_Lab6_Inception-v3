# -*- coding: utf-8 -*-
"""实验六 Inception-v3 迁移学习

Fashion-MNIST 放大为 3×299×299，加载 torchvision 官方 Inception-v3 预训练权重，
仅替换最后的全连接层为 10 类输出，训练 10 个 epoch 并统计测试集损失与准确率。

运行方式：
    python inception.py
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Subset
from torchsummary import summary
from torchvision import datasets, models, transforms

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

batch_size = 16
epochs = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_loaders(n=100):
    """构造训练/测试集，n 表示只取 1/n 的样本"""
    transform = transforms.Compose([
        transforms.Resize(299),                          # Inception-v3 输入固定 299×299
        transforms.Grayscale(num_output_channels=3),     # 单通道复制成三通道
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet 统计量
                             std=[0.229, 0.224, 0.225]),
    ])
    train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

    rng = np.random.default_rng(42)                      # 固定种子，抽样可复现
    train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
    test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

    train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                              batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                             batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def build_model():
    """加载官方 Inception-v3，替换分类层"""
    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT,
                                transform_input=False)
    # 带预训练权重时 torchvision 强制 aux_logits=True，只能在构造后关闭，
    # 关闭后训练与测试的 forward 都只返回 Tensor
    model.aux_logits = False
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)


def evaluate(model, loader):
    """返回 (平均损失, 准确率)"""
    model.eval()
    correct, total_loss = 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def main():
    print('device:', device, '| torch:', torch.__version__)
    train_loader, test_loader = build_loaders()
    print('train:', len(train_loader.dataset), 'test:', len(test_loader.dataset))

    model = build_model()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    summary(model, input_size=(3, 299, 299))

    accs, losses = [], []
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()

        avg_loss, acc = evaluate(model, test_loader)
        accs.append(acc)
        losses.append(avg_loss)
        print('epoch %d: loss=%.4f, acc=%.4f' % (epoch, avg_loss, acc))

    os.makedirs('images', exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses, marker='o')
    plt.title('Test Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.subplot(1, 2, 2)
    plt.plot(accs, marker='o')
    plt.title('Test Accuracy Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join('images', 'loss_acc.png'), dpi=150)
    print('curve saved to images/loss_acc.png')


if __name__ == '__main__':
    main()
