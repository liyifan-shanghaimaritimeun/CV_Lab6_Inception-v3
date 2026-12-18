# 实验六 Inception-v3 迁移学习

## 一、实验目的

1. 掌握使用 torchvision 加载官方预训练模型及权重的方法。
2. 理解迁移学习的原理：保留在大规模数据集上学到的卷积特征，只替换最后的分类层适配新任务。
3. 掌握 Fashion-MNIST 数据集的预处理方法，包括尺寸放大、通道扩展与归一化。
4. 学会用 `torchsummary` 分析网络结构，用损失与准确率曲线评估训练过程。

## 二、实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.12（Anaconda） |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| 其他依赖 | numpy、matplotlib、torchsummary |
| 运行设备 | CPU（本机无可用 CUDA 设备） |

依赖安装：

```bash
pip install torch torchvision torchsummary matplotlib numpy
```

## 三、实验内容与原理

### 3.1 数据预处理

Inception-v3 的标准输入是 224/299 级别的三通道彩色图像，而 Fashion-MNIST 是 28×28 单通道灰度图，因此需要做三步变换：

1. `transforms.Resize(299)`：把 28×28 放大到 299×299，保证与网络输入尺寸一致。
2. `transforms.Grayscale(num_output_channels=3)`：把单通道复制成三通道，模拟 RGB 输入。
3. `transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])`：按 ImageNet 的均值方差归一化。预训练权重是在该分布上训练的，缺少这一步会显著拉低初始准确率。

数据集只取 1/100 的样本（600 张训练、100 张测试），用固定随机种子 42 抽样，保证结果可复现。

### 3.2 模型构建

```python
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT, transform_input=False)
model.aux_logits = False
model.fc = nn.Linear(model.fc.in_features, 10)
```

- `weights=DEFAULT`：加载 ImageNet 预训练权重，包含 Inception 模块、1×1 卷积降维等结构。
- `transform_input=False`：该参数默认为 True 时，模型内部会再做一次 ImageNet 归一化且假定输入在 [0,1]，与外部 `Normalize` 叠加会造成重复归一化，因此显式关闭。
- `aux_logits`：带预训练权重时 torchvision 内部强制设为 True，直接传参会抛 `ValueError`，只能构造后改属性；关闭后训练和推理的 forward 都只返回张量。
- 替换 `fc`：原分类层输出 1000 类，改为 10 类以适配 Fashion-MNIST。

### 3.3 训练与评估

优化器用 Adam，学习率 1e-4（微调预训练权重需要较小的学习率），损失函数为交叉熵，训练 10 个 epoch。

每个 epoch 结束后在测试集上计算平均损失与准确率：

- 平均损失 = 各 batch 损失之和 / batch 个数
- 准确率 = 正确分类样本数 / 测试集样本数

## 四、运行方法

```bash
cd CV_Lab6_Inception-v3
python src/inception.py
```

或直接打开 Notebook 逐格运行：

```bash
jupyter notebook inception_lab6.ipynb
```

首次运行会自动下载 Fashion-MNIST 数据集到 `data/` 目录。CPU 环境下 10 个 epoch 耗时较长，属于正常现象。

## 五、实验结果

在 CPU 环境下训练 10 个 epoch，实测结果如下：

| Epoch | 测试损失 | 测试准确率 |
|---|---|---|
| 1 | 1.0483 | 69.00% |
| 2 | 0.6570 | 76.00% |
| 3 | 0.5586 | 81.00% |
| 4 | 0.4255 | 82.00% |
| 5 | 0.6758 | 78.00% |
| 6 | 0.6530 | 79.00% |
| 7 | 0.7741 | 77.00% |
| 8 | 0.5933 | 78.00% |
| 9 | 0.6192 | 78.00% |
| 10 | 0.5023 | 84.00% |

最终测试准确率 84.00%，损失 0.5023。前 4 个 epoch 准确率从 69.00% 快速升到 82.00%，之后在 77%～84% 之间波动。曲线见 `images/04_curve.png`。

准确率波动的原因是训练集只有 600 张样本，每个 epoch 只有 38 次参数更新，模型尚未充分收敛；同时测试集仅 100 张，单个样本的误判就会带来 1 个百分点的变化。

Jupyter 中的实际运行截图见 `images/` 目录：

| 截图 | 内容 |
|---|---|
| `01_env.png` | 运行设备与 PyTorch 版本 |
| `02_summary.png` | Inception-v3 网络结构（torchsummary 输出） |
| `03_train_log.png` | 训练过程 epoch 日志 |
| `04_curve.png` | 损失与准确率曲线 |

结果分析见同目录下的实验报告文档。

## 六、目录结构

```
CV_Lab6_Inception-v3/
├── README.md
├── inception_lab6.ipynb           # 已执行、含输出的 Notebook
├── src/
│   └── inception.py               # 脚本版本，逻辑与 Notebook 一致
├── images/                        # 运行截图与结果图
└── 计算机视觉_实验六_Inception-v3_李铱璠_202410315057.docx
```

## 七、遇到的问题与修正

1. **`aux_logits` 无法传参关闭**：`models.inception_v3(weights=..., aux_logits=False)` 直接抛
   `ValueError: The parameter 'aux_logits' expected value True but got False`。原因是 torchvision 在带权重时用
   `_ovewrite_named_param` 强制覆盖该参数。改为构造后赋值 `model.aux_logits = False`。
2. **`.logits` 在测试阶段报错**：原代码 `out = model(x).logits` 只在训练模式下成立，`eval()` 时返回的是普通张量，
   取 `.logits` 会 `AttributeError`。关闭 `aux_logits` 后统一按张量处理。
3. **`avg_loss` 未定义**：原代码打印时使用了 `avg_loss` 但没有计算，补上
   `avg_loss = total_loss / len(test_loader)`。
4. **Jupyter 内核缺少依赖**：默认 `python3` 内核指向另一个 Python 环境，没有 torchsummary，
   改为使用装有完整依赖的 `torch310` 内核。
