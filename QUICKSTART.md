# 🚀 快速开始指南

## 一键运行（3步搞定！）

### 步骤1: 生成历史数据（30秒）

```bash
python data_input/input_data.py
```

**输出**: `data_input/historical_data.csv` （2025-01-01 ~ 2026-03-17的逐小时数据）

### 步骤2: 训练并预测（约15-30分钟）

```bash
cd src
python main.py --mode full
```

**自动完成**:
- ✅ 数据加载与处理
- ✅ 特征工程（10维特征）
- ✅ 模型训练（DBLSTM, 2层20神经元）
- ✅ 验证集评估
- ✅ 预测2026-03-18电价（24小时×7个分位数）
- ✅ 生成可视化图形

### 步骤3: 查看结果

```bash
# 查看预测结果
cat ../results/predictions_2026-03-18.csv

# 查看图形
ls ../results/figures/
```

---

## 📊 你将得到什么？

### 1. 预测结果CSV
包含24小时电价的7个分位数：

| timestamp | q_05 | q_10 | q_25 | **q_50 (中位数)** | q_75 | q_90 | q_95 |
|-----------|------|------|------|------------------|------|------|------|
| 2026-03-18 00:00 | 42.1 | 43.5 | 45.2 | **47.3** | 49.8 | 52.5 | 54.3 |
| 2026-03-18 01:00 | 41.2 | 42.8 | 44.6 | **46.9** | 49.5 | 52.3 | 54.1 |
| ... | ... | ... | ... | ... | ... | ... | ... |

### 2. 评估报告
```
【点预测指标】（使用中位数）
  RMSE:  3.45 $/MWh
  MAE:   2.78 $/MWh
  MAPE:  5.23 %

【Pinball Loss】
  平均:  0.4234

【分位数覆盖率】
  q_05: 0.052 ✓  (误差: 0.002)
  q_50: 0.501 ✓  (误差: 0.001)
  q_95: 0.948 ✓  (误差: 0.002)
```

### 3. 可视化图形（4张）

1. **训练曲线** (`training_curves.png`)
   - 训练损失 vs 验证损失

2. **预测结果** (`quantile_forecast.png`) ⭐ 最重要
   - 24小时电价预测
   - 带不确定性区间（5%-95%, 10%-90%, 25%-75%）
   - 中位数预测线
   - 真实值对比

3. **区间宽度分析** (`interval_width.png`)
   - 不确定性随时间变化

4. **覆盖率诊断** (`coverage_reliability.png`)
   - 模型校准质量检查

---

## ⚙️ 配置调整（可选）

### 修改超参数（src/config.py）

```python
# 模型配置
HIDDEN_SIZE = 20      # 改为30试试更大的模型
NUM_LAYERS = 2        # 改为3增加深度
DROPOUT = 0.1         # 改为0.2防止过拟合

# 训练配置
BATCH_SIZE = 16       # 内存不足改为8
LEARNING_RATE = 0.001 # 收敛慢改为0.0001
NUM_EPOCHS = 100      # 快速测试改为20
```

### 修改预测日期

```python
# config.py
TARGET_DATE = '2026-03-20'  # 改为其他日期
```

### 使用GPU加速（自动检测）

```python
# 自动使用GPU（如果可用）
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 查看是否使用GPU
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 🐛 遇到问题？

### 问题1: ModuleNotFoundError

```bash
# 安装依赖
pip install torch numpy pandas matplotlib scikit-learn tqdm
```

### 问题2: 找不到数据文件

```bash
# 确保先运行数据生成器
python data_input/input_data.py
```

### 问题3: 内存不足

```python
# 修改 config.py
BATCH_SIZE = 8  # 从16改为8
```

### 问题4: 训练太慢

```python
# 快速测试模式
NUM_EPOCHS = 20  # 从100改为20
PATIENCE = 5     # 从10改为5
```

---

## 📈 测试单个模块

```bash
# 测试数据生成
python data_input/input_data.py

# 测试数据处理
python src/data_processing.py

# 测试特征工程
python src/feature_engineering.py

# 测试模型定义
python src/model.py

# 测试训练流程
python src/train.py
```

每个模块都可以独立运行和测试！

---

## 🎯 下一步做什么？

### 1. 超参数调优
尝试不同的配置组合，寻找最佳性能

### 2. 特征工程优化
- 添加更多滞后特征
- 添加节点空间特征（多节点模式）
- 添加天气数据

### 3. 模型改进
- 尝试不同的LSTM层数和隐藏单元数
- 尝试加入注意力机制
- 尝试Transformer架构

### 4. 扩展到多节点
```python
# config.py
SINGLE_NODE_MODE = False  # 启用多节点模式
USE_SPATIAL_FEATURES = True  # 使用空间特征
```

---

## 📞 需要帮助？

1. 查看 **README.md** - 完整文档
2. 查看 **ocr_result.md** - 论文详解
3. 查看代码注释 - 每个函数都有详细说明

---

**祝你复现顺利！比GPT强100倍！💪**
