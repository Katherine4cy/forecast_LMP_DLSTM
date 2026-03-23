"""
模型定义模块

实现DBLSTM（Deep Bidirectional LSTM）模型和Pinball Loss（分位数损失）。
基于论文IV. CASE STUDY的最优配置。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import config


class DBLSTM_Quantile(nn.Module):
    """
    Deep Bidirectional LSTM for Quantile Regression

    论文方法：Deep bidirectional LSTM (DBLSTM) with quantile regression
    基于论文Table I的最优配置：20 neurons, 2 layers
    """

    def __init__(self,
                 input_size=config.N_FEATURES,
                 hidden_size=config.HIDDEN_SIZE,
                 num_layers=config.NUM_LAYERS,
                 num_quantiles=config.N_QUANTILES,
                 dropout=config.DROPOUT,
                 bidirectional=config.BIDIRECTIONAL):
        """
        初始化DBLSTM模型

        Args:
            input_size: 输入特征维度
            hidden_size: 每个方向的隐藏单元数
            num_layers: LSTM层数
            num_quantiles: 分位数个数
            dropout: Dropout率
            bidirectional: 是否双向
        """
        super(DBLSTM_Quantile, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_quantiles = num_quantiles
        self.bidirectional = bidirectional

        # 双向LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # 输入格式: (batch, seq, feature)
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )

        # 输出层：映射到分位数
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc_out = nn.Linear(lstm_output_size, num_quantiles)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (batch_size, seq_len=24, input_size)

        Returns:
            out: (batch_size, seq_len=24, num_quantiles)
        """
        # LSTM层
        lstm_out, _ = self.lstm(x)
        # lstm_out shape: (batch, 24, hidden_size*2) if bidirectional

        # 对每个时间步应用全连接层
        out = self.fc_out(lstm_out)
        # out shape: (batch, 24, num_quantiles)

        return out

    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        info = {
            'model_name': 'DBLSTM_Quantile',
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'num_quantiles': self.num_quantiles,
            'bidirectional': self.bidirectional,
            'total_params': total_params,
            'trainable_params': trainable_params
        }

        return info


class PinballLoss(nn.Module):
    """
    Pinball Loss for Quantile Regression

    论文核心损失函数：ρ_q(e) = max(q·e, (q-1)·e)
    其中 e = y_true - y_pred

    参考论文公式(11)-(13)
    """

    def __init__(self, quantiles=config.QUANTILES):
        """
        初始化Pinball Loss

        Args:
            quantiles: 分位数列表，如[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        """
        super(PinballLoss, self).__init__()
        self.quantiles = torch.FloatTensor(quantiles)

    def forward(self, y_pred, y_true):
        """
        计算Pinball Loss

        Args:
            y_pred: (batch, 24, n_quantiles) - 预测的分位数
            y_true: (batch, 24) - 真实值

        Returns:
            loss: scalar
        """
        # 移动quantiles到正确的设备
        if self.quantiles.device != y_pred.device:
            self.quantiles = self.quantiles.to(y_pred.device)

        # 扩展y_true到分位数维度
        y_true_expanded = y_true.unsqueeze(-1).expand_as(y_pred)  # (batch, 24, n_quantiles)

        # 计算误差
        errors = y_true_expanded - y_pred  # (batch, 24, n_quantiles)

        # 分位数权重
        q = self.quantiles.view(1, 1, -1)  # (1, 1, n_quantiles)

        # Pinball loss计算
        # ρ_q(e) = max(q*e, (q-1)*e)
        loss = torch.max(q * errors, (q - 1) * errors)

        # 返回平均损失
        return loss.mean()


class HuberPinballLoss(nn.Module):
    """
    平滑版Pinball Loss（使用Huber平滑）

    论文Section III-B提到对Pinball Loss进行平滑处理，
    便于梯度优化。这里实现Huber平滑版本。
    """

    def __init__(self, quantiles=config.QUANTILES, delta=1.0):
        """
        初始化Huber Pinball Loss

        Args:
            quantiles: 分位数列表
            delta: Huber平滑参数
        """
        super(HuberPinballLoss, self).__init__()
        self.quantiles = torch.FloatTensor(quantiles)
        self.delta = delta

    def forward(self, y_pred, y_true):
        """
        计算平滑Pinball Loss

        Args:
            y_pred: (batch, 24, n_quantiles)
            y_true: (batch, 24)

        Returns:
            loss: scalar
        """
        if self.quantiles.device != y_pred.device:
            self.quantiles = self.quantiles.to(y_pred.device)

        y_true_expanded = y_true.unsqueeze(-1).expand_as(y_pred)
        errors = y_true_expanded - y_pred

        q = self.quantiles.view(1, 1, -1)

        # Huber平滑的Pinball Loss
        abs_errors = torch.abs(errors)

        # 当误差小于delta时，使用二次项；否则使用线性项
        quadratic = torch.where(
            abs_errors <= self.delta,
            0.5 * errors ** 2,
            self.delta * (abs_errors - 0.5 * self.delta)
        )

        # 应用分位数权重
        loss = torch.where(
            errors >= 0,
            q * quadratic,
            (1 - q) * quadratic
        )

        return loss.mean()


def create_model(device=config.DEVICE):
    """
    创建模型实例

    Args:
        device: 计算设备

    Returns:
        model: DBLSTM模型
    """
    model = DBLSTM_Quantile(
        input_size=config.N_FEATURES,
        hidden_size=config.HIDDEN_SIZE,
        num_layers=config.NUM_LAYERS,
        num_quantiles=config.N_QUANTILES,
        dropout=config.DROPOUT,
        bidirectional=config.BIDIRECTIONAL
    )

    model = model.to(device)

    # 打印模型信息
    info = model.get_model_info()
    print("\n" + "=" * 70)
    print(" " * 25 + "模型信息")
    print("=" * 70)
    for key, value in info.items():
        print(f"  {key}: {value}")
    print("=" * 70)

    return model


def create_loss_function(loss_type='pinball'):
    """
    创建损失函数

    Args:
        loss_type: 损失类型，'pinball' 或 'huber_pinball'

    Returns:
        loss_fn: 损失函数
    """
    if loss_type == 'pinball':
        return PinballLoss(quantiles=config.QUANTILES)
    elif loss_type == 'huber_pinball':
        return HuberPinballLoss(quantiles=config.QUANTILES, delta=1.0)
    else:
        raise ValueError(f"未知的损失类型: {loss_type}")


def test_model():
    """测试模型前向传播"""
    print("=" * 70)
    print(" " * 25 + "模型测试")
    print("=" * 70)

    # 创建模型
    model = create_model()

    # 创建随机输入
    batch_size = 4
    seq_len = 24
    input_size = config.N_FEATURES

    x = torch.randn(batch_size, seq_len, input_size).to(config.DEVICE)
    y = torch.randn(batch_size, seq_len).to(config.DEVICE)

    print(f"\n输入形状: {x.shape}")
    print(f"标签形状: {y.shape}")

    # 前向传播
    with torch.no_grad():
        output = model(x)

    print(f"输出形状: {output.shape}")
    print(f"预期输出形状: (batch={batch_size}, seq={seq_len}, quantiles={config.N_QUANTILES})")

    # 测试损失函数
    loss_fn = create_loss_function('pinball')
    loss = loss_fn(output, y)

    print(f"\nPinball Loss: {loss.item():.4f}")

    # 测试Huber平滑版本
    huber_loss_fn = create_loss_function('huber_pinball')
    huber_loss = huber_loss_fn(output, y)

    print(f"Huber Pinball Loss: {huber_loss.item():.4f}")

    # 检查分位数单调性（理想情况下应该单调递增）
    print("\n分位数单调性检查（第一个样本，第一个时刻）：")
    first_pred = output[0, 0, :].detach().cpu().numpy()
    print(f"预测分位数: {first_pred}")
    is_monotonic = np.all(first_pred[:-1] <= first_pred[1:])
    print(f"是否单调递增: {is_monotonic}")
    if not is_monotonic:
        print("注意：未训练的模型输出可能不满足单调性，这是正常的")

    print("\n" + "=" * 70)
    print("模型测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    test_model()
