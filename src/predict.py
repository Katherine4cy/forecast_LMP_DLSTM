"""
预测模块

实现模型预测功能。
"""

import torch
import numpy as np
import pandas as pd

import config


def predict(model, X, device=config.DEVICE, batch_size=None):
    """
    使用模型进行预测

    Args:
        model: 训练好的模型
        X: 输入数据 (n_samples, 24, n_features)
        device: 计算设备
        batch_size: 批大小（None表示一次性预测）

    Returns:
        np.ndarray: 预测结果 (n_samples, 24, n_quantiles)
    """
    model.eval()
    model = model.to(device)

    X_tensor = torch.FloatTensor(X).to(device)

    predictions = []

    with torch.no_grad():
        if batch_size is None:
            # 一次性预测
            y_pred = model(X_tensor)
            predictions = y_pred.cpu().numpy()
        else:
            # 分批预测
            n_samples = len(X_tensor)
            for i in range(0, n_samples, batch_size):
                X_batch = X_tensor[i:i+batch_size]
                y_pred_batch = model(X_batch)
                predictions.append(y_pred_batch.cpu().numpy())

            predictions = np.concatenate(predictions, axis=0)

    return predictions


def predict_single_day(model, X_day, engineer, device=config.DEVICE):
    """
    预测单个日期（如2026-03-18）

    Args:
        model: 训练好的模型
        X_day: 单日输入 (1, 24, n_features)，已归一化
        engineer: 特征工程器（用于反归一化）
        device: 计算设备

    Returns:
        np.ndarray: 预测结果 (24, n_quantiles)，原始尺度
    """
    # 预测（归一化尺度）
    y_pred_scaled = predict(model, X_day, device=device)  # (1, 24, n_quantiles)

    # 反归一化（对每个分位数单独处理）
    y_pred_original = np.zeros_like(y_pred_scaled[0])  # (24, n_quantiles)

    for q in range(config.N_QUANTILES):
        y_pred_q = y_pred_scaled[0, :, q].reshape(-1, 1)  # (24, 1)
        y_pred_original[:, q] = engineer.inverse_transform_labels(y_pred_q).flatten()

    return y_pred_original


def format_predictions(y_pred, timestamps=None, quantiles=config.QUANTILES):
    """
    格式化预测结果为DataFrame

    Args:
        y_pred: 预测结果 (24, n_quantiles)
        timestamps: 时间戳（可选）
        quantiles: 分位数列表

    Returns:
        pd.DataFrame: 格式化的预测结果
    """
    if timestamps is None:
        # 生成默认时间戳（2026-03-18）
        timestamps = pd.date_range(
            start=config.TARGET_DATE,
            periods=24,
            freq='H'
        )

    # 创建列名
    columns = [f'q_{int(q*100):02d}' for q in quantiles]

    # 创建DataFrame
    df = pd.DataFrame(y_pred, columns=columns)
    df.insert(0, 'timestamp', timestamps)
    df.insert(1, 'hour', range(24))

    # 添加常用统计量
    df['median'] = y_pred[:, quantiles.index(0.50)] if 0.50 in quantiles else y_pred[:, len(quantiles)//2]
    df['lower_90'] = y_pred[:, quantiles.index(0.05)] if 0.05 in quantiles else y_pred[:, 0]
    df['upper_90'] = y_pred[:, quantiles.index(0.95)] if 0.95 in quantiles else y_pred[:, -1]
    df['interval_width_90'] = df['upper_90'] - df['lower_90']

    return df


def save_predictions(y_pred, filepath, timestamps=None):
    """
    保存预测结果

    Args:
        y_pred: 预测结果 (24, n_quantiles)
        filepath: 保存路径
        timestamps: 时间戳（可选）
    """
    df = format_predictions(y_pred, timestamps)
    df.to_csv(filepath, index=False)
    print(f"预测结果已保存: {filepath}")


def load_model_for_prediction(model_path, device=config.DEVICE):
    """
    加载训练好的模型用于预测

    Args:
        model_path: 模型路径
        device: 计算设备

    Returns:
        model: 加载的模型
    """
    from model import DBLSTM_Quantile

    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device)

    # 从检查点获取模型配置
    model_config = checkpoint.get('config', {})
    input_size = model_config.get('input_size', config.N_FEATURES)
    hidden_size = model_config.get('hidden_size', config.HIDDEN_SIZE)
    num_layers = model_config.get('num_layers', config.NUM_LAYERS)
    num_quantiles = model_config.get('num_quantiles', config.N_QUANTILES)

    # 创建模型
    model = DBLSTM_Quantile(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_quantiles=num_quantiles,
        dropout=0,  # 预测时不使用dropout
        bidirectional=True
    )

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"模型已加载: {model_path}")
    print(f"  训练epoch: {checkpoint['epoch']}")
    print(f"  最佳验证损失: {checkpoint['best_val_loss']:.6f}")

    return model


def main():
    """测试预测模块"""
    print("=" * 70)
    print(" " * 25 + "预测模块测试")
    print("=" * 70)

    # 创建随机测试数据
    X_test = np.random.randn(5, 24, config.N_FEATURES)

    # 创建模型
    from model import create_model
    model = create_model()

    # 预测
    y_pred = predict(model, X_test)

    print(f"\n输入形状: {X_test.shape}")
    print(f"输出形状: {y_pred.shape}")

    # 格式化预测结果
    df_pred = format_predictions(y_pred[0])

    print("\n预测结果（第一天）：")
    print(df_pred.head(10))

    print("\n" + "=" * 70)
    print("预测模块测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
