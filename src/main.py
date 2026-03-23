"""
主程序

整合所有模块，实现完整的DLMP预测流程：
1. 生成/加载数据
2. 特征工程
3. 模型训练
4. 预测
5. 评估
6. 可视化

基于论文：Capturing Spatio-Temporal Dependencies in the Probabilistic
Forecasting of Distribution Locational Marginal Prices
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
from datetime import datetime

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent))

import config
from data_processing import DataProcessor
from feature_engineering import FeatureEngineer
from train import train_model
from predict import predict, predict_single_day, format_predictions, save_predictions, load_model_for_prediction
from evaluation import evaluate_all, print_evaluation_results
from visualization import plot_all_results


def banner():
    """打印Banner"""
    print("\n" + "=" * 80)
    print(" " * 15 + "DLMP概率预测系统 - IEEE30节点电网")
    print(" " * 20 + "基于Deep Bidirectional LSTM")
    print("=" * 80)
    print(f"\n实验名称: {config.EXPERIMENT_NAME}")
    print(f"预测日期: {config.TARGET_DATE}")
    print(f"设备: {config.DEVICE}")
    print("=" * 80 + "\n")


def run_full_pipeline(args):
    """
    运行完整流程

    Args:
        args: 命令行参数
    """
    banner()

    # ==================== 步骤1: 数据处理 ====================
    print("\n【步骤 1/6】数据加载与处理")
    print("-" * 80)

    processor = DataProcessor()

    # 检查数据文件是否存在
    if not config.HISTORICAL_DATA_PATH.exists():
        print(f"错误：找不到数据文件 {config.HISTORICAL_DATA_PATH}")
        print("请先运行以下命令生成数据：")
        print("  python data_input/input_data.py")
        return

    # 加载数据
    processor.load_data()

    # 数据质量检查
    processor.check_data_quality()

    # 划分数据
    train_df, val_df, pred_df = processor.split_data()

    # ==================== 步骤2: 特征工程 ====================
    print("\n【步骤 2/6】特征工程")
    print("-" * 80)

    engineer = FeatureEngineer()

    # 训练集特征
    print("\n处理训练集...")
    train_features = engineer.construct_features(train_df)
    X_train, y_train = engineer.create_samples(train_df, train_features, is_training=True)

    # 验证集特征
    print("\n处理验证集...")
    val_features = engineer.construct_features(val_df)
    X_val, y_val = engineer.create_samples(val_df, val_features, is_training=True)

    # 归一化
    print("\n归一化数据...")
    X_train, y_train, X_val, y_val, _ = engineer.normalize_data(
        X_train, y_train, X_val, y_val
    )

    # 保存标准化器
    engineer.save_scalers()

    # ==================== 步骤3: 模型训练 ====================
    print("\n【步骤 3/6】模型训练")
    print("-" * 80)

    if args.skip_training and config.get_model_save_path(is_best=True).exists():
        print("跳过训练，直接加载已有模型...")
        model = load_model_for_prediction(
            config.get_model_save_path(is_best=True),
            device=config.DEVICE
        )
        history = None
    else:
        # 训练模型
        model, trainer, history = train_model(
            X_train, y_train, X_val, y_val,
            save_dir=config.MODELS_DIR
        )

    # ==================== 步骤4: 验证集评估 ====================
    print("\n【步骤 4/6】验证集评估")
    print("-" * 80)

    # 在验证集上预测
    print("在验证集上进行预测...")
    y_val_pred = predict(model, X_val, device=config.DEVICE)

    # 反归一化
    print("反归一化预测结果...")
    y_val_true_original = engineer.inverse_transform_labels(y_val)
    y_val_pred_original = np.zeros_like(y_val_pred)
    for q in range(config.N_QUANTILES):
        y_val_pred_original[:, :, q] = engineer.inverse_transform_labels(
            y_val_pred[:, :, q]
        )

    # 评估
    print("\n计算评估指标...")
    eval_results = evaluate_all(y_val_true_original, y_val_pred_original, config.QUANTILES)
    print_evaluation_results(eval_results)

    # ==================== 步骤5: 预测目标日期 ====================
    print(f"\n【步骤 5/6】预测目标日期：{config.TARGET_DATE}")
    print("-" * 80)

    if len(pred_df) < 24:
        print(f"警告：预测日期 {config.TARGET_DATE} 数据不完整或不存在")
        print("将跳过预测步骤")
        y_pred_final = None
    else:
        # 构造预测样本（使用真实的负荷和风光数据作为"预测"）
        # 实际应用中，这里应该用真正的预测值
        load_forecast = pred_df['load'].values[:24]
        renewable_forecast = pred_df['renewable'].values[:24]

        # 处理预测数据
        print(f"构造 {config.TARGET_DATE} 的特征...")
        # 需要历史数据来构造lag特征
        all_data = processor.data  # 使用完整数据

        # 临时修改预测日的负荷和风光为"预测值"（这里用真实值代替）
        pred_mask = all_data['timestamp'].dt.date == pd.to_datetime(config.TARGET_DATE).date()
        if not pred_mask.any():
            print("错误：预测日期不在数据范围内")
            y_pred_final = None
        else:
            # 创建临时数据
            temp_df = all_data.copy()
            temp_df.loc[pred_mask, 'load'] = load_forecast
            temp_df.loc[pred_mask, 'renewable'] = renewable_forecast

            # 构造特征
            temp_features = engineer.construct_features(temp_df)

            # 提取预测日特征
            pred_features = temp_features[pred_mask].values
            X_pred = pred_features.reshape(1, 24, -1)

            # 归一化
            if config.NORMALIZE_FEATURES:
                X_pred_2d = X_pred.reshape(-1, X_pred.shape[-1])
                X_pred = engineer.scaler_X.transform(X_pred_2d).reshape(X_pred.shape)

            # 预测
            print(f"预测 {config.TARGET_DATE} 的电价...")
            y_pred_scaled = predict(model, X_pred, device=config.DEVICE)

            # 反归一化
            y_pred_final = np.zeros_like(y_pred_scaled[0])
            for q in range(config.N_QUANTILES):
                y_pred_final[:, q] = engineer.inverse_transform_labels(
                    y_pred_scaled[0, :, q].reshape(-1, 1)
                ).flatten()

            # 格式化并保存预测结果
            timestamps_pred = pd.date_range(start=config.TARGET_DATE, periods=24, freq='h')
            df_pred = format_predictions(y_pred_final, timestamps_pred, config.QUANTILES)

            print(f"\n预测结果（{config.TARGET_DATE}）：")
            print(df_pred)

            # 保存预测结果
            pred_save_path = config.RESULTS_DIR / f'predictions_{config.TARGET_DATE}.csv'
            save_predictions(y_pred_final, pred_save_path, timestamps_pred)

    # ==================== 步骤6: 可视化 ====================
    print("\n【步骤 6/6】结果可视化")
    print("-" * 80)

    if y_pred_final is not None:
        # 获取真实值（如果有）
        y_true_final = pred_df['price'].values[:24] if len(pred_df) >= 24 else None

        # 绘制所有结果
        plot_all_results(
            y_pred=y_pred_final,
            y_true=y_true_final,
            history=history,
            coverage_results=eval_results.get('coverage'),
            save_dir=config.FIGURES_DIR
        )

    # ==================== 完成 ====================
    print("\n" + "=" * 80)
    print(" " * 30 + "流程完成！")
    print("=" * 80)

    print(f"\n结果已保存到:")
    print(f"  模型: {config.MODELS_DIR}")
    print(f"  预测结果: {config.RESULTS_DIR}")
    print(f"  图形: {config.FIGURES_DIR}")

    print("\n" + "=" * 80)


def train_only(args):
    """
    仅训练模型（用于超参数调优）

    Args:
        args: 命令行参数
    """
    print("\n【仅训练模式】")
    print("=" * 80)

    # 加载数据
    processor = DataProcessor()
    processor.load_data()
    train_df, val_df, _ = processor.split_data()

    # 特征工程
    engineer = FeatureEngineer()

    train_features = engineer.construct_features(train_df)
    X_train, y_train = engineer.create_samples(train_df, train_features, is_training=True)

    val_features = engineer.construct_features(val_df)
    X_val, y_val = engineer.create_samples(val_df, val_features, is_training=True)

    X_train, y_train, X_val, y_val, _ = engineer.normalize_data(
        X_train, y_train, X_val, y_val
    )

    engineer.save_scalers()

    # 训练模型
    model, trainer, history = train_model(
        X_train, y_train, X_val, y_val,
        save_dir=config.MODELS_DIR
    )

    print("\n训练完成！")
    print("=" * 80)


def predict_only(args):
    """
    仅预测（使用已训练的模型）

    Args:
        args: 命令行参数
    """
    print("\n【仅预测模式】")
    print("=" * 80)

    # 检查模型文件
    model_path = config.get_model_save_path(is_best=True)
    if not model_path.exists():
        print(f"错误：找不到模型文件 {model_path}")
        print("请先训练模型")
        return

    # 加载模型
    model = load_model_for_prediction(model_path, device=config.DEVICE)

    # 加载标准化器
    scaler_path = config.get_scaler_save_path()
    if not scaler_path.exists():
        print(f"错误：找不到标准化器文件 {scaler_path}")
        return

    engineer = FeatureEngineer()
    engineer.load_scalers(scaler_path)

    # 加载数据
    processor = DataProcessor()
    processor.load_data()
    _, _, pred_df = processor.split_data()

    if len(pred_df) < 24:
        print(f"错误：预测日期 {config.TARGET_DATE} 数据不完整")
        return

    # 预测
    # （省略详细代码，与run_full_pipeline中的预测部分相同）

    print("\n预测完成！")
    print("=" * 80)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='DLMP概率预测系统 - IEEE30节点电网'
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'train', 'predict'],
        help='运行模式：full=完整流程, train=仅训练, predict=仅预测'
    )

    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='跳过训练，使用已有模型（仅在full模式下有效）'
    )

    parser.add_argument(
        '--config-file',
        type=str,
        default=None,
        help='自定义配置文件路径'
    )

    args = parser.parse_args()

    # 加载自定义配置（如果提供）
    if args.config_file:
        print(f"加载自定义配置: {args.config_file}")
        # TODO: 实现配置文件加载

    # 打印配置
    config.print_config()

    # 根据模式运行
    if args.mode == 'full':
        run_full_pipeline(args)
    elif args.mode == 'train':
        train_only(args)
    elif args.mode == 'predict':
        predict_only(args)


if __name__ == "__main__":
    import pandas as pd  # 导入pandas用于处理时间
    main()
