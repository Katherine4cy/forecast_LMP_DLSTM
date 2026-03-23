"""
训练模块

实现模型训练、验证、Early Stopping等功能。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
from pathlib import Path

import config
from model import create_model, create_loss_function


class EarlyStopping:
    """Early Stopping工具

    当验证损失连续若干epoch不下降时，提前停止训练。
    """

    def __init__(self, patience=config.PATIENCE, min_delta=config.MIN_DELTA,
                 verbose=True):
        """
        初始化Early Stopping

        Args:
            patience: 容忍的epoch数
            min_delta: 最小改进量
            verbose: 是否打印信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose

        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, val_loss, epoch):
        """
        检查是否需要early stop

        Args:
            val_loss: 当前验证损失
            epoch: 当前epoch

        Returns:
            bool: 是否为最佳模型
        """
        is_best = False

        if self.best_loss is None:
            self.best_loss = val_loss
            is_best = True
            self.best_epoch = epoch
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            is_best = True
            self.best_epoch = epoch
            if self.verbose:
                print(f"  验证损失改进! 新的最佳损失: {val_loss:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"  验证损失未改进 ({self.counter}/{self.patience})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"\nEarly stopping triggered! 最佳epoch: {self.best_epoch}")

        return is_best


class Trainer:
    """训练器

    封装模型训练的完整流程。
    """

    def __init__(self, model, loss_fn, optimizer, device=config.DEVICE):
        """
        初始化训练器

        Args:
            model: 模型
            loss_fn: 损失函数
            optimizer: 优化器
            device: 计算设备
        """
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_model_state = None

    def train_epoch(self, train_loader):
        """
        训练一个epoch

        Args:
            train_loader: 训练数据加载器

        Returns:
            float: 平均训练损失
        """
        self.model.train()
        epoch_loss = 0.0
        n_batches = len(train_loader)

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            # 前向传播
            y_pred = self.model(X_batch)
            loss = self.loss_fn(y_pred, y_batch)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪（防止梯度爆炸）
            if config.GRADIENT_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.GRADIENT_CLIP)

            self.optimizer.step()

            epoch_loss += loss.item()

        return epoch_loss / n_batches

    def validate(self, val_loader):
        """
        验证模型

        Args:
            val_loader: 验证数据加载器

        Returns:
            float: 平均验证损失
        """
        self.model.eval()
        epoch_loss = 0.0
        n_batches = len(val_loader)

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                y_pred = self.model(X_batch)
                loss = self.loss_fn(y_pred, y_batch)

                epoch_loss += loss.item()

        return epoch_loss / n_batches

    def fit(self, train_loader, val_loader, num_epochs=config.NUM_EPOCHS,
            early_stopping=None, save_path=None):
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 最大epoch数
            early_stopping: Early Stopping实例
            save_path: 模型保存路径

        Returns:
            dict: 训练历史
        """
        print("\n" + "=" * 70)
        print(" " * 25 + "开始训练")
        print("=" * 70)

        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)

            # 验证
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)

            # 打印进度
            if epoch % config.LOG_INTERVAL == 0 or epoch == 1:
                elapsed = time.time() - start_time
                print(f"\nEpoch [{epoch}/{num_epochs}] "
                      f"(耗时: {elapsed/60:.1f}min)")
                print(f"  训练损失: {train_loss:.6f}")
                print(f"  验证损失: {val_loss:.6f}")

            # Early Stopping检查
            if early_stopping is not None:
                is_best = early_stopping(val_loss, epoch)

                if is_best:
                    self.best_val_loss = val_loss
                    self.best_model_state = self.model.state_dict().copy()

                    # 保存最佳模型
                    if save_path is not None:
                        self.save_checkpoint(save_path, epoch, is_best=True)

                if early_stopping.early_stop:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break

        # 训练结束
        total_time = time.time() - start_time
        print("\n" + "=" * 70)
        print(f"训练完成! 总耗时: {total_time/60:.1f} 分钟")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")
        print("=" * 70)

        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("已加载最佳模型权重")

        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'total_epochs': epoch
        }

        return history

    def save_checkpoint(self, filepath, epoch, is_best=False):
        """
        保存模型检查点

        Args:
            filepath: 保存路径
            epoch: 当前epoch
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': {
                'input_size': config.N_FEATURES,
                'hidden_size': config.HIDDEN_SIZE,
                'num_layers': config.NUM_LAYERS,
                'num_quantiles': config.N_QUANTILES,
                'quantiles': config.QUANTILES
            }
        }

        torch.save(checkpoint, filepath)

        if is_best:
            print(f"  最佳模型已保存: {filepath}")

    def load_checkpoint(self, filepath):
        """
        加载模型检查点

        Args:
            filepath: 检查点路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"模型已加载: {filepath}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  最佳验证损失: {self.best_val_loss:.6f}")


def prepare_dataloaders(X_train, y_train, X_val, y_val,
                        batch_size=config.BATCH_SIZE, shuffle=True):
    """
    准备数据加载器

    Args:
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征
        y_val: 验证标签
        batch_size: 批大小
        shuffle: 是否打乱

    Returns:
        tuple: (train_loader, val_loader)
    """
    # 转换为Tensor
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)

    # 创建Dataset
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    print(f"\n数据加载器准备完成:")
    print(f"  训练集批次数: {len(train_loader)}")
    print(f"  验证集批次数: {len(val_loader)}")
    print(f"  批大小: {batch_size}")

    return train_loader, val_loader


def train_model(X_train, y_train, X_val, y_val, save_dir=None):
    """
    完整训练流程

    Args:
        X_train: 训练特征
        y_train: 训练标签
        X_val: 验证特征
        y_val: 验证标签
        save_dir: 模型保存目录

    Returns:
        tuple: (model, trainer, history)
    """
    # 设置随机种子
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    # 准备数据加载器
    train_loader, val_loader = prepare_dataloaders(
        X_train, y_train, X_val, y_val,
        batch_size=config.BATCH_SIZE
    )

    # 创建模型
    model = create_model(device=config.DEVICE)

    # 创建损失函数
    loss_fn = create_loss_function('pinball')

    # 创建优化器
    if config.OPTIMIZER.lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    elif config.OPTIMIZER.lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=0.9,
            weight_decay=config.WEIGHT_DECAY
        )
    else:
        raise ValueError(f"未知优化器: {config.OPTIMIZER}")

    print(f"\n优化器: {config.OPTIMIZER}")
    print(f"学习率: {config.LEARNING_RATE}")
    print(f"权重衰减: {config.WEIGHT_DECAY}")

    # 创建训练器
    trainer = Trainer(model, loss_fn, optimizer, device=config.DEVICE)

    # 创建Early Stopping
    early_stopping = EarlyStopping(
        patience=config.PATIENCE,
        min_delta=config.MIN_DELTA,
        verbose=True
    ) if config.EARLY_STOPPING else None

    # 准备保存路径
    if save_dir is None:
        save_dir = config.MODELS_DIR

    save_path = Path(save_dir) / f'{config.EXPERIMENT_NAME}_best.pth'

    # 开始训练
    history = trainer.fit(
        train_loader,
        val_loader,
        num_epochs=config.NUM_EPOCHS,
        early_stopping=early_stopping,
        save_path=save_path
    )

    return model, trainer, history


def main():
    """测试训练模块"""
    print("=" * 70)
    print(" " * 25 + "训练模块测试")
    print("=" * 70)

    from data_processing import DataProcessor
    from feature_engineering import FeatureEngineer

    # 加载数据
    processor = DataProcessor()
    processor.load_data()
    train_df, val_df, _ = processor.split_data()

    # 特征工程
    engineer = FeatureEngineer()

    # 训练集
    train_features = engineer.construct_features(train_df)
    X_train, y_train = engineer.create_samples(train_df, train_features, is_training=True)

    # 验证集
    val_features = engineer.construct_features(val_df)
    X_val, y_val = engineer.create_samples(val_df, val_features, is_training=True)

    # 归一化
    X_train, y_train, X_val, y_val, _ = engineer.normalize_data(
        X_train, y_train, X_val, y_val
    )

    # 保存标准化器
    engineer.save_scalers()

    # 训练模型
    model, trainer, history = train_model(X_train, y_train, X_val, y_val)

    print("\n训练历史:")
    print(f"  训练epochs: {history['total_epochs']}")
    print(f"  最佳验证损失: {history['best_val_loss']:.6f}")

    print("\n" + "=" * 70)
    print("训练模块测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
