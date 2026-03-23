"""
输入数据可视化模块

读取生成的输入数据并创建时序图，保存到pic_input_data文件夹
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 设置中文字体和负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置图像风格
plt.style.use('seaborn-v0_8-darkgrid')


def load_data(filepath='rslt_v1_input_data.csv'):
    """加载输入数据"""
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def create_time_series_plot(df, column, ylabel, title, filename, color='blue'):
    """
    创建单个时序图

    Args:
        df: 数据DataFrame
        column: 要绘制的列名
        ylabel: Y轴标签
        title: 图表标题
        filename: 保存的文件名
        color: 线条颜色
    """
    fig, ax = plt.subplots(figsize=(16, 6))

    # 绘制全时间序列
    ax.plot(df['timestamp'], df[column], linewidth=0.8, color=color, alpha=0.7)

    # 设置标签和标题
    ax.set_xlabel('Time', fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    # 设置网格
    ax.grid(True, alpha=0.3, linestyle='--')

    # 设置坐标轴
    ax.tick_params(axis='both', labelsize=11)

    # 优化布局
    plt.tight_layout()

    # 保存图像
    save_path = os.path.join('pic_input_data', filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"已保存: {save_path}")
    plt.close()


def create_all_visualizations(df):
    """创建所有输入数据的可视化图像"""

    print("\n" + "="*70)
    print(" "*20 + "输入数据可视化")
    print("="*70)

    # 确保输出目录存在
    os.makedirs('pic_input_data', exist_ok=True)

    # 定义要可视化的变量
    visualizations = [
        {
            'column': 'price',
            'ylabel': 'Price ($/MWh)',
            'title': 'Electricity Price (LMP) Over Time',
            'filename': '01_price.png',
            'color': '#E74C3C'
        },
        {
            'column': 'load',
            'ylabel': 'Load (MW)',
            'title': 'System Load Over Time',
            'filename': '02_load.png',
            'color': '#3498DB'
        },
        {
            'column': 'wind',
            'ylabel': 'Wind Power (MW)',
            'title': 'Wind Power Generation Over Time',
            'filename': '03_wind.png',
            'color': '#16A085'
        },
        {
            'column': 'solar',
            'ylabel': 'Solar Power (MW)',
            'title': 'Solar Power Generation Over Time',
            'filename': '04_solar.png',
            'color': '#F39C12'
        },
        {
            'column': 'renewable',
            'ylabel': 'Renewable Power (MW)',
            'title': 'Total Renewable Energy Over Time',
            'filename': '05_renewable.png',
            'color': '#27AE60'
        },
        {
            'column': 'temperature',
            'ylabel': 'Temperature (°C)',
            'title': 'Temperature Over Time',
            'filename': '06_temperature.png',
            'color': '#9B59B6'
        }
    ]

    # 生成每个图像
    for viz in visualizations:
        create_time_series_plot(
            df=df,
            column=viz['column'],
            ylabel=viz['ylabel'],
            title=viz['title'],
            filename=viz['filename'],
            color=viz['color']
        )

    # 创建组合图（所有数据的归一化对比）
    create_combined_plot(df)

    print("\n" + "="*70)
    print("所有可视化图像已生成完成！")
    print("="*70 + "\n")


def create_combined_plot(df):
    """创建归一化的组合对比图"""
    fig, axes = plt.subplots(3, 2, figsize=(18, 12))

    variables = [
        ('price', 'Price ($/MWh)', '#E74C3C'),
        ('load', 'Load (MW)', '#3498DB'),
        ('wind', 'Wind (MW)', '#16A085'),
        ('solar', 'Solar (MW)', '#F39C12'),
        ('renewable', 'Renewable (MW)', '#27AE60'),
        ('temperature', 'Temperature (°C)', '#9B59B6')
    ]

    for idx, (col, label, color) in enumerate(variables):
        row = idx // 2
        col_idx = idx % 2
        ax = axes[row, col_idx]

        # 绘制时序图
        ax.plot(df['timestamp'], df[col], linewidth=0.6, color=color, alpha=0.7)
        ax.set_ylabel(label, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(axis='both', labelsize=10)

        if row == 2:
            ax.set_xlabel('Time', fontsize=12, fontweight='bold')

    plt.suptitle('All Input Data Overview', fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()

    save_path = os.path.join('pic_input_data', '00_all_data_overview.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"已保存: {save_path}")
    plt.close()


def generate_statistics_table(df):
    """生成数据统计表格并保存为文本"""
    stats = []
    columns = ['price', 'load', 'wind', 'solar', 'renewable', 'temperature']

    for col in columns:
        stats.append({
            'Variable': col.capitalize(),
            'Min': f"{df[col].min():.2f}",
            'Max': f"{df[col].max():.2f}",
            'Mean': f"{df[col].mean():.2f}",
            'Std': f"{df[col].std():.2f}"
        })

    stats_df = pd.DataFrame(stats)

    # 保存为CSV
    stats_path = os.path.join('pic_input_data', 'data_statistics.csv')
    stats_df.to_csv(stats_path, index=False)
    print(f"已保存统计表: {stats_path}")

    return stats_df


def main():
    """主函数"""
    print("\n" + "="*70)
    print(" "*15 + "输入数据可视化工具")
    print("="*70)

    # 加载数据
    print("\n正在加载数据...")
    df = load_data('rslt_v1_input_data.csv')
    print(f"数据加载完成！共 {len(df)} 条记录")
    print(f"时间范围: {df['timestamp'].min()} 至 {df['timestamp'].max()}")

    # 生成统计表
    print("\n生成数据统计...")
    stats_df = generate_statistics_table(df)
    print("\n数据统计:")
    print(stats_df.to_string(index=False))

    # 创建所有可视化
    create_all_visualizations(df)

    print("\n任务完成！所有图像已保存到 pic_input_data/ 文件夹")


if __name__ == "__main__":
    main()
