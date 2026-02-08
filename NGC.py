import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

import matplotlib.pyplot as plt
import numpy as np
import os
import torch
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D

def visualize_global_tsne_snapshots_merge(features_global, logger, save_dir, current_epoch, max_samples=3000):
    """
    [IEEE Style] 全局 T-SNE 演变快照
    修改点：合并 Broken Clean 和 Persistent Noise 为统一的 'Persistent Noise' (红色)
    """
    snapshot_dir = os.path.join(save_dir, "global_tsne_snapshots")
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)

    if torch.is_tensor(features_global):
        features_global = features_global.detach().cpu().numpy()

    # 1. 全局随机采样
    num_total = features_global.shape[0]
    if num_total > max_samples:
        np.random.seed(42)
        indices = np.random.choice(num_total, max_samples, replace=False)
        print(f">> [Global t-SNE] Sampling {max_samples} from {num_total} samples...")
    else:
        indices = np.arange(num_total)

    feats_sub = features_global[indices]
    orig_noisy_sub = logger.original_noisy_labels[indices]
    true_labels_sub = logger.true_labels[indices]
    is_orig_noisy = (orig_noisy_sub != true_labels_sub)

    # ================= 核心步骤：计算固定坐标 =================
    print(f">> [Global t-SNE] Computing embedding (Fixed Canvas)...")
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42, perplexity=50)
    emb_2d = tsne.fit_transform(feats_sub)

    # 视口固定
    x_min, x_max = emb_2d[:, 0].min(), emb_2d[:, 0].max()
    y_min, y_max = emb_2d[:, 1].min(), emb_2d[:, 1].max()
    margin = 0.05 * (x_max - x_min)
    xlims = (x_min - margin, x_max + margin)
    ylims = (y_min - margin, y_max + margin)

    # ================= 样式定义 =================
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']

    # 定义颜色
    colors = {
        'Clean': '#1f77b4',  # Blue
        'Noisy': '#d62728',  # Red
        'Clean Stable': '#1f77b4',  # Blue
        'Fixed Noise': '#2ca02c',  # Green
        'Error': '#d62728',  # Red (统一用于所有错误)
    }

    full_history = np.array(logger.refined_history)

    print(f">> [Global t-SNE] Generating snapshots 0 to {current_epoch}...")

    for epoch_i in range(current_epoch + 1):

        point_colors = np.array(['lightgray'] * len(indices), dtype=object)
        z_orders = np.zeros(len(indices))
        title_text = ""

        # --- Epoch 0 ---
        if epoch_i == 0:
            title_text = "Epoch 0: Initial Noisy State"

            # 初始噪声 -> Red
            point_colors[is_orig_noisy] = colors['Noisy']
            z_orders[is_orig_noisy] = 2

            # 初始干净 -> Blue
            point_colors[~is_orig_noisy] = colors['Clean']
            z_orders[~is_orig_noisy] = 1

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Clean'], label='Initially Clean'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Noisy'], label='Initially Noisy'),
            ]

        # --- Epoch > 0 ---
        else:
            title_text = f"Epoch {epoch_i}: Refined State"

            preds_sub = full_history[epoch_i - 1][indices]
            is_pred_correct = (preds_sub == true_labels_sub)

            # 1. Clean Stable (Blue)
            mask_cs = (~is_orig_noisy) & is_pred_correct
            point_colors[mask_cs] = colors['Clean Stable']
            z_orders[mask_cs] = 1

            # 2. Fixed Noise (Green)
            mask_fn = is_orig_noisy & is_pred_correct
            point_colors[mask_fn] = colors['Fixed Noise']
            z_orders[mask_fn] = 2

            # ================= [修改点] 合并错误类型 =================
            # 3. Broken Clean (原本是 Orange，现在改为 Red)
            mask_bc = (~is_orig_noisy) & (~is_pred_correct)
            point_colors[mask_bc] = colors['Error']
            z_orders[mask_bc] = 3  # 错误点置于上层

            # 4. Persistent Noise (Red)
            mask_pn = is_orig_noisy & (~is_pred_correct)
            point_colors[mask_pn] = colors['Error']
            z_orders[mask_pn] = 4  # 错误点置于上层

            # 图例中只保留 3 项：Correct(Clean), Corrected(Fixed), Wrong(Persistent)
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Fixed Noise'], label='Fixed Noise'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Error'], label='Persistent Noise'),
                # 统一图例
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Clean Stable'], label='Clean Stable'),
            ]
            # =======================================================

        # --- 绘图 ---
        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)

        # 排序 zorder 确保错误点(Red)和修正点(Green)浮在普通点(Blue)上面
        sort_idx = np.argsort(z_orders)

        ax.scatter(emb_2d[sort_idx, 0], emb_2d[sort_idx, 1], c=point_colors[sort_idx],
                   s=10, alpha=0.6, edgecolors='none',
                   zorder=10)

        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        ax.set_title(title_text, fontsize=14, fontweight='bold', fontfamily='Times New Roman')
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.5)

        ax.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.95)

        save_path = os.path.join(snapshot_dir, f"global_tsne_epoch_{epoch_i:03d}_m.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    print(f">> [Global t-SNE] Saved snapshots to {snapshot_dir}")

def visualize_global_tsne_snapshots(features_global, logger, save_dir, current_epoch, max_samples=3000):
    """
    [IEEE Style] 全局 T-SNE 演变快照
    特点：
    1. 包含 Epoch 0 (原始状态)。
    2. 随机采样全数据集，降低复杂度。
    3. 固定特征坐标 (Canvas)，只改变颜色。
    """
    snapshot_dir = os.path.join(save_dir, "global_tsne_snapshots")
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)

    if torch.is_tensor(features_global):
        features_global = features_global.detach().cpu().numpy()

    # 1. 全局随机采样 (如果数据量大)
    num_total = features_global.shape[0]
    if num_total > max_samples:
        np.random.seed(42)  # 固定种子保证可复现
        indices = np.random.choice(num_total, max_samples, replace=False)
        print(f">> [Global t-SNE] Sampling {max_samples} from {num_total} samples...")
    else:
        indices = np.arange(num_total)

    # 提取采样后的数据
    feats_sub = features_global[indices]
    orig_noisy_sub = logger.original_noisy_labels[indices]
    true_labels_sub = logger.true_labels[indices]
    is_orig_noisy = (orig_noisy_sub != true_labels_sub)

    # ================= 核心步骤：计算固定坐标 (Epoch N Features) =================
    print(f">> [Global t-SNE] Computing embedding (Fixed Canvas)...")
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42, perplexity=50)
    emb_2d = tsne.fit_transform(feats_sub)

    # 视口固定
    x_min, x_max = emb_2d[:, 0].min(), emb_2d[:, 0].max()
    y_min, y_max = emb_2d[:, 1].min(), emb_2d[:, 1].max()
    margin = 0.05 * (x_max - x_min)
    xlims = (x_min - margin, x_max + margin)
    ylims = (y_min - margin, y_max + margin)

    # ================= 样式定义 =================
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    colors = {
        'Clean': '#1f77b4',  # Blue (Initial state for clean)
        'Noisy': '#d62728',  # Red (Initial state for noisy)
        'Clean Stable': '#1f77b4',
        'Fixed Noise': '#2ca02c',  # Green
        'Persistent': '#d62728',
        'Broken': '#ff7f0e'  # Orange
    }

    full_history = np.array(logger.refined_history)

    # ================= 循环生成快照 (0 -> Current) =================
    # 范围：0 (Epoch 0) 到 current_epoch (包含)
    print(f">> [Global t-SNE] Generating snapshots 0 to {current_epoch}...")

    for epoch_i in range(current_epoch + 1):

        # 初始化颜色数组
        point_colors = np.array(['lightgray'] * len(indices), dtype=object)
        z_orders = np.zeros(len(indices))
        title_text = ""

        # --- 逻辑分支：Epoch 0 vs Epoch > 0 ---
        if epoch_i == 0:
            # [Epoch 0]: 原始噪声分布
            title_text = "Epoch 0: Initial Noisy State"

            # 逻辑：如果 原标签 != 真标签 -> 红色 (Noisy)
            #       如果 原标签 == 真标签 -> 蓝色 (Clean)
            point_colors[is_orig_noisy] = colors['Noisy']
            z_orders[is_orig_noisy] = 2

            point_colors[~is_orig_noisy] = colors['Clean']
            z_orders[~is_orig_noisy] = 1

            # Epoch 0 的图例元素
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Clean'], label='Initially Clean'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Noisy'], label='Initially Noisy'),
            ]

        else:
            # [Epoch > 0]: 修正后的状态
            # 注意：logger history 的索引 0 对应 Epoch 1
            title_text = f"Epoch {epoch_i}: Refined State"

            preds_sub = full_history[epoch_i - 1][indices]
            is_pred_correct = (preds_sub == true_labels_sub)

            # 1. Clean Stable (Blue)
            mask_cs = (~is_orig_noisy) & is_pred_correct
            point_colors[mask_cs] = colors['Clean Stable']
            z_orders[mask_cs] = 1

            # 2. Broken Clean (Orange)
            mask_bc = (~is_orig_noisy) & (~is_pred_correct)
            point_colors[mask_bc] = colors['Broken']
            z_orders[mask_bc] = 3

            # 3. Fixed Noise (Green)
            mask_fn = is_orig_noisy & is_pred_correct
            point_colors[mask_fn] = colors['Fixed Noise']
            z_orders[mask_fn] = 2

            # 4. Persistent Noise (Red)
            mask_pn = is_orig_noisy & (~is_pred_correct)
            point_colors[mask_pn] = colors['Persistent']
            z_orders[mask_pn] = 4

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Fixed Noise'], label='Fixed Noise'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Persistent'], label='Persistent Noise'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Clean Stable'], label='Clean Stable'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Broken'], label='Broken Clean'),
            ]

        # --- 绘图 ---
        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)

        ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=point_colors,
                   s=10, alpha=0.6, edgecolors='none',
                   zorder=10)  # 无边框以提高渲染速度和清晰度

        # 排序 zorder 使得高优先级的点覆盖低优先级的 (如 Fixed 覆盖 Clean)
        # (matplotlib scatter zorder hack requires sorting input, simplified here just by logic)

        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        ax.set_title(title_text, fontsize=14, fontweight='bold', fontfamily='Times New Roman')
        ax.set_xticks([])
        ax.set_yticks([])

        # 极简边框
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.5)

        # 图例
        ax.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.95)

        # 保存
        save_path = os.path.join(snapshot_dir, f"global_tsne_epoch_{epoch_i:03d}.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    print(f">> [Global t-SNE] Saved snapshots to {snapshot_dir}")

def visualize_global_metrics(logger, save_dir, epoch_idx):
    """
    [IEEE Style] 全局 (Global) 标签演变分析
    包含了所有类别的汇总数据，展示模型的整体去噪能力。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # ================= IEEE Style Settings =================
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'mathtext.fontset': 'stix',
        'axes.linewidth': 1.0,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'font.size': 10,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
    })

    # 1. 准备全量数据 (不筛选类别)
    # history matrix: (Current Epochs, N_total)
    history_matrix = np.array(logger.refined_history)

    # 原始状态
    true_labels = logger.true_labels
    orig_noisy = logger.original_noisy_labels

    # 基础掩码
    is_originally_noisy = (orig_noisy != true_labels)
    num_total = len(true_labels)
    num_orig_noise = is_originally_noisy.sum()
    num_orig_clean = num_total - num_orig_noise

    # 统计列表
    list_fixed = []
    list_persistent = []
    list_clean = []
    list_broken = []

    rate_recall = []  # 噪声修正率 (Recall)
    rate_corruption = []  # 干净误伤率 (FPR)
    rate_precision = []  # 修正精度 (Precision) - 修正对的 / 总共改了的

    current_epochs_range = logger.epochs

    for i in range(len(current_epochs_range)):
        current_preds = history_matrix[i]
        # 全局判断：预测是否等于真实标签
        is_pred_correct = (current_preds == true_labels)

        # 绝对数量统计
        n_clean_stable = ((~is_originally_noisy) & is_pred_correct).sum()
        n_broken = ((~is_originally_noisy) & (~is_pred_correct)).sum()
        n_fixed = (is_originally_noisy & is_pred_correct).sum()
        n_persistent = (is_originally_noisy & (~is_pred_correct)).sum()

        list_clean.append(n_clean_stable)
        list_broken.append(n_broken)
        list_fixed.append(n_fixed)
        list_persistent.append(n_persistent)

        # 比率统计
        recall = (n_fixed / num_orig_noise) * 100 if num_orig_noise > 0 else 0.0
        corruption = (n_broken / num_orig_clean) * 100 if num_orig_clean > 0 else 0.0

        # Precision: 在所有被模型判定为“需要修改”且改了的样本中，改对的比例
        # 修改行为 = (orig != current)
        # 改对了 = (orig != current) & (current == true) -> 其实就是 fixed
        # 总修改 = (orig != current)
        has_changed = (orig_noisy != current_preds)
        n_changed = has_changed.sum()
        precision = (n_fixed / n_changed) * 100 if n_changed > 0 else 0.0

        rate_recall.append(recall)
        rate_corruption.append(corruption)
        rate_precision.append(precision)

    # ================= 绘图 =================
    fig, axes = plt.subplots(2, 1, figsize=(8, 9), constrained_layout=True)

    # --- (a) Global Composition (Stacked Area) ---
    ax1 = axes[0]
    colors = {'Fixed': '#2ca02c', 'Persistent': '#d62728', 'Clean': '#1f77b4', 'Broken': '#ff7f0e'}

    y_stack = [list_fixed, list_persistent, list_clean, list_broken]
    labels_stack = ['Fixed Noise (TN)', 'Persistent Noise (FN)', 'Clean Stable (TP)', 'Broken Clean (FP)']
    colors_stack = [colors['Fixed'], colors['Persistent'], colors['Clean'], colors['Broken']]

    ax1.stackplot(current_epochs_range, y_stack, labels=labels_stack, colors=colors_stack,
                  alpha=0.85, edgecolor='white', linewidth=0.3)

    ax1.set_xlim(current_epochs_range[0], current_epochs_range[-1])
    ax1.set_ylim(0, num_total)
    ax1.set_ylabel("Number of Samples (Global)")
    ax1.set_title("(a) Global Composition Dynamics (All Classes)", loc='left', fontweight='bold')
    ax1.grid(True, linestyle=':', color='gray', alpha=0.6)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)

    # --- (b) Global Performance Metrics (Line Chart) ---
    ax2 = axes[1]

    ax2.plot(current_epochs_range, rate_recall, color=colors['Fixed'], linestyle='-',
             linewidth=1.5, marker='o', markersize=4, label='Global Noise Correction Rate (Recall)')

    ax2.plot(current_epochs_range, rate_corruption, color=colors['Broken'], linestyle='--',
             linewidth=1.5, marker='x', markersize=5, label='Global Clean Corruption Rate (Error)')

    ax2.plot(current_epochs_range, rate_precision, color='purple', linestyle='-.',
             linewidth=1.2, marker='s', markersize=3, alpha=0.7, label='Correction Precision')

    ax2.set_xlim(current_epochs_range[0], current_epochs_range[-1])
    ax2.set_ylim(-2, 105)
    ax2.set_xlabel("Training Epochs")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Global Correction Efficacy", loc='left', fontweight='bold')
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(True, linestyle=':', color='gray', alpha=0.6)
    ax2.legend(loc='lower right', frameon=True, edgecolor='black', fancybox=False)

    # 保存
    save_path = os.path.join(save_dir, f"global_evolution_epoch_{epoch_idx}")
    plt.savefig(f"{save_path}.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{save_path}.png", format='png', bbox_inches='tight')
    plt.close()
    print(f">> [Global Metrics] Saved chart to {save_path}.png")

def visualize_tsne_snapshots(features_global, logger, target_class, save_dir, current_epoch, max_samples=2000):
    """
    [IEEE Style] 生成 T-SNE 演变快照 (含 Epoch 0)

    Args:
        features_global: 当前轮次的全量特征 (Tensor or Numpy)
        logger: 包含历史标签的记录器
        target_class: 目标分析类别 (True Label)
        save_dir: 保存目录
        current_epoch: 当前轮次
    """
    snapshot_dir = os.path.join(save_dir, "tsne_snapshots")
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)

    # ================= 数据准备 =================
    if torch.is_tensor(features_global):
        features_global = features_global.detach().cpu().numpy()

    # 1. 锁定目标类别的样本索引 (基于真实标签)
    target_indices = np.where(logger.true_labels == target_class)[0]

    # 2. 采样逻辑
    if len(target_indices) > max_samples:
        np.random.seed(42)
        sampled_subset = np.random.choice(len(target_indices), max_samples, replace=False)
        target_indices = target_indices[sampled_subset]

    # 提取子集数据
    feats_sub = features_global[target_indices]
    orig_noisy_sub = logger.original_noisy_labels[target_indices]
    # 判断哪些原本就是噪声 (Original Label != True Label)
    is_orig_noisy = (orig_noisy_sub != target_class)

    # ================= 核心步骤：计算固定坐标 (Fixed Canvas) =================
    print(f">> [t-SNE] Computing embedding for True Class {target_class} (N={len(target_indices)})...")
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(feats_sub)

    # 归一化坐标范围
    x_min, x_max = emb_2d[:, 0].min(), emb_2d[:, 0].max()
    y_min, y_max = emb_2d[:, 1].min(), emb_2d[:, 1].max()
    margin = 0.05 * (x_max - x_min)
    xlims = (x_min - margin, x_max + margin)
    ylims = (y_min - margin, y_max + margin)

    # ================= 样式定义 =================
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']

    colors = {
        'Clean Stable': '#1f77b4',  # Blue
        'Fixed Noise': '#2ca02c',  # Green
        'Persistent Noise': '#d62728',  # Red
        'Broken Clean': '#ff7f0e',  # Orange
        'Initial Clean': '#1f77b4',  # Blue (Epoch 0)
        'Initial Noisy': '#d62728'  # Red (Epoch 0)
    }

    full_history = np.array(logger.refined_history)

    # ================= 循环生成快照 (0 -> Current) =================
    # range(current_epoch + 1) 会遍历 0, 1, 2, ..., current_epoch
    print(f">> [t-SNE] Generating snapshots from Epoch 0 to {current_epoch}...")

    for epoch_i in range(current_epoch + 1):

        # 初始化颜色数组
        point_colors = np.array(['lightgray'] * len(target_indices), dtype=object)
        z_orders = np.zeros(len(target_indices))
        title_text = ""
        legend_elements = []

        # --- 分支处理：Epoch 0 vs Epoch > 0 ---
        if epoch_i == 0:
            # [Epoch 0]: 原始状态 (Initial State)
            title_text = f"Epoch 0: Initial Noisy Labels"

            # 逻辑：
            # 1. 初始干净样本 (True Label == Original Label) -> Blue
            mask_init_clean = (~is_orig_noisy)
            point_colors[mask_init_clean] = colors['Initial Clean']
            z_orders[mask_init_clean] = 1

            # 2. 初始噪声样本 (True Label != Original Label) -> Red
            mask_init_noisy = is_orig_noisy
            point_colors[mask_init_noisy] = colors['Initial Noisy']
            z_orders[mask_init_noisy] = 2

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Initial Clean'],
                       label='Initially Clean (Correct)'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Initial Noisy'],
                       label='Initially Noisy (Wrong)'),
            ]

        else:
            # [Epoch > 0]: 修正演变状态
            title_text = f"Epoch {epoch_i}: Refined Labels"

            # 获取对应轮次的预测 (logger history index 从 0 开始对应 Epoch 1)
            preds_sub = full_history[epoch_i - 1][target_indices]
            is_pred_correct = (preds_sub == target_class)

            # 1. Clean Stable (Blue)
            mask_cs = (~is_orig_noisy) & is_pred_correct
            point_colors[mask_cs] = colors['Clean Stable']
            z_orders[mask_cs] = 1

            # 2. Broken Clean (Orange)
            mask_bc = (~is_orig_noisy) & (~is_pred_correct)
            point_colors[mask_bc] = colors['Broken Clean']
            z_orders[mask_bc] = 3

            # 3. Fixed Noise (Green)
            mask_fn = is_orig_noisy & is_pred_correct
            point_colors[mask_fn] = colors['Fixed Noise']
            z_orders[mask_fn] = 2

            # 4. Persistent Noise (Red)
            mask_pn = is_orig_noisy & (~is_pred_correct)
            point_colors[mask_pn] = colors['Persistent Noise']
            z_orders[mask_pn] = 4

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Fixed Noise'], label='Fixed Noise'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Persistent Noise'],
                       label='Persistent Noise'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Clean Stable'], label='Clean Stable'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=colors['Broken Clean'], label='Broken Clean'),
            ]

        # --- 绘图 ---
        fig, ax = plt.subplots(figsize=(6, 6), dpi=150)

        # 绘制散点 (zorder 越高越在上面，方便观察红色/橙色等少数派)
        # 我们在这里通过argsort z_orders 来确保绘制顺序，避免遮挡
        sort_idx = np.argsort(z_orders)

        ax.scatter(emb_2d[sort_idx, 0], emb_2d[sort_idx, 1], c=point_colors[sort_idx],
                   s=15, alpha=0.75, edgecolors='white', linewidth=0.2,
                   zorder=10)

        # 固定坐标轴
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)

        # 标题与修饰
        ax.set_title(title_text, fontsize=14, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_edgecolor('gray')
            spine.set_linewidth(0.5)

        # 图例
        ax.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.9)

        # 保存
        save_path = os.path.join(snapshot_dir, f"tsne_epoch_{epoch_i:03d}.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    print(f">> [t-SNE] Saved {current_epoch + 1} snapshots to {snapshot_dir}")

def visualize_class_evolution(logger, target_class, save_dir, epoch_idx):
    """
    [IEEE Transaction Style] 分析指定类别的标签演变过程
    Figure (a): 堆叠面积图 (绝对数量趋势)
    Figure (b): 双轴/多线折线图 (关键比率指标趋势 - 替代热力图)
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # ================= IEEE Journal Styling =================
    # 字体配置：Times New Roman, 适合双栏排版的大小
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'mathtext.fontset': 'stix',  # LaTeX 风格数学公式
        'axes.linewidth': 1.0,  # 边框线宽
        'xtick.direction': 'in',  # 刻度向内
        'ytick.direction': 'in',
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'figure.dpi': 300,  # 高DPI预览
        'savefig.dpi': 600,  # 印刷级DPI
    })
    # ========================================================

    # 1. 数据准备
    target_indices = np.where(logger.true_labels == target_class)[0]
    num_samples = len(target_indices)

    if num_samples == 0:
        return

    history_matrix = np.array(logger.refined_history)[:, target_indices]
    original_noisy_subset = logger.original_noisy_labels[target_indices]
    is_originally_noisy = (original_noisy_subset != target_class)

    # 统计基础数据
    num_orig_noise = is_originally_noisy.sum()
    num_orig_clean = (~is_originally_noisy).sum()

    # 准备绘图列表
    list_clean_stable = []
    list_broken_clean = []
    list_fixed_noise = []
    list_persistent_noise = []

    # 准备比率指标 (用于折线图)
    rate_recall = []  # 噪声修正率 (Fixed / Total Noise)
    rate_corruption = []  # 干净误伤率 (Broken / Total Clean)
    rate_purity = []  # 该类当前整体纯度 (Correct / Total)

    current_epochs_range = logger.epochs

    for i in range(len(current_epochs_range)):
        current_preds = history_matrix[i]
        is_pred_correct = (current_preds == target_class)

        # 绝对数量
        n_clean_stable = ((~is_originally_noisy) & is_pred_correct).sum()
        n_broken = ((~is_originally_noisy) & (~is_pred_correct)).sum()
        n_fixed = (is_originally_noisy & is_pred_correct).sum()
        n_persistent = (is_originally_noisy & (~is_pred_correct)).sum()

        list_clean_stable.append(n_clean_stable)
        list_broken_clean.append(n_broken)
        list_fixed_noise.append(n_fixed)
        list_persistent_noise.append(n_persistent)

        # 计算比率 (处理分母为0的情况)
        recall = (n_fixed / num_orig_noise) * 100 if num_orig_noise > 0 else 0.0
        corruption = (n_broken / num_orig_clean) * 100 if num_orig_clean > 0 else 0.0
        purity = (is_pred_correct.sum() / num_samples) * 100

        rate_recall.append(recall)
        rate_corruption.append(corruption)
        rate_purity.append(purity)

    # ================= 绘图初始化 =================
    # 使用 constrained_layout 自动调整间距，适合期刊紧凑布局
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), constrained_layout=True)

    # === Figure (a): Stacked Area Chart (Macro Composition) ===
    ax1 = axes[0]

    # 顶刊配色：高对比度、色盲友好 (Blue/Orange/Green/Red 变体)
    colors = {
        'Fixed': '#2ca02c',  # Green (Strong)
        'Persistent': '#d62728',  # Red (Strong)
        'Clean': '#1f77b4',  # Blue (Neutral)
        'Broken': '#ff7f0e'  # Orange (Warning)
    }

    y_stack = [list_fixed_noise, list_persistent_noise, list_clean_stable, list_broken_clean]
    labels_stack = [
        'Fixed Noise (TN)',
        'Persistent Noise (FN)',
        'Clean Stable (TP)',
        'Broken Clean (FP)'
    ]
    colors_stack = [colors['Fixed'], colors['Persistent'], colors['Clean'], colors['Broken']]

    # 绘制堆叠图
    ax1.stackplot(current_epochs_range, y_stack, labels=labels_stack, colors=colors_stack,
                  alpha=0.85, edgecolor='white', linewidth=0.3)

    # 样式细节
    ax1.set_xlim(current_epochs_range[0], current_epochs_range[-1])
    ax1.set_ylim(0, num_samples)
    ax1.set_ylabel("Number of Samples")
    ax1.set_title("(a) Composition Dynamics of True Class Samples", loc='left', fontweight='bold', fontsize=11)

    # 网格与图例
    ax1.grid(True, linestyle=':', color='gray', alpha=0.6)
    # 图例放在顶部，横向排列，去除边框 (TIFS 风格)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False, fontsize=9, handlelength=1.0)

    # === Figure (b): Line Chart (Performance Metrics) ===
    # 替代原有的热力图，展示 Recall vs Corruption 的权衡
    ax2 = axes[1]

    # 线型定义：不同指标使用不同 Marker 和线型，便于黑白打印区分
    # Line 1: Noise Correction Rate (Recall) -> 核心指标，实线 + 圆点
    ax2.plot(current_epochs_range, rate_recall, color=colors['Fixed'],
             linestyle='-', linewidth=1.5, marker='o', markersize=4,
             label='Noise Correction Rate (Recall)')

    # Line 2: Clean Corruption Rate (Error) -> 负面指标，虚线 + 叉号
    ax2.plot(current_epochs_range, rate_corruption, color=colors['Broken'],
             linestyle='--', linewidth=1.5, marker='x', markersize=5,
             label='Clean Corruption Rate (Error)')

    # Line 3: Overall Purity -> 总体指标，点线 + 方块
    ax2.plot(current_epochs_range, rate_purity, color='black',
             linestyle='-.', linewidth=1.2, marker='s', markersize=3, alpha=0.7,
             label='Overall Cluster Purity')

    # 样式细节
    ax2.set_xlim(current_epochs_range[0], current_epochs_range[-1])
    ax2.set_ylim(-2, 105)  # 稍微留点余地
    ax2.set_xlabel("Training Epochs")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Evolution of Correction Efficacy", loc='left', fontweight='bold', fontsize=11)

    # 强制整数刻度
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 网格
    ax2.grid(True, linestyle=':', color='gray', alpha=0.6)

    # 图例 (右下角)
    ax2.legend(loc='lower right', frameon=True, edgecolor='black', framealpha=1.0, fancybox=False)

    # ================= 保存 =================
    save_path = os.path.join(save_dir, f"evolution_class_{target_class}_epoch_{epoch_idx}")

    # 保存 PDF (矢量，投稿用) 和 PNG (预览)
    plt.savefig(f"{save_path}.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{save_path}.png", format='png', bbox_inches='tight')
    plt.close()
    print(f">> [IEEE TIFS Style] Saved chart to {save_path}.pdf")

class NGCLogger:
    def __init__(self):
        # 存储每一轮的修正标签: list of (N,) numpy arrays
        self.refined_history = []
        self.epochs = []

        # 只需要存一次的数据
        self.true_labels = None
        self.original_noisy_labels = None
        self.initialized = False

    def initialize(self, true_labels, original_noisy_labels):
        """初始化：存储静态的 Ground Truth 和 原始噪声标签"""
        if torch.is_tensor(true_labels):
            true_labels = true_labels.detach().cpu().numpy()
        if torch.is_tensor(original_noisy_labels):
            original_noisy_labels = original_noisy_labels.detach().cpu().numpy()

        self.true_labels = true_labels
        self.original_noisy_labels = original_noisy_labels
        self.initialized = True

    def log_epoch(self, epoch, refined_labels):
        """记录每一轮的修正结果"""
        self.epochs.append(epoch)
        if torch.is_tensor(refined_labels):
            refined_labels = refined_labels.detach().cpu().numpy()
        # 使用 copy 防止引用被覆盖
        self.refined_history.append(refined_labels.copy())

def visualize_ngc_process(features, W, noisy_labels, refined_labels, clean_mask, epoch):
    """
    可视化 NGC 的三个阶段：原始噪声 -> 图传播修正 -> 几何筛选
    Args:
        features: (N, D) 归一化后的特征
        W: (N, N) 稀疏邻接矩阵
        noisy_labels: (N,) 原始数据集的含噪标签
        refined_labels: (N,) 标签传播后的硬标签
        clean_mask: (N,) 最终筛选的干净样本掩码
        epoch: 当前轮数
    """
    print(f">> [Vis] Generating visualization for Epoch {epoch}...")

    # 1. 降维 (t-SNE) - 将特征映射到 2D
    # 为了速度，如果数据量大，可以先用 PCA 降到 50 维再做 t-SNE
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=42)
    emb_2d = tsne.fit_transform(features)

    # 设置颜色盘 (支持 10 类)
    cmap = plt.get_cmap('tab10')

    # 创建画布
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    plt.suptitle(f'NGC Process Visualization - Epoch {epoch}', fontsize=20)

    # --- Plot 1: 原始含噪分布 (The Messy Input) ---
    ax = axes[0]
    ax.set_title("1. Original Noisy Labels\n(Input)", fontsize=14)
    scatter = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=noisy_labels, cmap=cmap, s=20, alpha=0.7)
    ax.legend(*scatter.legend_elements(), title="Classes")
    ax.set_xticks([])
    ax.set_yticks([])

    # --- Plot 2: 图结构与修正 (The Correction) ---
    # 重点展示：连线 + 哪些点被改了
    ax = axes[1]
    ax.set_title("2. Graph Propagation & Changes\n(Red Circle = Label Changed)", fontsize=14)

    # 绘制背景点 (使用修正后的颜色)
    ax.scatter(emb_2d[:, 0], emb_2d[:, 1], c=refined_labels, cmap=cmap, s=10, alpha=0.3)

    # 绘制边 (只绘制一部分边以防变成一团乱麻，例如只画 clean 样本之间的边)
    # 转换稀疏矩阵为 COO 格式以便循环
    W_coo = W.tocoo()
    # 为了可视化清晰，我们随机采样 1000 条边，或者只画权重大的边
    num_edges_to_draw = min(1000, W_coo.nnz)
    indices = np.random.choice(W_coo.nnz, num_edges_to_draw, replace=False)

    for i in indices:
        src, dst = W_coo.row[i], W_coo.col[i]
        # 画线
        x_coords = [emb_2d[src, 0], emb_2d[dst, 0]]
        y_coords = [emb_2d[src, 1], emb_2d[dst, 1]]
        ax.plot(x_coords, y_coords, c='gray', alpha=0.1, linewidth=0.5)

    # 高亮被改变标签的样本
    changed_indices = np.where(noisy_labels != refined_labels)[0]
    if len(changed_indices) > 0:
        ax.scatter(emb_2d[changed_indices, 0], emb_2d[changed_indices, 1],
                   facecolors='none', edgecolors='red', s=80, linewidth=1.5, label='Changed')
        ax.legend(loc='upper right')
    ax.set_xticks([])
    ax.set_yticks([])

    # --- Plot 3: 几何筛选结果 (The Selection) ---
    # 展示 LCC 筛选出的 Clean Set
    ax = axes[2]
    ax.set_title(f"3. Geometry Selection (LCC)\n(Selected: {clean_mask.sum()}/{len(clean_mask)})", fontsize=14)

    # 绘制被剔除的样本 (灰色, 透明度高)
    rejected_mask = ~clean_mask
    ax.scatter(emb_2d[rejected_mask, 0], emb_2d[rejected_mask, 1],
               c='gray', s=10, alpha=0.2, label='Rejected (Noise/OOD)')

    # 绘制被选中的干净样本 (实色, 大点)
    # 使用 refined labels 上色
    ax.scatter(emb_2d[clean_mask, 0], emb_2d[clean_mask, 1],
               c=refined_labels[clean_mask], cmap=cmap, s=30, alpha=0.9, edgecolor='k', linewidth=0.5,
               label='Selected (Clean)')

    ax.legend(loc='upper right')
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout()
    plt.show()
    # 如果在服务器上运行无法显示，使用 plt.savefig(f"ngc_epoch_{epoch}.png")
class NGCGraphManager:
    def __init__(self, k=10, alpha=0.5):
        """
        Args:
            k: k-NN 的邻居数量
            alpha: 标签传播中的平衡系数 (公式 2)
        """
        self.k = k
        self.alpha = alpha

    def compute_knn_graph(self, features):
        """
        构建 k-NN 图 (对应论文 3.3 开头)
        features: (N, D) normalized features
        Return: Sparse adjacency matrix W
        """
        # 计算余弦相似度 (假设 features 已经做过 L2 norm)
        # N x N，大数据集建议使用 Faiss 库加速，这里用 PyTorch 演示
        sim_matrix = torch.mm(features, features.t())

        # 获取 Top-k (包括自己，所以取 k+1)
        _, indices = torch.topk(sim_matrix, k=self.k + 1, dim=1)
        indices = indices[:, 1:]  # 去掉自己

        # 构建稀疏矩阵 W
        N = features.size(0)
        row = torch.arange(N).view(-1, 1).repeat(1, self.k).flatten()
        col = indices.flatten()
        data = torch.ones(N * self.k)  # 简化版：权重设为1，也可以用 sim 值

        # 转换为 Scipy 稀疏矩阵以便后续计算
        W = sparse.coo_matrix((data.numpy(), (row.numpy(), col.numpy())), shape=(N, N))

        # 构造对称矩阵 (无向图)
        W = (W + W.T) / 2
        W.data = np.where(W.data > 0, 1, 0)  # 二值化，如论文所述
        return W

    def label_propagation(self, W, Y_init, max_iter=20):
        """
        图基噪声修正 (公式 2)
        求解 J(Y_tilde) 的最小值，通常使用迭代法收敛
        W: Adjacency matrix
        Y_init: (N, C) 初始标签矩阵 (One-hot for clean, Soft for others)
        """
        # 计算归一化拉普拉斯矩阵 D^(-1/2) W D^(-1/2)
        D = np.array(W.sum(axis=1)).flatten()
        D_sqrt_inv = np.power(D, -0.5)
        D_sqrt_inv[np.isinf(D_sqrt_inv)] = 0
        D_mat_inv_sqrt = sparse.diags(D_sqrt_inv)
        S = D_mat_inv_sqrt @ W @ D_mat_inv_sqrt
        # 迭代求解: Y_{t+1} = alpha * S * Y_t + (1-alpha) * Y_init
        Y = Y_init.detach().numpy() if torch.is_tensor(Y_init) else Y_init
        Y_tilde = Y.copy()
        for _ in range(max_iter):
            Y_tilde = self.alpha * (S @ Y_tilde) + (1 - self.alpha) * Y
        return torch.tensor(Y_tilde, dtype=torch.float32)

    def geometry_sample_selection(self, W, pseudo_labels):
        """
        基于几何的样本筛选 (Section 3.4)
        提取每个类别的最大连通分量 (LCC)

        W: Adjacency Matrix (from graph)
        pseudo_labels: (N,) Hard labels derived from refined Y_tilde
        Return: Boolean mask (N,) indicating clean samples
        """
        N = W.shape[0]
        num_classes = pseudo_labels.max().item() + 1
        clean_mask = np.zeros(N, dtype=bool)

        # 将稀疏矩阵转为 CSR 格式加速切片
        W_csr = W.tocsr()
        pseudo_labels_np = pseudo_labels.numpy()

        for k in range(num_classes):
            # 1. 找到预测为类别 k 的节点索引
            idx_k = np.where(pseudo_labels_np == k)[0]

            if len(idx_k) == 0:
                continue

            # 2. 构建类特定子图 (Class-specific Subgraph)
            # 仅保留 idx_k 内部的连接
            subgraph = W_csr[idx_k][:, idx_k]

            # 3. 计算连通分量
            n_components, labels = connected_components(
                csgraph=subgraph, directed=False, return_labels=True
            )

            # 4. 找到最大的连通分量 (LCC)
            if n_components > 0:
                # 统计每个 component 的大小
                unique_labels, counts = np.unique(labels, return_counts=True)
                lcc_label = unique_labels[np.argmax(counts)]

                # 获取 LCC 对应的局部索引
                lcc_local_indices = np.where(labels == lcc_label)[0]

                # 映射回全局索引并标记为 clean
                clean_indices = idx_k[lcc_local_indices]
                clean_mask[clean_indices] = True

        return torch.tensor(clean_mask, dtype=torch.bool)

class NGCLoss(torch.nn.Module):
    def __init__(self, tau1=0.1, tau2=0.1):
        super().__init__()
        self.tau1 = tau1  # 实例级温度
        self.tau2 = tau2  # 子图级温度

    def instance_contrastive_loss(self, z, z_aug):
        """
        公式 (5): Instance-level Contrastive Loss (Standard SimCLR style)
        """
        batch_size = z.shape[0]
        # 拼接特征: [z; z_aug]
        features = torch.cat([z, z_aug], dim=0)
        # 计算相似度矩阵
        sim_mat = torch.matmul(features, features.T) / self.tau1
        # Mask 掉自己与自己
        mask = torch.eye(2 * batch_size, device=z.device).bool()
        sim_mat.masked_fill_(mask, -float('inf'))
        # 正样本对: (i, i+batch_size) 和 (i+batch_size, i)
        pos_mask = torch.zeros_like(sim_mat, dtype=torch.bool)
        pos_mask.fill_diagonal_(0)
        # 创建对角线偏移矩阵来标记正样本
        idx = torch.arange(batch_size, device=z.device)
        pos_mask[idx, idx + batch_size] = True
        pos_mask[idx + batch_size, idx] = True
        # Log-Softmax
        logits = F.log_softmax(sim_mat, dim=1)
        # 选取正样本对的概率
        loss = - (logits * pos_mask.float()).sum() / (2 * batch_size)
        return loss




import torch


class TemporalEnsembleManager:
    def __init__(self, num_samples, num_classes, alpha=0.6):  # alpha 论文推荐 0.6 或 0.8
        self.alpha = alpha
        # 存储所有样本的历史预测平均值 (N, C)
        # 放在 CPU 上以节省显存
        self.Z = torch.zeros(num_samples, num_classes).float()
        self.initialized = False  # 标记是否已初始化非零值

    def update(self, current_preds, indices):
        """
        更新部分样本的预测值 (Batch Update)
        current_preds: (Batch, C) Softmax 后的概率
        indices: (Batch,) 样本索引
        """
        current_preds = current_preds.detach().cpu()
        indices = indices.cpu()

        # 如果对应的 Z 位置还是全 0 (第一轮)，直接赋值
        # 注意：这里简化处理，也可以用 time_step 全局控制
        # 我们使用 mask 判断哪些样本是第一次被记录

        # 获取当前这些索引对应的旧 Z 值
        old_Z = self.Z[indices]

        # 判断是否是第一次更新 (如果 sum 是 0 说明还没存过)
        is_first_update = (old_Z.sum(dim=1) == 0)

        # 第一次更新的样本直接赋值，非第一次的做 EMA
        # Z = alpha * Z + (1-alpha) * P
        new_Z = self.alpha * old_Z + (1 - self.alpha) * current_preds

        # 将第一次更新的样本的值强制设为 current_preds (修正启动偏差)
        new_Z[is_first_update] = current_preds[is_first_update]

        self.Z[indices] = new_Z

    def get_smoothed_probs(self, indices=None):
        """
        获取平滑后的预测概率。
        如果 indices 为 None，返回全量数据的 Z (按索引顺序)
        """
        if indices is None:
            # 为了保证概率和为 1，做一个归一化 (因为 EMA 后和可能略微偏离 1)
            probs = self.Z
        else:
            probs = self.Z[indices.cpu()]

        # 归一化处理
        row_sums = probs.sum(dim=1, keepdim=True)
        # 避免除以 0
        row_sums[row_sums == 0] = 1.0
        return probs / row_sums

def train_epoch_simulation(model, dataloader, graph_manager, ngc_criterion, epoch):
    """
    模拟单个 Epoch 的训练逻辑
    """

    # --- 阶段 1: 数据准备与图构建 (通常在 Epoch 开始前做一次) ---
    # 假设我们已经提取了所有训练数据的特征和预测
    # all_features: (N, D), all_probs: (N, C)
    print("Building Graph and Selecting Samples...")

    # 模拟数据
    N = 1000
    all_features = torch.randn(N, 128)  # Normalized
    all_features = F.normalize(all_features, dim=1)

    # 模拟初始噪声标签 (One-hot) 和模型预测
    noisy_labels = torch.randint(0, 10, (N,))
    all_probs = F.softmax(torch.randn(N, 10), dim=1)

    # 1. 构建图
    W = graph_manager.compute_knn_graph(all_features)

    # 2. 准备初始标签矩阵 Y
    # 论文中: Clean set用one-hot, 其他用 temporal ensemble prediction
    # 这里简化: 全部用当前预测作为初始软标签，或者混合
    Y_init = all_probs

    # 3. 标签传播 (Section 3.3)
    Y_refined = graph_manager.label_propagation(W, Y_init)

    # 获取用于筛选的硬标签
    pseudo_labels = torch.argmax(Y_refined, dim=1)

    # 4. 几何筛选 (Section 3.4) - 获取 clean mask
    clean_mask_global = graph_manager.geometry_sample_selection(W, pseudo_labels)

    print(f"Selected {clean_mask_global.sum()} clean samples out of {N}")

    # --- 阶段 2: Mini-batch 训练 ---
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for batch_idx, (images, images_aug, targets, indices) in enumerate(dataloader):
        # indices: 当前 batch 在全集中的索引，用于查找 global mask

        z, pred = model(images)  # 原图特征和预测
        z_aug, _ = model(images_aug)  # 增强图特征

        # 获取当前 batch 对应的修正标签和 clean mask
        batch_clean_mask = clean_mask_global[indices].to(z.device)
        batch_refined_targets = Y_refined[indices].to(z.device)
        batch_pseudo_labels = pseudo_labels[indices].to(z.device)

        # 1. Cross Entropy Loss (使用修正后的软标签)
        # PyTorch CE 默认接受 class index，如果是软标签需要自行实现 -sum(y * log(p))
        log_prob = F.log_softmax(pred, dim=1)
        loss_ce = -torch.sum(batch_refined_targets * log_prob, dim=1).mean()

        # 2. Instance Contrastive Loss (Eq 5)
        loss_inst = ngc_criterion.instance_contrastive_loss(F.normalize(z), F.normalize(z_aug))

        # 3. Subgraph Contrastive Loss (Eq 6)
        # 仅基于 clean samples 拉近距离
        loss_sub = ngc_criterion.subgraph_contrastive_loss(
            F.normalize(z), batch_pseudo_labels, batch_clean_mask
        )

        # Total Loss
        loss = loss_ce + loss_inst + loss_sub

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# ==========================================
# 0. 辅助类：模拟数据和模型
# ==========================================

class SimpleBackbone(nn.Module):
    """一个简单的线性模型，模拟 ResNet 的输出"""

    def __init__(self, input_dim, feature_dim, num_classes):
        super().__init__()
        # 特征提取器 f(.)
        self.encoder = nn.Linear(input_dim, feature_dim)
        # 分类器 h(.)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        # 归一化特征 (论文强调特征需要归一化)
        features = F.normalize(self.encoder(x), dim=1)
        # 预测 Logits
        logits = self.classifier(features)
        return features, logits

class DummyNGC_Dataset(Dataset):
    """
    模拟数据集：返回 (x_i, x_i_aug, y_i, index)
    注意：返回 index 是图方法的关键，用于将 DataLoader 中的样本对应回图节点
    """

    def __init__(self, num_samples=1000, dim=64, num_classes=10):
        self.data = torch.randn(num_samples, dim)
        # 模拟一些噪声标签
        self.targets = torch.randint(0, num_classes, (num_samples,))
        self.num_classes = num_classes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        # 模拟数据增强 (Augmentation): 加一点随机噪声
        img_aug = img + 0.1 * torch.randn_like(img)
        label = self.targets[idx]
        # 关键：必须返回 idx 以便在图中查找
        return img, img_aug, label, idx

# ==========================================
# 1. 工具函数：特征提取
# ==========================================
def extract_features(model, dataloader, device):
    """
    在每轮 Epoch 开始前，提取所有样本的特征和预测概率，用于构建图
    """
    model.eval()
    all_features = []
    all_probs = []
    all_indices = []

    with torch.no_grad():
        for img, _, _, idx in dataloader:
            img = img.to(device)
            feats, logits = model(img)
            probs = F.softmax(logits, dim=1)

            all_features.append(feats.cpu())
            all_probs.append(probs.cpu())
            all_indices.append(idx)

    # 拼接并按照 index 重新排序 (防止 DataLoader shuffle 导致顺序乱掉)
    all_features = torch.cat(all_features, dim=0)
    all_probs = torch.cat(all_probs, dim=0)
    all_indices = torch.cat(all_indices, dim=0)

    # 排序以确保 Graph 节点的顺序与 Dataset 索引 0...N 一致
    _, sort_idx = torch.sort(all_indices)
    return all_features[sort_idx], all_probs[sort_idx]

# ==========================================
# 2. 主训练循环
# ==========================================
def main():
    # --- 超参数设置 ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_SAMPLES = 500
    INPUT_DIM = 64
    FEAT_DIM = 32
    NUM_CLASSES = 5
    BATCH_SIZE = 64
    EPOCHS = 5
    WARMUP_EPOCHS = 1  # 通常先预热几轮，让特征有个雏形再构图

    # --- 初始化 ---
    # 1. 数据
    dataset = DummyNGC_Dataset(NUM_SAMPLES, INPUT_DIM, NUM_CLASSES)
    # Shuffle=True 用于训练，提取特征时通常单独创建一个 Shuffle=False 的 loader，这里为了简化直接处理排序
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. 模型与优化器
    model = SimpleBackbone(INPUT_DIM, FEAT_DIM, NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # 3. NGC 组件
    graph_manager = NGCGraphManager(k=10, alpha=0.5)
    ngc_loss_fn = NGCLoss(tau1=0.1, tau2=0.1)

    print(f"Start Training on {DEVICE}...")

    for epoch in range(EPOCHS):
        print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")

        # -------------------------------------------------
        # Phase 1: NGC 离线处理 (Graph Construction & Cleaning)
        # -------------------------------------------------
        # 在 Warmup 之后才启用 NGC，否则特征是随机的，构图无意义
        use_ngc = epoch >= WARMUP_EPOCHS

        if use_ngc:
            print(">> [NGC Phase] Extracting features and building graph...")
            # A. 提取全量特征
            feats_global, probs_global = extract_features(model, train_loader, DEVICE)
            # B. 构建 k-NN 图
            W = graph_manager.compute_knn_graph(feats_global)
            # C. 标签传播 (Label Correction)
            # 论文中通常会结合 clean set 的 one-hot 和其余样本的 temporal ensemble
            # 这里简化为直接使用当前预测
            Y_refined = graph_manager.label_propagation(W, probs_global)
            # D. 几何筛选 (Sample Selection)
            pseudo_labels = torch.argmax(Y_refined, dim=1)
            clean_mask_global = graph_manager.geometry_sample_selection(W, pseudo_labels)
            num_clean = clean_mask_global.sum().item()
            print(f">> [NGC Phase] Graph Cleaned. Found {num_clean}/{NUM_SAMPLES} clean samples.")
        else:
            print(">> [Warmup Phase] Standard training (skipping graph steps).")
            # Warmup 期间不进行筛选，或者认为所有样本都是 Clean/Noisy 视具体策略定
            # 这里为了代码能跑，假设没有修正
            Y_refined = torch.zeros(NUM_SAMPLES, NUM_CLASSES)  # 占位
            clean_mask_global = torch.zeros(NUM_SAMPLES, dtype=torch.bool)  # 占位
            pseudo_labels = torch.zeros(NUM_SAMPLES, dtype=torch.long)  # 占位

        # -------------------------------------------------
        # Phase 2: 在线训练 (Model Update)
        # -------------------------------------------------
        model.train()
        total_loss = 0

        for batch_idx, (imgs, imgs_aug, targets, indices) in enumerate(train_loader):
            imgs, imgs_aug = imgs.to(DEVICE), imgs_aug.to(DEVICE)
            # 注意：在 Warmup 阶段，targets 通常直接用原始含噪标签
            # 在 NGC 阶段，使用 refined targets
            # 前向传播
            z, logits = model(imgs)
            z_aug, _ = model(imgs_aug)

            # Loss 1: Cross Entropy
            if use_ngc:
                # 查表：获取当前 batch 对应的修正标签
                batch_targets = Y_refined[indices].to(DEVICE)
                # 软标签交叉熵: -sum(y_refined * log_softmax(pred))
                log_probs = F.log_softmax(logits, dim=1)
                loss_cls = -torch.sum(batch_targets * log_probs, dim=1).mean()
            else:
                # Warmup: 使用原始硬标签 (CrossEntropyLoss)
                loss_cls = F.cross_entropy(logits, targets.to(DEVICE))

            # Loss 2: Instance Contrastive (SimCLR)
            loss_inst = ngc_loss_fn.instance_contrastive_loss(z, z_aug)

            # Loss 3: Subgraph Contrastive (仅 NGC 阶段且有 Clean 样本时)
            loss_sub = torch.tensor(0.0).to(DEVICE)
            if use_ngc:
                batch_clean_mask = clean_mask_global[indices].to(DEVICE)
                batch_pseudo_y = pseudo_labels[indices].to(DEVICE)

                loss_sub = ngc_loss_fn.subgraph_contrastive_loss(
                    z, batch_pseudo_y, batch_clean_mask
                )

            # 总损失
            # 论文中通常会有权重系数 lambda，这里设为 1.0
            loss = loss_cls + loss_inst + loss_sub

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f">> [Train Phase] Avg Loss: {total_loss / len(train_loader):.4f}")

    print("\nTraining Finished!")


if __name__ == "__main__":
    main()