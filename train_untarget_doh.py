import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from gcxyuan.LNL_gcxyuan import Data_Process, wave_tran_4,Data_Process_MTA
from  NGC import NGCGraphManager,visualize_class_evolution, NGCLogger,visualize_tsne_snapshots,visualize_global_metrics,visualize_global_tsne_snapshots,visualize_global_tsne_snapshots_merge
from NGC import TemporalEnsembleManager,NGCLoss
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import LabelEncoder,StandardScaler
import torch.nn.functional as F
from gcxyuan.Network import DeepResNet, DeepResNet_
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.cluster import KMeans
from datetime import datetime
import os
from src.contrastive_l import SNSCL,subgraph_contrastive_loss
import time
import logging
import torch
import torch.nn as nn
from torch.autograd import Variable
import random
from tqdm import tqdm  # 引入进度条库
# ====== 添加 CNN 模型定义 ======
# 配置日志记录
def setup_logger(log_dir='log', log_file='MAT_cnn_RES_sym_RoSeq.log'):
    """设置日志记录器"""
    # 创建log目录
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_path = os.path.join(log_dir, log_file)
    # 配置logger
    logger = logging.getLogger('MAT_CNN_Logger')
    logger.setLevel(logging.DEBUG)
    # 清除已有的handler，避免重复记录
    logger.handlers = []
    # 文件处理器
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    # 格式化
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

# 计算准确率的辅助函数
def calculate_accuracy(model, data_loader, device,config=None):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for (data, target, _,) in data_loader:
            data, target = data.to(device).float(), target.to(device).squeeze(1).long()
            #_, _, _, output = model(data, target, config, mode="label")
            output, _, feat_, _ = model.encoder_q(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100. * correct / total
def acc_k(y_true, y_pred, num_cluster):
        y_true = y_true.astype(np.int64)
        y_pred = y_pred.astype(np.int64)
        assert y_pred.size == y_true.size
        w = np.zeros((num_cluster, num_cluster))
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1
        ind = linear_sum_assignment(w.max() - w)
        accuracy = 0.0
        for i in ind[0]:
            accuracy = accuracy + w[i, ind[1][i]]
        return accuracy / y_pred.size

def Kmeans_model_evaluation(model, train_dataloader, val_dataloader,epoch=None, logger=None, config=None,device=None):  # 训练集和测试集公用同一个KMEANS

        train_datasize = config['train_size']
        val_datasize = config['val_size']
        train_datas = np.zeros([train_datasize, 2])  # config['embedding_size']
        val_datas = np.zeros([val_datasize, 2])  # config['embedding_size']
        val_label_true = np.zeros(val_datasize)
        train_label_observed = np.zeros(train_datasize)
        is_label_noise = np.zeros(train_datasize)
        ii = 0
        for i, (x, target, indexes) in enumerate(val_dataloader):
            data, target = x.to(device).float(), target.to(device).squeeze(1).long()
            cls_out, _, feat_, _ = model.encoder_q(data)
            #u = feat_.cpu()
            u = cls_out.cpu()
            val_datas[ii * config['batch_size']:(ii + 1) * config['batch_size'], :] = u.data.numpy()
            val_label_true[ii * config['batch_size']:(ii + 1) * config['batch_size']] = target.cpu().numpy().reshape(
                (1, -1))
            ii = ii + 1
        K=1
        if K==1:
            ii = 0
            for i, (x, target, indexes, isnoise, true_label) in enumerate(train_dataloader):
                #x = x.reshape(config['batch_size'], 1, -1)
                #x = Variable(x).cuda().float()
                data, target = x.to(device).float(), target.to(device).squeeze(1).long()
                cls_out, _, feat_, _ = model.encoder_q(data)
                #u = feat_.cpu()
                u = cls_out.cpu()
                train_datas[ii * config['batch_size']:(ii + 1) * config['batch_size'], :] = u.data.numpy()
                train_label_observed[
                ii * config['batch_size']:(ii + 1) * config['batch_size']] = target.cpu().numpy().reshape(
                    (1, -1))
                is_label_noise[ii * config['batch_size']:(ii + 1) * config['batch_size']] = isnoise.cpu().numpy().reshape(
                    (1, -1))
                ii = ii + 1
            kmeans = KMeans(n_clusters=config['num_classes'], random_state=0).fit(train_datas)
            centers = kmeans.cluster_centers_
            #train_label_pred = kmeans.labels_
            val_label_pred = kmeans.predict(val_datas)
            val_ACC = acc_k(val_label_true, val_label_pred, config['num_classes'])
            print('K-means val acc:', val_ACC)
            logger.info(f"Epoch: {epoch} | K-means  Val Acc: {val_ACC:.4f}")
            return None, val_ACC, centers
        #kmeans = KMeans(n_clusters=config['num_classes'], random_state=0).fit(train_datas)
        #  gmm = GaussianMixture(n_components=config['num_classes']).fit(val_datas)
        model = AgglomerativeClustering(n_clusters=config['num_classes'])
        centers2 = None
        train_ACC = None
        val_label_pred3 = model.fit_predict(val_datas)
        val_ACC = acc_k(val_label_true, val_label_pred3, config['num_classes'])
        print('val acc:', val_ACC)
        logger.info(f"Epoch: {epoch} | Val Acc: {val_ACC:.4f}")
        return train_ACC, val_ACC, centers2

def clusterloss(config, u, rho=1.0, reduction='none'):
    kmeans = KMeans(n_clusters=config['num_classes'], random_state=0).fit(u.cpu().detach())
    labels = kmeans.labels_
    unique_labels = np.unique(labels)
    if len(unique_labels) >= 2:
        try:
            loss = silhouette_score(u.cpu().detach(), labels)
        except Exception as e:
            print(f"Error calculating cluster loss: {e}")
            loss = 0.0  # 或者选择其他默认值
    else:
        loss = 0.0
    return loss

def train_model(model, train_loader, val_loader, test_loader, device, logger, num_epochs=50, learning_rate=0.001,
                model_save_dir='checkpoints', noise_r='0.0', config=None,noise_pattern='asym'):
    # 创建模型保存目录
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_losses = []
    val_losses = []
    val_accuracies = []
    test_accuracies = []
    # 跟踪最佳准确率
    best_test_acc = 0.0
    best_val_acc = 0.0
    best_model_path = None
    patience_counter = 0
    patience = 20  # 早停耐心值
    logger.info("=" * 120)
    logger.info("Starting training...")
    logger.info(f"Model checkpoint will be saved to: {model_save_dir}")
    logger.info("=" * 120)
    logger.info(
        f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<10} {'Val Loss':<12} {'Val Acc':<10} {'Test Acc':<10} {'LR':<10} {'Time':<10} {'Best?':<8}")
    logger.info("=" * 120)
    print("=" * 110)
    print(
        f"{'Epoch':<6} {'Train Loss':<10} {'Train Acc':<10} {'Val Loss':<10} {'Val Acc':<10} {'Test Acc':<10} {'LR':<10} {'Time':<10} {'Best?':<8}")
    print("=" * 110)
    warm_up_epochs = 2
    num_train_samples =  config['train_size']
    num_classes = config['num_classes']
    ema_manager = TemporalEnsembleManager(num_train_samples, num_classes, alpha=0.6)

    ngc_logger = NGCLogger()
    #ngc_loss_fn = NGCLoss(tau1=0.1, tau2=0.1)
    graph_manager = NGCGraphManager(k=10, alpha=0.5)
    target_class_for_vis = None  # 我们将在后面自动选择一个最有趣的类
    for epoch in range(num_epochs):
        start_time = time.time()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]', leave=False)
        # 容器初始化
        all_targrts = []
        all_t_labels = []
        all_features = []
        all_probs = []
        all_indices = []
        # --- 训练循环 (数据收集) ---
        if epoch < warm_up_epochs:
            for batch_idx, (data, target, idx2, _, t_labels) in enumerate(train_bar):
                data, target, t_labels = data.to(device).float(), target.to(device).squeeze(1).long(), t_labels.squeeze(
                    1).long()
                output, _, feat_, _ = model.encoder_q(data)
                # 收集数据 (CPU)
                all_features.append(feat_.cpu())
                probs = F.softmax(output, dim=1)
                #############12月2修改##########
                ema_manager.update(probs, idx2)  # <--- 关键更新


                all_probs.append(probs.cpu())
                all_indices.append(idx2)
                all_targrts.append(target.cpu())
                all_t_labels.append(t_labels.cpu())

                optimizer.zero_grad()
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                train_bar.set_postfix(loss=loss.item())
        else:
            for batch_idx, (data, target, idx2, _, t_labels) in enumerate(train_bar):
                data, target, t_labels = data.to(device).float(), target.to(device).squeeze(1).long(), t_labels.squeeze(
                    1).long()
                q_f, logits_proto, x_de, cls_out = model(data, target, config, mode="label")
                #cls_out, _, q_f, _ = model.encoder_q(data)
                # 收集数据 (补全这部分以支持 NGC)
                all_features.append(q_f.detach().cpu())  # 假设 q_f 是特征
                probs = F.softmax(cls_out, dim=1)  # 或者 cls_out
                ##########12月2修改##################
                ema_manager.update(probs, idx2)  # <--- 关键更新
                all_probs.append(probs.detach().cpu())
                all_indices.append(idx2)  # 确保 dataloader 返回了 idx2
                all_targrts.append(target.cpu())
                all_t_labels.append(t_labels.cpu())
                # 查表：获取当前 batch 对应的修正标签
                batch_targets = Y_refined[idx2].to(DEVICE)
                # 软标签交叉熵: -sum(y_refined * log_softmax(pred))
                log_probs = F.log_softmax(cls_out, dim=1)
                batch_clean_mask = clean_mask_global[idx2].to(DEVICE)
                batch_pseudo_y = pseudo_labels[idx2].to(DEVICE)
                loss_sub = subgraph_contrastive_loss( q_f, batch_pseudo_y, batch_clean_mask,tau1=0.1, tau2=0.1)
                loss_cls_refined = -torch.sum(batch_targets * log_probs, dim=1).mean()
                loss_cls_label = criterion(cls_out, target)
                loss_clus = torch.Tensor([clusterloss(config, q_f)]).cuda()
                loss_proto = criterion(logits_proto, target)
                #loss = loss_cls_label + loss_cls_refined+loss_clus + loss_proto+loss_sub
                loss = loss_cls_label + 0.2*loss_cls_refined + loss_clus   + loss_proto+ loss_sub
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, predicted = torch.max(cls_out.data, 1)
                train_total += target.size(0)
                train_correct += (predicted == target).sum().item()
                train_bar.set_postfix(loss=loss.item())
        # --- 数据整合与排序 ---
        all_features = torch.cat(all_features, dim=0)
        all_probs = torch.cat(all_probs, dim=0)
        all_indices = torch.cat(all_indices, dim=0)
        all_targrts = torch.cat(all_targrts, dim=0)
        all_t_labels = torch.cat(all_t_labels, dim=0)
        _, sort_idx = torch.sort(all_indices)
        # 按索引排序后的全量数据
        feats_global = all_features[sort_idx]
        #probs_global = all_probs[sort_idx]
        raw_probs_global = all_probs[sort_idx] # 改个名，区分 EMA
        targets_global = all_targrts[sort_idx]
        t_labels_global = all_t_labels[sort_idx]
        # --- [新增 3] 获取排序后的 Temporal Ensemble 平滑预测 ---
        # 这里的 probs_ema 是全量数据的平滑概率，顺序对应 dataset 索引 0...N
        # 因为 ema_manager 内部是按索引存的，所以直接取出来就是排好序的
        probs_ema_global = ema_manager.get_smoothed_probs()
        # --- [修改点 2] 首次初始化 Logger 的静态数据 ---
        if not ngc_logger.initialized:
            ngc_logger.initialize(t_labels_global, targets_global)
            # 自动选择一个“最脏”的类别作为后续观察对象 (Target Class)
            # 计算每个真实类别的噪声比例
            classes = np.unique(t_labels_global.numpy())
            noise_ratios = []
            for c in classes:
                # 属于该类 但 标签不对 的样本数
                n_noise = ((t_labels_global.numpy() == c) & (targets_global.numpy() != c)).sum()
                noise_ratios.append(n_noise)
            target_class_for_vis = classes[np.argmax(noise_ratios)]
            print(
                f">> [Logger] Auto-selected True Class {target_class_for_vis} for evolution analysis (Highest initial noise).")
        # Validation phase (保持不变)
        model.eval()
        val_bar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Val]', leave=False)
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for (data, target, idx) in val_bar:
                data, target = data.to(device).float(), target.to(device).squeeze(1).long()
                output, _, feat_, _ = model.encoder_q(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        end_time = time.time()
        epoch_duration = end_time - start_time
        time_str = f"{epoch_duration:.1f}s"
        train_acc = 100. * train_correct / train_total if train_total > 0 else 0
        val_acc = 100. * val_correct / val_total if val_total > 0 else 0
        test_acc = val_acc  # Placeholder
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(val_acc)
        test_accuracies.append(test_acc)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        # 保存最佳模型 (保持不变)
        is_best = False
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_val_acc = val_acc
            is_best = True
            patience_counter = 0
            best_model_path = os.path.join(model_save_dir, f'best_res_model_{noise_pattern}_{noise_r}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': test_acc,
                'val_accuracy': val_acc,
                'train_accuracy': train_acc,
            }, best_model_path)
            logger.info(f"★ Best model saved: {best_model_path} (Test Acc: {test_acc:.2f}%)")
        else:
            patience_counter += 1
        # =======================================================
        # NGC Graph Operations & Analysis
        # =======================================================
        # B. 构建 k-NN 图
        W = graph_manager.compute_knn_graph(feats_global)
        # C. 标签传播
        #Y_refined = graph_manager.label_propagation(W, probs_global)
        Y_refined = graph_manager.label_propagation(W, probs_ema_global)
        Y_refined_raw = graph_manager.label_propagation(W, raw_probs_global)
        pseudo_labels = torch.argmax(Y_refined, dim=1)  # Tensor on CPU
        pseudo_labels_raw = torch.argmax(Y_refined_raw, dim=1)  # Tensor on CPU
        clean_mask_global = graph_manager.geometry_sample_selection(W, pseudo_labels)
        num_clean = clean_mask_global.sum().item()



        # E. 统计分析
        # 无论是否是 warm-up，只要计算了传播结果就记录，方便观察 warm-up 期间图质量的变化
        ngc_logger.log_epoch(epoch + 1, pseudo_labels)
        # 对比对象 1: 传播后的标签 vs 传播前的输入 (现在是 EMA)
        pre_prop_labels = torch.argmax(probs_ema_global, dim=1)  # <--- 这里也换成 EMA 的硬标签
        # 对比对象 2: 传播后的标签 vs 原始 Raw Prob (看看 EMA+Graph 到底改了多少)
        raw_model_labels = torch.argmax(raw_probs_global, dim=1)
        original_targets = targets_global
        true_labels = t_labels_global
        diff_graph = (pseudo_labels != pre_prop_labels).sum().item()
        #diff_graph_raw = (pseudo_labels_raw != pre_prop_labels).sum().item()
        NUM_SAMPLES = pseudo_labels.shape[0]

        rate_graph = (diff_graph / NUM_SAMPLES) * 100
        diff_noise = (pseudo_labels != true_labels).sum().item()
        rate_noise = (diff_noise / NUM_SAMPLES) * 100
        diff_noise2 = (pre_prop_labels != true_labels).sum().item()
        rate_noise2 = (diff_noise2 / NUM_SAMPLES) * 100
        diff_noise3 = (raw_model_labels != true_labels).sum().item()
        rate_noise3 = (diff_noise3 / NUM_SAMPLES) * 100
        diff_noise4 = (pseudo_labels_raw!= true_labels).sum().item()
        rate_noise4 = (diff_noise4 / NUM_SAMPLES) * 100
        print(f">> [NGC Phase] Graph Cleaned. Found {num_clean}/{NUM_SAMPLES} clean samples.")
        logger.info(
            f"Analysis Epoch {epoch + 1}: GraphChanged={rate_graph:.2f}%, RefinedErr={rate_noise:.2f}%, ModelErr={rate_noise2:.2f}%,ModelErr2={rate_noise3:.2f}%, RefinedErr2={rate_noise4:.2f}%")
        # =======================================================
        # --- [修改点 4] 定期调用可视化分析 ---
        # =======================================================
        # 例如：每 5 轮画一次演变图，保存到 model_save_dir 下的 plots 文件夹
        is_milestone = ((epoch + 1) % 99 == 0) or ((epoch + 1) == num_epochs)
        if (epoch + 1) % 99 == 0 :
            plot_dir = os.path.join(model_save_dir, 'plots_evolution')
            if target_class_for_vis is not None:
                # 1. 只有堆叠图和折线图 (快)
                visualize_class_evolution(
                    logger=ngc_logger,
                    target_class=target_class_for_vis,
                    save_dir=plot_dir,
                    epoch_idx=epoch + 1
                )
                # 2. [新增] t-SNE 快照 (慢，仅在里程碑时调用)
                if is_milestone:
                    visualize_tsne_snapshots(
                        features_global=feats_global,  # 使用当前这一轮的特征作为“固定画布”
                        logger=ngc_logger,
                        target_class=target_class_for_vis,
                        save_dir=plot_dir,
                        current_epoch=epoch + 1,
                        max_samples=18000  # 限制采样数，防止太慢
                    )
            if  is_milestone:
                plot_dir = os.path.join(model_save_dir, 'plots_global_evolution')
                # 1. [Fast] 全局指标图 (堆叠 + 折线)
                # 这很快，可以经常画
                visualize_global_metrics(
                    logger=ngc_logger,
                    save_dir=plot_dir,
                    epoch_idx=epoch + 1
                )
                # 2. [Slow] 全局 t-SNE 快照 (含 Epoch 0)
                # 仅在里程碑时调用，且使用采样 (max_samples=3000)
                visualize_global_tsne_snapshots(
                    features_global=feats_global,  # 使用当前特征作为画布
                    logger=ngc_logger,
                    save_dir=plot_dir,
                    current_epoch=epoch + 1,
                    max_samples=18000  # 控制复杂度
                )
                visualize_global_tsne_snapshots_merge(
                    features_global=feats_global,  # 使用当前特征作为画布
                    logger=ngc_logger,
                    save_dir=plot_dir,
                    current_epoch=epoch + 1,
                    max_samples=18000  # 控制复杂度
                )
            #exit()
        # =======================================================
        best_mark = "★ BEST" if is_best else ""
        log_message = f"{epoch + 1:<8} {train_losses[-1]:<12.4f} {train_acc:<10.2f} {val_losses[-1]:<12.4f} {val_acc:<10.2f} {test_acc:<10.2f} {current_lr:<10.6f} {time_str:<10} {best_mark:<8}"
        logger.info(log_message)
        print(
            f"{epoch + 1:<6} {train_losses[-1]:<10.4f} {train_acc:<10.2f} {val_losses[-1]:<10.4f} {val_acc:<10.2f} {test_acc:<10.2f} {current_lr:<10.6f} {time_str:<10} {best_mark:<8}")

        if (epoch + 1) % 5 == 0:
            logger.info("-" * 120)
            print("-" * 110)
            # 你的 Kmeans 评估函数
            train_ACC, val_ACC, centers = Kmeans_model_evaluation(model=model, train_dataloader=train_loader,
                                                                  val_dataloader=val_loader, epoch=epoch,
                                                                  logger=logger, config=config, device=device)
        if patience_counter >= patience:
            logger.info(f"Early stopping triggered.")
            break

    logger.info("=" * 120)
    logger.info("Training completed!")
    logger.info(f"Best Test Accuracy: {best_test_acc:.2f}% (Epoch {test_accuracies.index(best_test_acc) + 1})")
    logger.info(f"Best model saved at: {best_model_path}")
    logger.info("=" * 120)
    print("=" * 110)
    print("Training completed!")
    print(f"Best Test Accuracy: {best_test_acc:.2f}% (Epoch {test_accuracies.index(best_test_acc) + 1})")
    print(f"Best model saved at: {best_model_path}")
    print("=" * 110)

    # 加载最佳模型
    if best_model_path and os.path.exists(best_model_path):
        logger.info(f"Loading best model from {best_model_path}...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Best model loaded successfully!")
    return model, train_losses, val_losses, val_accuracies, test_accuracies


def setup_result_logger(log_file):
    # 创建一个名为 'result_logger' 的专用日志记录器
    logger = logging.getLogger('result_logger')
    logger.setLevel(logging.INFO)

    # 防止重复添加 handler
    if not logger.handlers:
        # mode='a' 表示追加模式，这样循环训练不同 noise_r 时不会覆盖之前的记录
        handler = logging.FileHandler(log_file, mode='a')
        # 设置格式，包含时间方便回溯
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # 防止日志向上层传播（避免打印到控制台或混入主日志）
    logger.propagate = False
    return logger

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    # 设置日志记录器
    noise_pattern='SYM'
    dataset='DoHBrW-2020'
    logger = setup_logger('log', f'MAT_res_cnn_{noise_pattern}_{dataset}123.log')
    # 【新增】2. 设置结果汇总日志（文件名自定义，例如 Final_Summary.log）
    result_logger = setup_result_logger(f'log/MAT_res_cnn_{noise_pattern}_{dataset}_Final_Summary.log')
    logger.info("=" * 100)
    logger.info(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 100)

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    print(f"Using device: {device}")

    # 设置随机种子
    #torch.manual_seed(42)
    #np.random.seed(42)
    #noise_list=['0.1','0.2','0.3','0.4','0.5']
    noise_list = ['0.1']
    n_repeats = 5  # 定义重复次数
    for noise_r in noise_list:
        # 用于存储这5次训练中每一次的最佳准确率
        run_best_accs = []

        logger.info(f"\n{'=' * 40} Start Noise Ratio: {noise_r} {'=' * 40}")
        # === 开始 5 次重复训练 ===
        for run_idx in range(n_repeats):
            # 1. 动态设置种子：保证每次初始参数和数据采样略有不同（或者固定数据采样仅改变模型初始化）
            # 这里设为 42 + run_idx，即 42, 43, 44, 45, 46
            current_seed = 42 + run_idx
            set_seed(current_seed)

            config = dict(algorithm='MEn2SLe',
                          dataset='MEn2SLe',
                          data=f"./dataset/DoHBrw-2020/DoHBrw-2020_Label-{noise_pattern}" + noise_r + "-noise.csv",
                          savedir='./results',
                          noise_pattern=noise_pattern,
                          noise_label=f'Label-{noise_pattern}' + noise_r + '-noise',
                          percent=0.7,
                          batch_size=64,
                          num_workers=1,
                          epochs=100,
                          adjust_lr=1,
                          learning_rate=1e-2,
                          embedding_size=128,
                          moco_queue=8192,
                          moco_m=0.999,
                          temperature=0.1,
                          alpha=0.5,
                          pseudo_th=0.8,
                          proto_m=0.999,
                          lr=0.05,
                          cos=False,
                          schedule=[40, 80],
                          w_proto=1,
                          w_inst=1,
                          print_freq=300,
                          ##以下存储部分全局变量
                          num_class=2,  # 分类数量，记得要改，非常重要
                          low_dim=32,
                          train_size=0,
                          val_size=0,
                          input_dim=117,
                          )
            # 加载数据

            data = pd.read_csv(config['data'])
            #data = data.sample(n=35000).reset_index(drop=True)

            class_le = LabelEncoder()
            data['Label'] = class_le.fit_transform(data['Label'])
            data[config['noise_label']] = class_le.fit_transform(data[config['noise_label']])
            logging.info('noise label: %s' % config['noise_label'])
            noise_data = data[config['noise_label']].to_numpy()
            data = data.drop([config['noise_label']], axis=1)
            #data = data.sample(frac=config['percent'], random_state=40)
            #df_train = data.sample(frac=config['percent'], random_state=40)  # 划分训练集和验证集,random_state = 15（通过该参数可以定训练集和数据集）
            df_train = data.sample(frac=config['percent'], random_state=current_seed)

            df_val = data[~data.index.isin(df_train.index)]  # 从总数据中去除train中的70%
            df_train_noise_label = noise_data[df_train.index]
            df_train = df_train.reset_index(drop=True)
            df_val = df_val.reset_index(drop=True)
            train_dataset = Data_Process_MTA(data=df_train,
                                             train=True,
                                             transform=None,
                                             noise_type=config['noise_pattern'],
                                             mode='warmup',
                                             df_train_noise_label=df_train_noise_label
                                             )
            val_dataset = Data_Process_MTA(data=df_val,
                                           train=False,
                                           transform=None,
                                           noise_type=config['noise_pattern'],
                                           )
            train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                        batch_size=config['batch_size'],
                                                        drop_last=False,
                                                        shuffle=True)
            val_loader = torch.utils.data.DataLoader(dataset= val_dataset,
                                                        batch_size=config['batch_size'],
                                                        drop_last=False,
                                                        shuffle=True)
            config['train_size'] = len(train_dataset)
            config['val_size'] = len(val_dataset)
            config['num_classes'] = len(np.unique(data['Label']))
            config['input_dim'] = train_dataset.train_data.shape[1]

            # 创建模型
            num_classes = len(class_le.classes_)

            model = SNSCL(network=DeepResNet_, config=config, queue_size=32, momentum=0.999).cuda()
            model = model.to(device)
            model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"Model created with {num_classes} output classes")
            logger.info(f"Model parameters: {model_params}")
            print(f"Model created with {num_classes} output classes")
            print(f"Model parameters: {model_params}")
            # 训练模型（返回最佳模型）
            model, train_losses, val_losses, val_accuracies, test_accuracies = train_model(
                model,  train_loader , val_loader , val_loader , device, logger,
                num_epochs=config['epochs'], model_save_dir='checkpoints',noise_r=noise_r,config=config,noise_pattern=noise_pattern)
            # 5. 获取本次运行的最佳准确率
            best_acc_this_run = max(val_accuracies)
            run_best_accs.append(best_acc_this_run)

            # ================== 【新增/修改】 核心逻辑开始 ==================
            # 1. 数据处理：获取前5名
            epoch_acc_pairs = list(enumerate(val_accuracies, 1))
            # 按准确率降序排序
            sorted_pairs = sorted(epoch_acc_pairs, key=lambda x: x[1], reverse=True)
            top_5 = sorted_pairs[:5]
            # 2. 格式化输出信息
            header_msg = f"Dataset: {config['dataset']} | Noise Ratio: {noise_r} | Noise Type: {config['noise_pattern']}"
            # 3. 记录到【主日志】（详细日志文件）
            logger.info("-" * 50)
            logger.info(f"[Summary] {header_msg}")
            for rank, (epoch, acc) in enumerate(top_5, 1):
                logger.info(f"Rank {rank}: Epoch {epoch} | Val Accuracy: {acc:.4f}")
            logger.info("-" * 50)
            # 4. 记录到【结果汇总日志】（新的 .log 文件）
            result_logger.info("=" * 30)
            result_logger.info(header_msg)
            for rank, (epoch, acc) in enumerate(top_5, 1):
                result_logger.info(f"Rank {rank}: Epoch {epoch} | Val Acc: {acc:.4f}")
            result_logger.info("=" * 30 + "\n")  # 加个换行符分隔不同noise_r
            print(f"Results for Noise {noise_r} saved to Final_Summary.log")
        # === 5次循环结束，计算统计数据 ===

        mean_acc = np.mean(run_best_accs)
        std_acc = np.std(run_best_accs)
        # 格式化输出字符串
        summary_str = (f"Noise Ratio: {noise_r} | "
                       f"Runs: {n_repeats} | "
                       f"Mean Acc: {mean_acc:.4f} | "
                       f"Std Dev: {std_acc:.4f} | "
                       f"Details: {[round(x, 4) for x in run_best_accs]}")

        # 打印到控制台
        print(f"\n[FINAL RESULT] {summary_str}\n")
        # 记录到结果汇总日志 (.log 文件)
        result_logger.info(summary_str)
        result_logger.info(run_best_accs)
if __name__ == "__main__":
    main()
