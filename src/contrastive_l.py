import torch
import torch.nn as nn
import numpy as np
import time
from torch.autograd import Variable
class Aug_Module(nn.Module):
    def __init__(self, input_size):
        super(Aug_Module, self).__init__()
        self.fc_mu  = nn.Linear(input_size, input_size)
        self.fc_var = nn.Linear(input_size, input_size)

    def sampler(self, feature):
        mu = self.fc_mu(feature)
        log_var = self.fc_var(feature)

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        #new_feat = eps + std * mu
        new_feat = mu + std * eps
        kld_loss = - torch.mean(0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)
        return new_feat, kld_loss


class SNSCL(nn.Module):
    def __init__(self, network, config, queue_size=32, momentum=0.999, temp=0.07 ):

        super(SNSCL, self).__init__()
        self.queue_size = queue_size
        self.momentum = momentum
        self.class_num = config['num_classes']
        self.temp = temp
        # create the encoders
        self.encoder_q = network(input_dim = config['input_dim'], num_class=config['num_classes'],low_dim=config['low_dim'])
        self.encoder_k = network(input_dim = config['input_dim'], num_class=config['num_classes'],low_dim=config['low_dim'])

        # create the queue
        self.register_buffer("queue_list", torch.randn(config['low_dim'], queue_size * self.class_num))
        self.queue_list = nn.functional.normalize(self.queue_list, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(self.class_num, dtype=torch.long))
        self.register_buffer("prototypes", torch.zeros(config['num_classes'], config['low_dim']))
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, key_c, c, w_u=None):
        # gather keys before updating queue
        batch_size = key_c.shape[0]
        ptr = int(self.queue_ptr[c])
        real_ptr = ptr + c * self.queue_size
        # replace the keys at ptr (dequeue and enqueue)
        self.queue_list[:, real_ptr:real_ptr + batch_size] = key_c.T
        ptr = (ptr + batch_size) % self.queue_size  # move pointer
        # selectively update the queue
        if w_u is None:
            self.queue_ptr[c] = ptr
        else:
            if np.random.uniform(0,1) < w_u:
                self.queue_ptr[c] = ptr
            else:
                return

    def load_state_from_q(self):
        self.encoder_k.load_state_dict(self.encoder_q.state_dict())

    def forward(self, im_q,  labels,config, mode=None):
       # q_c, q_f = self.encoder_q(im_q)
        '''
        self.encoder_q(im_q):
            u = self.encoder(x)
            feat_ = u.view(u.size(0), -1)
            x_ = self.decoder(feat_)
            out = self.classifier(feat_)
            feat = F.relu(self.fc1(feat_))
            feat = self.fc2(feat)
            feat = self.l2norm(feat)
            return out,feat,feat_,x_
        '''
        #if mode=='warm_up':
        #   cls_out, q_c, q_f, x_de = self.encoder_q(im_q)
        #   return q_c, q_f, x_de,cls_out
        labels = labels.long()

        cls_out, q_c, q_f, x_de= self.encoder_q(im_q)
        q_c = nn.functional.normalize(q_c, dim=1)

##################################################################
        #if w_u is  None:
        if 1 :
            targets = labels
            features = q_c
            # compute protoypical logits
            prototypes = self.prototypes.clone().detach()  # prototypes为全置信样本，根据输入的样本种类共23行，每行为16维的向量。初始化为0
            logits_proto = torch.mm(q_c, prototypes.t()) / config['temperature']  # torch.mm计算矩阵乘积 temperature = 0.1,
            for feat, label in zip(features, targets):
                self.prototypes[label] = self.prototypes[label] * config['proto_m'] + (1 - config['proto_m']) * feat  # 更新动量原型
        else:
            logits_proto =None
##################################################################
        return  q_f,  logits_proto, x_de,cls_out


import torch
import torch.nn.functional as F


def subgraph_contrastive_loss(z, labels, clean_mask, tau1=0.1, tau2=0.1):
    """
    [修复版] 公式 (6): Subgraph-level Contrastive Loss
    增加了 L2 Normalization 和 数值稳定性处理
    """
    # --- [关键修复 1] ---
    # 必须先对特征进行 L2 归一化，将模长限制为 1
    # 这样点积的范围就在 [-1, 1] 之间，除以 0.1 后在 [-10, 10] 之间
    # torch.exp(10) ~= 22026，非常安全，不会溢出
    z = F.normalize(z, p=2, dim=1)

    # 边界检查
    if clean_mask.sum() == 0:
        return torch.tensor(0.0, device=z.device, requires_grad=True)

    # 计算相似度矩阵
    sim_mat = torch.matmul(z, z.T) / tau2

    # 1. Mask self-contrast (把自己屏蔽掉)
    mask_eye = torch.eye(z.shape[0], device=z.device).bool()
    # 使用 -1e9 代替 -inf，防止梯度出现 nan 的一种防御性编程 (虽非必须但推荐)
    sim_mat.masked_fill_(mask_eye, -1e9)

    # 2. 构建正样本集合 P(i) 的掩码
    # 条件 A: 伪标签相同
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    # 条件 B: 双方都是 Clean
    is_clean = clean_mask.float()
    clean_pair_mask = torch.matmul(is_clean.unsqueeze(1), is_clean.unsqueeze(0)) > 0.5

    # 最终正样本掩码
    positive_mask = label_mask & clean_pair_mask
    positive_mask.masked_fill_(mask_eye, False)

    # --- [关键修复 2] ---
    # 使用数值稳定的 LogSumExp 技巧计算分母的对数
    # Log(Sum(Exp(x))) = log_sum_exp_sim
    # 这样避免了显式计算 exp(x) 导致的溢出

    # 我们需要计算 log_prob = sim - log(sum(exp(sim_all_except_self)))
    # 因为 sim_mat 对角线已经被填为极小值 (-1e9)，exp(-1e9) 接近 0
    # 所以直接对整行做 logsumexp 即可代表 sum over A(i)

    log_denominator = torch.logsumexp(sim_mat, dim=1, keepdim=True)

    # log( exp(sim) / denominator ) = sim - log_denominator
    log_prob = sim_mat - log_denominator

    # 计算每个 anchor 的正样本数量
    cardinality = positive_mask.sum(dim=1)
    valid_anchors = cardinality > 0

    if valid_anchors.sum() == 0:
        return torch.tensor(0.0, device=z.device, requires_grad=True)

    # 只取正样本部分的 log_prob
    # sum_{p in P(i)} log_prob
    sum_log_prob = (log_prob * positive_mask.float()).sum(dim=1)

    # 除以 |P(i)|
    loss_per_sample = - sum_log_prob / (cardinality + 1e-8)

    # 平均 Loss
    final_loss = loss_per_sample[valid_anchors].mean()

    return final_loss

def subgraph_contrastive_loss_( z, labels, clean_mask,tau1=0.1, tau2=0.1):
        """
        公式 (6): Subgraph-level Contrastive Loss

        Args:
            z: (B, D) 特征
            labels: (B,) 当前的伪标签 (pseudo-labels)
            clean_mask: (B,) NGC 筛选出的干净样本掩码 (1=Clean, 0=Noisy)
        """
        # 根据公式，只有 g_p + g_i = 2 才能做正样本
        # 只有当样本 i 本身是 clean 时，它才有资格作为 anchor 计算 loss

        if clean_mask.sum() == 0:
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        # 计算相似度
        sim_mat = torch.matmul(z, z.T) / tau2

        # 1. Mask self-contrast
        mask_eye = torch.eye(z.shape[0], device=z.device).bool()
        sim_mat.masked_fill_(mask_eye, -float('inf'))

        # 2. 构建正样本集合 P(i) 的掩码
        # 条件 A: 伪标签相同 (y_p == y_i)
        label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)

        # 条件 B: 两个样本都是 clean (g_p == 1 AND g_i == 1)
        is_clean = clean_mask.float()
        clean_pair_mask = torch.matmul(is_clean.unsqueeze(1), is_clean.unsqueeze(0)) > 0.5  # (B, B)

        # 最终的正样本掩码 P(i)
        positive_mask = label_mask & clean_pair_mask
        positive_mask.masked_fill_(mask_eye, False)  # 排除自己

        # 计算分母 (包含所有负样本，即所有非自身的样本)
        # LogSumExp trick for numerical stability usually applied,
        # here using standard softmax form for clarity mapping to paper.
        exp_sim = torch.exp(sim_mat)
        # 分母 sum_{a in A(i)} exp(sim) -> sum over row (exclude self is tricky in log_softmax,
        # but standard InfoNCE usually includes all or excludes self. Paper implies A(i) = I \ {i})
        denominator = exp_sim.sum(dim=1)

        # 分子: exp(z_i * z_p)
        # 我们计算 log_prob = sim - log(denominator)
        log_prob = sim_mat - torch.log(denominator + 1e-8).unsqueeze(1)

        # 只取 P(i) 中的项求和
        # Formula: -1/|P(i)| * sum_{p in P(i)} log_prob

        # 计算每个 anchor 的 |P(i)|
        cardinality = positive_mask.sum(dim=1)

        # 避免除以 0 (如果一个 clean 样本没有其他同类 clean 样本)
        valid_anchors = cardinality > 0

        if valid_anchors.sum() == 0:
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        sum_log_prob = (log_prob * positive_mask.float()).sum(dim=1)
        loss_per_sample = - sum_log_prob / (cardinality + 1e-8)

        # 只有 clean 且有正样本对的 anchor 参与平均
        final_loss = loss_per_sample[valid_anchors].mean()

        return final_loss

