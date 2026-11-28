from functools import cache
import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
def proj_kv(mha: nn.MultiheadAttention, x: torch.Tensor):
    """
    给定一个 MultiheadAttention 层 (mha) 和待投影的隐层向量 x
    返回：
        k_proj(x), v_proj(x)   # 形状都与 x 相同
    兼容 PyTorch 1.x ~ 2.3 所有版本
    """
    # 情况 1：PyTorch ≤ 2.2 仍带有 in_proj_k / in_proj_v
    if hasattr(mha, "in_proj_k"):
        return mha.in_proj_k(x), mha.in_proj_v(x)

    # 情况 2：PyTorch 2.3+ 把 k_proj / v_proj 拆成独立 Linear
    if hasattr(mha, "k_proj"):                # 2.3 及以上
        return mha.k_proj(x), mha.v_proj(x)

    # 情况 3：极早期版本，只暴露 in_proj_weight / bias
    W, b = mha.in_proj_weight, mha.in_proj_bias   # (3d,d), (3d,)
    d = mha.embed_dim
    k = F.linear(x, W[d:2*d], b[d:2*d] if b is not None else None)
    v = F.linear(x, W[2*d:],  b[2*d:] if b is not None else None)
    return k, v

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup, max_iters):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_iters))
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor


class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, dropout: float, max_len_hint: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer('pe', torch.empty(1, 0, d_model), persistent=False)
        self.pe: Tensor
        self.expand(max_len_hint)

    def expand(self, max_len: int):
        d_model = self.pe.size(2)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        self.pe = torch.zeros(1, max_len, d_model, device=self.pe.device)
        self.pe[0, :, 0::2] = torch.sin(position * div_term)
        self.pe[0, :, 1::2] = torch.cos(position * div_term)

    def forward(self, x: Tensor, start: int = 0) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
            start: int, start index of x in the sequence
        """
        if start + x.size(1) > self.pe.size(1):
            self.expand(start + x.size(1))
        x = x + self.pe[:, start : start + x.size(1)]
        return self.dropout(x)


class RoPEPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len_hint: int = 200):
        """
        RoPE 位置编码，接口与 PositionalEncoding 类似。
        Args:
            d_model: embedding 维度（必须为偶数）
            dropout: dropout 概率
            max_len_hint: 预设的最大序列长度，用于预计算位置编码
        """
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model 必须为偶数以适应 RoPE")
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self.max_len_hint = max_len_hint
        # 存储旋转编码需要的 cos 与 sin 部分，形状为 [1, max_len, d_model//2]
        self.register_buffer('cospe', torch.empty(1, 0, d_model // 2), persistent=False)
        self.register_buffer('sinpe', torch.empty(1, 0, d_model // 2), persistent=False)
        self.expand(max_len_hint)

    def expand(self, max_len: int):
        """
        预计算位置 [0, max_len) 对应的旋转编码角度。
        """
        half = self.d_model // 2
        device = self.cospe.device
        # 生成位置索引：[max_len, 1]
        position = torch.arange(max_len, device=device).unsqueeze(1).float()
        # 根据常见 RoPE 实现，使用分母为 half 计算逆频率
        inv_freq = 1.0 / (10000 ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
        # 计算角度 theta，形状为 [max_len, half]
        theta = position * inv_freq
        # 预计算 cos 与 sin，形状为 [1, max_len, half]
        self.cospe = torch.cos(theta).unsqueeze(0)
        self.sinpe = torch.sin(theta).unsqueeze(0)

    def forward(self, x: Tensor, start: int = 0) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
            start: int, 序列在全局中的起始位置
        返回:
            经过 RoPE 位置编码处理后的张量，形状同 x
        """
        batch_size, seq_len, _ = x.size()
        if start + seq_len > self.cospe.size(1):
            self.expand(start + seq_len)
        half = self.d_model // 2
        # 取出对应位置的 cos 与 sin，形状为 [1, seq_len, half]
        cos_slice = self.cospe[:, start:start+seq_len, :]
        sin_slice = self.sinpe[:, start:start+seq_len, :]
        # 将输入拆分为两部分
        x1 = x[..., :half]
        x2 = x[..., half:]
        # 旋转操作：按照 RoPE 的公式进行变换
        x_rotated_first = x1 * cos_slice - x2 * sin_slice
        x_rotated_second = x1 * sin_slice + x2 * cos_slice
        x_rotated = torch.cat([x_rotated_first, x_rotated_second], dim=-1)
        return self.dropout(x_rotated)

class BlockPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_block_len: int = 500, max_blocks: int = 50):
        """
        Args:
            d_model: embedding 的维度
            dropout: dropout 概率
            max_block_len: 每个 block 内最大的 token 数量（用于生成内部位置编码）
            max_blocks: 预设最大的 block 数（用于生成 block 编码）
        """
        super().__init__()
        self.d_model = d_model
        self.max_block_len = max_block_len
        self.max_blocks = max_blocks
        self.dropout = nn.Dropout(p=dropout)

        # 生成 block 内的位置编码（shape: [1, max_block_len, d_model]）
        self.register_buffer('within_pe', self._get_within_pe(max_block_len, d_model), persistent=False)
        # 生成不同 block 的固定编码（shape: [max_blocks, d_model]）
        self.register_buffer('block_pe', self._get_block_pe(max_blocks, d_model), persistent=False)

    def _get_within_pe(self, max_len: int, d_model: int) -> torch.Tensor:
        """构造与 Transformer 类似的 sinusoidal 编码"""
        position = torch.arange(max_len).unsqueeze(1).float()  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe  # shape: [1, max_len, d_model]

    def _get_block_pe(self, max_blocks: int, d_model: int) -> torch.Tensor:
        """
        构造互相正交的 block 编码矩阵
        如果 max_blocks <= d_model，则直接取单位矩阵的前 max_blocks 行；
        否则生成一个随机矩阵，并用 QR 分解得到正交矩阵。
        """
        if max_blocks <= d_model:
            block_pe = torch.eye(d_model)[:max_blocks, :]
        else:
            temp = torch.randn(max_blocks, d_model)
            q, _ = torch.qr(temp)
            block_pe = q
        return block_pe  # shape: [max_blocks, d_model]

    def compute_block_and_within_positions(self, token_ids: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        """
        根据 token_ids (shape: [batch_size, seq_len]) 计算每个 token 对应的 block index 和 block 内的位置索引。
        新规则：只有 token 96 的下一个位置被视为新 block 的开始，即 96 属于当前 block。

        例如，对于序列:
          96, 1, 2, 3, 5, 96, 3, 2, 5, 6, 96
        划分结果为：
          block_indices: [1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
          within_positions: [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        """
        batch_size, seq_len = token_ids.shape
        device = token_ids.device

        # ---------------------------
        # 计算新的 block 起始位置：
        # 规则：序列第一个 token 总是 block 起始；
        # 对于其他 token，如果前一个 token 为 96，则视为新 block 起始。
        # ---------------------------
        new_block_starts = torch.zeros_like(token_ids, dtype=torch.long)
        new_block_starts[:, 0] = 1  # 序列开始总是新 block 起始
        new_block_starts[:, 1:] = (token_ids[:, :-1] == 96).long()
        # 计算 block_indices，直接对 new_block_starts 进行累加
        block_indices = new_block_starts.cumsum(dim=1)

        # ---------------------------
        # 计算每个 token 在所在 block 内的位置索引
        # ---------------------------
        indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        # 在新 block 起始位置 candidate 取当前位置，否则为 -1
        candidate = torch.where(new_block_starts.bool(), indices, torch.full_like(indices, -1))
        candidate[:, 0] = 0  # 确保第一位置视为 block 起始
        # 利用 cummax 找到每个 token 最靠近左侧的新 block 起始位置
        boundaries, _ = torch.cummax(candidate, dim=1)
        within_positions = indices - boundaries

        return block_indices, within_positions

    def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]，输入的 embedding
            token_ids: Tensor, shape [batch_size, seq_len]，用于确定 block 划分的 token id 序列
        返回:
            加入了 block 和内部位置编码后的结果
        """
        block_indices, within_positions = self.compute_block_and_within_positions(token_ids)
        batch_size, seq_len, _ = x.size()

        if within_positions.max().item() >= self.max_block_len:
            # 找出对应 within_positions 超出范围的 token_ids
            problematic_token_ids = token_ids[within_positions >= self.max_block_len]
            raise ValueError(
                f"block 内最大位置 {within_positions.max().item()} 超过预设的 {self.max_block_len}. 对应的 token ids: {problematic_token_ids.tolist()}")
        if block_indices.max().item() >= self.max_blocks:
            problematic_token_ids = token_ids[block_indices >= self.max_blocks]
            raise ValueError(
                f"block 数 {block_indices.max().item() + 1} 超过预设的 {self.max_blocks}. 对应的 token ids: {problematic_token_ids.tolist()}")

        # 注意：先去掉 within_pe 多余的第一个维度，确保索引结果形状正确
        within_encoding = self.within_pe.squeeze(0)[within_positions]  # shape: [batch_size, seq_len, d_model]
        block_encoding = self.block_pe[block_indices]  # shape: [batch_size, seq_len, d_model]
        pe = within_encoding + block_encoding
        x = x + pe
        return self.dropout(x)

    def forward_with_segment_and_pos_info(self, x: torch.Tensor, segment_id: torch.Tensor,
                                          pos_id: torch.Tensor) -> torch.Tensor:
        """
        扩展方法：直接使用给定的段级位置和段内位置对输入 x 进行位置编码。

        Args:
            x: Tensor, shape [batch_size, 1, d_model]，输入的 embedding
            segment_id: Tensor, shape [batch_size]，每个样本对应的 block (segment) 索引
            pos_id: Tensor, shape [batch_size]，每个样本对应的 block 内位置索引
        Returns:
            加入了位置编码后的 x
        """
        # 检查提供的 pos_id 和 segment_id 是否在有效范围内
        if pos_id.max().item() >= self.max_block_len:
            raise ValueError(f"提供的 pos_id 最大值 {pos_id.max().item()} 超过预设的 {self.max_block_len}")
        if segment_id.max().item() >= self.max_blocks:
            raise ValueError(f"提供的 segment_id 最大值 {segment_id.max().item()} 超过预设的 {self.max_blocks}")

        # 获取对应位置编码：within_pe 的维度为 [1, max_block_len, d_model]，squeeze 后索引得到 [batch_size, d_model]
        within_encoding = self.within_pe.squeeze(0)[pos_id]  # shape: [batch_size, d_model]
        block_encoding = self.block_pe[segment_id]  # shape: [batch_size, d_model]
        pe = within_encoding + block_encoding  # shape: [batch_size, d_model]

        # 扩展到序列长度为1
        pe = pe.unsqueeze(1)  # shape: [batch_size, 1, d_model]
        x = x + pe
        return self.dropout(x)

# class BlockPositionalEncoding(nn.Module):
#     def __init__(self, d_model: int, dropout: float, max_block_len: int = 500, max_blocks: int = 50):
#         """
#         Args:
#             d_model: embedding 的维度
#             dropout: dropout 概率
#             max_block_len: 每个 block 内最大的 token 数量（用于生成内部位置编码）
#             max_blocks: 预设最大的 block 数（用于生成 block 编码）
#         """
#         super().__init__()
#         self.d_model = d_model
#         self.max_block_len = max_block_len
#         self.max_blocks = max_blocks
#         self.dropout = nn.Dropout(p=dropout)
#
#         # 生成 block 内的位置编码（shape: [1, max_block_len, d_model]）
#         self.register_buffer('within_pe', self._get_within_pe(max_block_len, d_model))
#         # 生成不同 block 的固定编码（shape: [max_blocks, d_model]）
#         self.register_buffer('block_pe', self._get_block_pe(max_blocks, d_model))
#
#         # 新增：融合线性层，用于将拼接后的 2*d_model 降至 d_model
#         self.fusion = nn.Linear(2 * d_model, d_model)
#
#     def _get_within_pe(self, max_len: int, d_model: int) -> torch.Tensor:
#         """构造与 Transformer 类似的 sinusoidal 编码"""
#         position = torch.arange(max_len).unsqueeze(1).float()  # [max_len, 1]
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe = torch.zeros(1, max_len, d_model)
#         pe[0, :, 0::2] = torch.sin(position * div_term)
#         pe[0, :, 1::2] = torch.cos(position * div_term)
#         return pe  # shape: [1, max_len, d_model]
#
#     def _get_block_pe(self, max_blocks: int, d_model: int) -> torch.Tensor:
#         """
#         构造互相正交的 block 编码矩阵
#         如果 max_blocks <= d_model，则直接取单位矩阵的前 max_blocks 行；
#         否则生成一个随机矩阵，并用 QR 分解得到正交矩阵。
#         """
#         if max_blocks <= d_model:
#             block_pe = torch.eye(d_model)[:max_blocks, :]
#         else:
#             temp = torch.randn(max_blocks, d_model)
#             q, _ = torch.qr(temp)
#             block_pe = q
#         return block_pe  # shape: [max_blocks, d_model]
#
#     def compute_block_and_within_positions(self, token_ids: torch.Tensor) -> (torch.Tensor, torch.Tensor):
#         """
#         根据 token_ids (shape: [batch_size, seq_len]) 计算每个 token 对应的 block index 和 block 内的位置索引。
#         新规则：只有 token 96 的下一个位置被视为新 block 的开始，即 96 属于当前 block。
#
#         例如，对于序列:
#           96, 1, 2, 3, 5, 96, 3, 2, 5, 6, 96
#         划分结果为：
#           block_indices: [1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
#           within_positions: [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
#         """
#         batch_size, seq_len = token_ids.shape
#         device = token_ids.device
#
#         # ---------------------------
#         # 计算新的 block 起始位置：
#         # 规则：序列第一个 token 总是 block 起始；
#         # 对于其他 token，如果前一个 token 为 96，则视为新 block 起始。
#         # ---------------------------
#         new_block_starts = torch.zeros_like(token_ids, dtype=torch.long)
#         new_block_starts[:, 0] = 1  # 序列开始总是新 block 起始
#         new_block_starts[:, 1:] = (token_ids[:, :-1] == 96).long()
#         # 计算 block_indices，直接对 new_block_starts 进行累加
#         block_indices = new_block_starts.cumsum(dim=1)
#
#         # ---------------------------
#         # 计算每个 token 在所在 block 内的位置索引
#         # ---------------------------
#         indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
#         # 在新 block 起始位置 candidate 取当前位置，否则为 -1
#         candidate = torch.where(new_block_starts.bool(), indices, torch.full_like(indices, -1))
#         candidate[:, 0] = 0  # 确保第一位置视为 block 起始
#         # 利用 cummax 找到每个 token 最靠近左侧的新 block 起始位置
#         boundaries, _ = torch.cummax(candidate, dim=1)
#         within_positions = indices - boundaries
#
#         return block_indices, within_positions
#
#     def forward(self, x: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             x: Tensor, shape [batch_size, seq_len, d_model]，输入的 embedding
#             token_ids: Tensor, shape [batch_size, seq_len]，用于确定 block 划分的 token id 序列
#         返回:
#             加入了 block 和内部位置编码后的结果
#         """
#         block_indices, within_positions = self.compute_block_and_within_positions(token_ids)
#         batch_size, seq_len, _ = x.size()
#
#         if within_positions.max().item() >= self.max_block_len:
#             problematic_token_ids = token_ids[within_positions >= self.max_block_len]
#             raise ValueError(
#                 f"block 内最大位置 {within_positions.max().item()} 超过预设的 {self.max_block_len}. 对应的 token ids: {problematic_token_ids.tolist()}")
#         if block_indices.max().item() >= self.max_blocks:
#             problematic_token_ids = token_ids[block_indices >= self.max_blocks]
#             raise ValueError(
#                 f"block 数 {block_indices.max().item() + 1} 超过预设的 {self.max_blocks}. 对应的 token ids: {problematic_token_ids.tolist()}")
#
#         # 先获取对应的 within 编码和 block 编码
#         within_encoding = self.within_pe.squeeze(0)[within_positions]  # shape: [batch_size, seq_len, d_model]
#         block_encoding = self.block_pe[block_indices]  # shape: [batch_size, seq_len, d_model]
#
#         # 拼接后通过线性层进行融合
#         pe = torch.cat([within_encoding, block_encoding], dim=-1)  # [batch_size, seq_len, 2*d_model]
#         pe = self.fusion(pe)  # 融合后恢复到 [batch_size, seq_len, d_model]
#
#         x = x + pe
#         return self.dropout(x)


# class BlockPositionalEncoding(nn.Module):
#     def __init__(self, d_model: int, dropout: float, max_block_len: int = 50, max_blocks: int = 50):
#         """
#         Args:
#             d_model: embedding的维度
#             dropout: dropout概率
#             max_block_len: 每个block内最大的token数量（用于生成内部位置编码）
#             max_blocks: 预设最大的block数（用于生成block编码）
#         """
#         super().__init__()
#         self.d_model = d_model
#         self.max_block_len = max_block_len
#         self.max_blocks = max_blocks
#         self.dropout = nn.Dropout(p=dropout)
#
#         # 生成block内的位置编码（shape: [1, max_block_len, d_model]）
#         self.register_buffer('within_pe', self._get_within_pe(max_block_len, d_model))
#         # 生成不同block的固定编码（shape: [max_blocks, d_model]）
#         self.register_buffer('block_pe', self._get_block_pe(max_blocks, d_model))
#
#     def _get_within_pe(self, max_len: int, d_model: int) -> Tensor:
#         """构造与Transformer类似的sinusoidal编码"""
#         position = torch.arange(max_len).unsqueeze(1).float()  # [max_len, 1]
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe = torch.zeros(1, max_len, d_model)
#         pe[0, :, 0::2] = torch.sin(position * div_term)
#         pe[0, :, 1::2] = torch.cos(position * div_term)
#         return pe  # shape: [1, max_len, d_model]
#
#     def _get_block_pe(self, max_blocks: int, d_model: int) -> Tensor:
#         """
#         构造互相正交的block编码矩阵
#         如果max_blocks <= d_model，则直接取单位矩阵的前max_blocks行；
#         否则生成一个随机矩阵，并用QR分解得到正交矩阵。
#         """
#         if max_blocks <= d_model:
#             block_pe = torch.eye(d_model)[:max_blocks, :]
#         else:
#             temp = torch.randn(max_blocks, d_model)
#             q, _ = torch.qr(temp)
#             block_pe = q
#         return block_pe  # shape: [max_blocks, d_model]
#
#     def compute_block_and_within_positions(self, token_ids: Tensor) -> (Tensor, Tensor):
#         """
#         根据 token_ids (shape: [batch_size, seq_len]) 计算每个 token 对应的 block index 和 block 内的位置索引。
#         新规则：只有 token 96 的下一个位置被视为新 block 的开始，即 96 属于当前 block。
#
#         例如，对于序列:
#           96, 1, 2, 3, 5, 96, 3, 2, 5, 6, 96
#         划分结果为：
#           block_indices: [1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
#           within_positions: [0, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
#         """
#         batch_size, seq_len = token_ids.shape
#         device = token_ids.device
#
#         # ---------------------------
#         # 计算新的 block 起始位置：
#         # 规则：序列第一个 token 总是 block 起始；
#         # 对于其他 token，如果前一个 token 为 96，则视为新 block 起始。
#         # ---------------------------
#         new_block_starts = torch.zeros_like(token_ids, dtype=torch.long)
#         new_block_starts[:, 0] = 1  # 序列开始总是新 block 起始
#         new_block_starts[:, 1:] = (token_ids[:, :-1] == 96).long()
#         # 计算 block_indices，直接对 new_block_starts 进行累加
#         block_indices = new_block_starts.cumsum(dim=1)
#
#         # ---------------------------
#         # 计算每个 token 在所在 block 内的位置索引
#         # ---------------------------
#         indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
#         # 在新 block 起始位置 candidate 取当前位置，否则为 -1
#         candidate = torch.where(new_block_starts.bool(), indices, torch.full_like(indices, -1))
#         candidate[:, 0] = 0  # 确保第一位置视为 block 起始
#         # 利用 cummax 找到每个 token 最靠近左侧的新 block 起始位置
#         boundaries, _ = torch.cummax(candidate, dim=1)
#         within_positions = indices - boundaries
#
#         return block_indices, within_positions
#
#     def forward(self, x: Tensor, token_ids: Tensor) -> Tensor:
#         """
#         Args:
#             x: Tensor, shape [batch_size, seq_len, d_model]，输入的embedding
#             token_ids: Tensor, shape [batch_size, seq_len]，用于确定block划分的token id序列
#         返回:
#             加入了block和内部位置编码后的结果
#         """
#         block_indices, within_positions = self.compute_block_and_within_positions(token_ids)
#         batch_size, seq_len, _ = x.size()
#
#         if within_positions.max().item() >= self.max_block_len:
#             raise ValueError(f"block内最大位置 {within_positions.max().item()} 超过预设的 {self.max_block_len}")
#         if block_indices.max().item() >= self.max_blocks:
#             raise ValueError(f"block数 {block_indices.max().item() + 1} 超过预设的 {self.max_blocks}")
#
#         # 注意：先去掉within_pe多余的第一个维度，确保索引结果形状正确
#         within_encoding = self.within_pe.squeeze(0)[within_positions]  # shape: [batch_size, seq_len, d_model]
#         block_encoding = self.block_pe[block_indices]  # shape: [batch_size, seq_len, d_model]
#         pe = within_encoding + block_encoding
#         x = x + pe
#         return self.dropout(x)

class BlockPositionalEncodingRandomBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_block_len: int = 200, max_blocks: int = 20):
        """
        Args:
            d_model: embedding的维度
            dropout: dropout概率
            max_block_len: 每个block内最大的token数量（用于生成内部位置编码）
            max_blocks: 预设最大的block数（用于控制随机抽取的范围，必须 <= 20）
        """
        super().__init__()
        self.d_model = d_model
        self.max_block_len = max_block_len
        self.max_blocks = max_blocks
        self.dropout = nn.Dropout(p=dropout)

        # 生成block内的位置编码（形状: [1, max_block_len, d_model]）
        self.register_buffer('within_pe', self._get_within_pe(max_block_len, d_model))
        # 旧的 block_pe 不再使用
        # self.register_buffer('block_pe', self._get_block_pe(max_blocks, d_model))

    def _get_within_pe(self, max_len: int, d_model: int) -> Tensor:
        """构造与Transformer类似的sinusoidal编码"""
        position = torch.arange(max_len).unsqueeze(1).float()  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe  # shape: [1, max_len, d_model]

    def _get_block_pe(self, max_blocks: int, d_model: int) -> Tensor:
        """
        构造互相正交的block编码矩阵（旧版，不再使用）
        """
        if max_blocks <= d_model:
            block_pe = torch.eye(d_model)[:max_blocks, :]
        else:
            temp = torch.randn(max_blocks, d_model)
            q, _ = torch.qr(temp)
            block_pe = q
        return block_pe  # shape: [max_blocks, d_model]

    def compute_block_and_within_positions(self, token_ids: Tensor) -> (Tensor, Tensor):
        """
        根据token_ids（shape: [batch_size, seq_len]）计算每个token对应的block index和block内的位置索引。
        规则：
         - 序列开始视为第一个block。
         - 当遇到token_id==96时，认为该token为一个block的开始（即新block的第0个token）。
           例如，序列 [5, 96, 10, 7, 96, 3] 的结果为：
             block_indices: [0, 1, 1, 1, 2, 2]
             within_positions: [0, 0, 1, 2, 0, 1]
        采用矢量化实现，避免逐条Python循环。
        """
        batch_size, seq_len = token_ids.shape
        device = token_ids.device

        # ---------------------------
        # 计算block索引：使用exclusive cumsum
        # ---------------------------
        mask = (token_ids == 96)  # shape: [batch_size, seq_len]
        mask_int = mask.long()
        cumsum = mask_int.cumsum(dim=1)
        # 构造exclusive累积和：在每行最前面补0，再将cumsum向右平移一位
        exclusive = torch.cat([torch.zeros(batch_size, 1, device=device, dtype=mask_int.dtype),
                                cumsum[:, :-1]], dim=1)
        # 对于token==96的位置，加1，使得该token归入新block
        block_indices = exclusive + mask_int  # shape: [batch_size, seq_len]

        # ---------------------------
        # 计算每个token在所在block中的位置索引
        # ---------------------------
        indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        candidate = torch.where(mask, indices, torch.full_like(indices, -1))
        candidate[:, 0] = 0
        boundaries, _ = torch.cummax(candidate, dim=1)
        within_positions = indices - boundaries

        return block_indices, within_positions

    def forward(self, x: Tensor, token_ids: Tensor) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]，输入的embedding
            token_ids: Tensor, shape [batch_size, seq_len]，用于确定block划分的token id序列
        返回:
            加入了block和内部位置编码后的结果
        """
        block_indices, within_positions = self.compute_block_and_within_positions(token_ids)
        batch_size, seq_len, _ = x.size()
        device = token_ids.device

        if within_positions.max().item() >= self.max_block_len:
            raise ValueError(f"block内最大位置 {within_positions.max().item()} 超过预设的 {self.max_block_len}")
        if block_indices.max().item() >= self.max_blocks:
            raise ValueError(f"block数 {block_indices.max().item() + 1} 超过预设的 {self.max_blocks}")

        # 取出block内部的位置编码
        within_encoding = self.within_pe.squeeze(0)[within_positions]  # shape: [batch_size, seq_len, d_model]

        # ---------------------------
        # 新的 block 编码：随机从 within_pe 的前20个位置编码里抽取一个，
        # 并保证每个样本中不重复，即每个样本构造一个 [max_blocks] 的随机排列
        # ---------------------------
        assert self.max_blocks <= 20, "max_blocks 必须 <= 20 以保证随机索引不重复"
        rand_lookup_list = []
        for i in range(batch_size):
            # 对每个样本随机排列0~19，并取前 max_blocks 个作为该样本的随机查找表
            rand_lookup_list.append(torch.randperm(20, device=device)[:self.max_blocks].unsqueeze(0))
        rand_lookup = torch.cat(rand_lookup_list, dim=0)  # shape: [batch_size, max_blocks]

        # 根据每个 token 的 block_indices 从查找表中获得随机索引（形状: [batch_size, seq_len]）
        block_rand_idx = rand_lookup.gather(1, block_indices)
        # 使用这些随机索引从 within_pe 的前20个位置中选取对应的编码
        block_encoding = self.within_pe.squeeze(0)[block_rand_idx]  # shape: [batch_size, seq_len, d_model]

        # 合并 block 内部编码和随机抽取的 block 编码
        pe = within_encoding + block_encoding
        x = x + pe
        return self.dropout(x)




class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(1, max_len, d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.pe)

    def forward(self, x: Tensor, start: int = 0) -> Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
            start: int, start index of x in the sequence
        """
        if start + x.size(1) > self.pe.size(1):
            raise RuntimeError(f"sequence length ({start + x.size(1)}) too long for {self.__class__.__name__} whose max_len is {self.pe.size(1)}")
        x = x + self.pe[:, start : start + x.size(1)]
        return self.dropout(x)


class ExtendedTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def forward_last(self, x: Tensor, mask: Tensor | None, state: Tensor):
        assert not self.norm_first
        x = self.norm1(x + self._sa_block_last_char(x, mask, state))
        x = self.norm2(x + self._ff_block(x))
        return x

    # self-attention block
    def _sa_block_last_char(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        state: Tensor
    ) -> Tensor:
        x = self.self_attn(x, state, state,
                           attn_mask=attn_mask,
                           key_padding_mask=None,
                           need_weights=False)[0]
        return self.dropout1(x)

    def forward_last_v2(self, x: Tensor, mask: Tensor | None, kv_cache: tuple[Tensor, Tensor], cur_pos: int):
        assert not self.norm_first
        x = self.norm1(x + self._sa_block_last_char_v2(x, mask, kv_cache, cur_pos))
        x = self.norm2(x + self._ff_block(x))
        return x

    # self-attention block
    def _sa_block_last_char_v2(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        kv_cache: tuple[Tensor, Tensor],
        cur_pos: int,
    ) -> Tensor:
        """forward function for self-attention block with kv-cache

        Args:
            x: shape [batch_size, seq_len, d_model]
            attn_mask: [seq_len, src_seq_len]
            kv_cache: tuple of two tensors, each of shape [batch_size, max_seq_len, d_model]
            cur_pos: the position of the first token of `x`
        """
        bsz, tgt_len, embed_dim = x.size()
        num_heads = self.self_attn.num_heads
        head_dim = embed_dim // num_heads
        src_len = cur_pos + tgt_len

        # input projection
        w_q, w_k, w_v = self.self_attn.in_proj_weight.chunk(3)
        if self.self_attn.in_proj_bias is None:
            b_q = b_k = b_v = None
        else:
            b_q, b_k, b_v = self.self_attn.in_proj_bias.chunk(3)
        q = F.linear(x, w_q, b_q)
        k, v = kv_cache
        k[:, cur_pos : src_len] = F.linear(x, w_k, b_k)
        v[:, cur_pos : src_len] = F.linear(x, w_v, b_v)

        # attention
        # reshape q, k, v to adapt SDPA's input shape (bsz, num_heads, seq_len, head_dim)
        q = q.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
        k = k[:, :src_len].view(bsz, src_len, num_heads, head_dim).transpose(1, 2)
        v = v[:, :src_len].view(bsz, src_len, num_heads, head_dim).transpose(1, 2)
        if attn_mask is not None:
            attn_mask = attn_mask.view(1, 1, tgt_len, src_len)
        dropout_p = self.self_attn.dropout if self.training else 0.0
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p)

        # output projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
        attn_output = self.self_attn.out_proj(attn_output)
        return self.dropout1(attn_output)

    # self-attention block with attention weights output
    def _sa_block_with_attn(
        self,
        x: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        *,
        average_attn_weights=True
    ) -> tuple[Tensor, Tensor]:
        x, attn_map = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=average_attn_weights
        )
        return self.dropout1(x), attn_map


class ExtendedTransformerEncoder(nn.TransformerEncoder):
    def forward_last(self, x: Tensor, mask: Tensor | None, state: Tensor):
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, ExtendedTransformerEncoderLayer)
            state[i, :, -x.size(1):] = x
            x = layer.forward_last(x, mask, state[i])
        if self.norm is not None:
            x = self.norm(x)
        return x

    def forward_last_v2(self, x: Tensor, mask: Tensor | None, kv_cache: tuple[Tensor, Tensor], cur_pos: int):
        k, v = kv_cache
        mask = F._canonical_mask(
            mask=mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=k.dtype,
            check_other=False,
        )
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, ExtendedTransformerEncoderLayer)
            x = layer.forward_last_v2(x, mask, (k[i], v[i]), cur_pos)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def create_kv_cache(self, batch_size: int, max_seq_len: int, dtype: torch.dtype, device: torch.device):
        d_model = self.layers[0].self_attn.embed_dim
        cache = torch.zeros(len(self.layers), batch_size, max_seq_len, d_model, dtype=dtype, device=device)
        return cache, torch.zeros_like(cache)

    def get_attention_maps(self, x: Tensor, src_mask: Tensor | None = None, *, average_attn_weights=True):
        attention_maps = []
        for layer in self.layers:
            assert isinstance(layer, ExtendedTransformerEncoderLayer)
            assert layer.norm_first == False

            sa_x, attn_map = layer._sa_block_with_attn(
                x, src_mask, None, average_attn_weights=average_attn_weights)
            attention_maps.append(attn_map)
            x = layer.norm1(x + sa_x)
            del sa_x

            x = layer.norm2(x + layer._ff_block(x))

        return x, attention_maps


class ExtendedTransformerDecoderLayer(nn.TransformerDecoderLayer):
    def forward_last(self, x: Tensor, memory: Tensor, mask: Tensor | None, state: Tensor):
        assert not self.norm_first
        x = self.norm1(x + self._sa_block_last_char(x, mask, state))
        x = self.norm2(x + self._mha_block(x, memory, None, None))
        x = self.norm3(x + self._ff_block(x))
        return x

    # self-attention block
    def _sa_block_last_char(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        state: Tensor
    ) -> Tensor:
        x = self.self_attn(x, state, state,
                           attn_mask=attn_mask,
                           key_padding_mask=None,
                           need_weights=False)[0]
        return self.dropout1(x)

    def forward_last_v2(self, x, memory, mask, kv_cache, cur_pos,
                        mem_pad_mask=None):
        assert not self.norm_first
        x = self.norm1(x + self._sa_block_last_char_v2(x, mask, kv_cache, cur_pos))
        x = self.norm2(x + self._mha_block(x, memory, None, mem_pad_mask))
        x = self.norm3(x + self._ff_block(x))
        return x

    _sa_block_last_char_v2 = ExtendedTransformerEncoderLayer._sa_block_last_char_v2

    # self-attention block with attention weights output
    def _sa_block_with_attn(
        self,
        x: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        *,
        average_attn_weights=True
    ) -> tuple[Tensor, Tensor]:
        x, attn_map = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=average_attn_weights
        )
        return self.dropout1(x), attn_map

    # multihead attention block with attention weights output
    def _mha_block_with_attn(
        self,
        x: Tensor,
        mem: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        *,
        average_attn_weights=True
    ) -> tuple[Tensor, Tensor]:
        x, attn_map = self.multihead_attn(
            x, mem, mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=average_attn_weights
        )
        return self.dropout2(x), attn_map

    def _ff_block_with_neuron_value(self, x: Tensor) -> tuple[Tensor, Tensor]:
        neuron_value = self.activation(self.linear1(x))
        x = self.linear2(self.dropout(neuron_value))
        return self.dropout3(x), neuron_value


class ExtendedTransformerDecoder(nn.TransformerDecoder):
    def forward_last(self, x: Tensor, memory: Tensor, mask: Tensor | None, state: Tensor):
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, ExtendedTransformerDecoderLayer)
            state[i, :, -x.size(1):] = x
            x = layer.forward_last(x, memory, mask, state[i])
        if self.norm is not None:
            x = self.norm(x)
        return x

    def forward_last_v2(self, x: Tensor, memory: Tensor, mask: Tensor | None, kv_cache: tuple[Tensor, Tensor], cur_pos: int,
                    mem_pad_mask=None):
        k, v = kv_cache
        mask = F._canonical_mask(
            mask=mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=k.dtype,
            check_other=False,
        )
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, ExtendedTransformerDecoderLayer)
            x = layer.forward_last_v2(
                x, memory, mask, (k[i], v[i]), cur_pos,
                mem_pad_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x

    create_kv_cache = ExtendedTransformerEncoder.create_kv_cache

    def get_attention_maps(self, x: Tensor, memory: Tensor, tgt_mask: Tensor, *, average_attn_weights=True):
        self_attention_maps = []
        multi_head_attention_maps = []
        for layer in self.layers:
            assert isinstance(layer, ExtendedTransformerDecoderLayer)
            assert layer.norm_first == False

            sa_x, sa_attn_map = layer._sa_block_with_attn(
                x, tgt_mask, None, average_attn_weights=average_attn_weights)
            self_attention_maps.append(sa_attn_map)
            x = layer.norm1(x + sa_x)
            del sa_x

            mha_x, mha_attn_map = layer._mha_block_with_attn(
                x, memory, None, None, average_attn_weights=average_attn_weights)
            multi_head_attention_maps.append(mha_attn_map)
            x = layer.norm2(x + mha_x)
            del mha_x

            x = layer.norm3(x + layer._ff_block(x))

        return x, self_attention_maps, multi_head_attention_maps

    def get_ff_neuron_maps(self, x: Tensor, memory: Tensor, tgt_mask: Tensor, neuron_index: Tensor):
        neuron_maps = []
        for layer, layer_neuron_index in zip(self.layers, neuron_index):
            assert isinstance(layer, ExtendedTransformerDecoderLayer)
            assert layer.norm_first == False

            x = layer.norm1(x + layer._sa_block(x, tgt_mask, None))
            x = layer.norm2(x + layer._mha_block(x, memory, None, None))
            ff_x, neuron_value = layer._ff_block_with_neuron_value(x)
            neuron_maps.append(neuron_value[:, :, layer_neuron_index])
            x = layer.norm3(x + ff_x)
            del ff_x, neuron_value

        return x, neuron_maps

@cache
def gen_causal_mask(sz: int, device: torch.device):
    return torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)
