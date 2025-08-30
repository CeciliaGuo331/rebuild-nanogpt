"""
Transformer 模型中的多层感知机 (Multi-Layer Perceptron, MLP) 实现。
包含两个线性层和一个激活函数（如 GELU），用于处理注意力层的输出。
"""

import torch.nn as nn


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
