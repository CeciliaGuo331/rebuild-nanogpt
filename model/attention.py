"""
Transformer 模型中的因果自注意力 (Causal Self-Attention) 机制实现。
包含 `CausalSelfAttention` 类，处理查询、键、值投影，计算注意力分数，
并应用因果遮罩（通过 `is_causal=True` 或手动遮罩）。
"""
