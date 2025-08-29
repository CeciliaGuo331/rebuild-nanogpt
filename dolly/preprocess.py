"""
Dolly 数据集的预处理脚本。
负责将原始 Dolly-15k 数据转换为模型可用的格式，
包括文本拼接、Tokenization、以及实现指令遵循微调中的数据遮罩（将指令部分标签设为 ignore_index）。
"""
