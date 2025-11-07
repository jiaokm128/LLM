## 项目简介

本项目旨在从零实现（From Scratch）Transformer模型，通过完整复现其核心结构与训练流程，深入理解自注意力机制（Self-Attention）在自然语言处理任务中的原理与作用。
项目以IWSLT2017 英–德翻译语料（EN–DE）为实验对象，使用PyTorch框架构建编码器–解码器结构（Encoder–Decoder Framework），并在小规模语料及 CPU 环境下完成机器翻译任务的训练与验证。

该实现严格遵循 Vaswani 等人在 “Attention Is All You Need”（NeurIPS 2017）中提出的模型结构，包括以下关键模块：
- **缩放点积注意力（Scaled Dot-Product Attention）**
- **多头注意力机制（Multi-Head Attention）**
- **位置前馈网络（Position-Wise Feed-Forward Network）**
- **残差连接与层归一化（Residual Connection + Layer Normalization）**
- **正弦位置编码（Sinusoidal Positional Encoding）**

此外，项目设计并实现了完整的掩码机制（Masking），包括填充掩码（Padding Mask）和自回归掩码（Subsequent Mask），以支持序列建模与解码。  
在实验部分，项目通过消融实验（Ablation Study）分析不同组件（如 LayerNorm、Dropout）对模型稳定性与收敛效果的影响，并对训练与验证损失进行了可视化展示。

本项目不仅是一次深度理解 Transformer 架构的实践，还为后续课程教学与研究提供了可复现的实验框架与工程模板。  
通过手动实现从输入编码到翻译预测的完整流程，研究者能够清晰掌握 Transformer 在序列建模中的信息流动与优化机制，为进一步探索如 BERT、GPT 等大型预训练模型奠定了理论与实现基础。
