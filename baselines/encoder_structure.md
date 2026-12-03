# 地图编码与特征融合

## CNN

- 3 层卷积，输出通道依次为 32、64、64。
- 卷积核均为 3×3，步长 1，padding 1，每层使用 ReLU。
- 无池化、无下采样，padding 区域在每层卷积后置零。
- 卷积特征展平后，经全连接层与 ReLU 投影为 256 维地图特征。

## Transformer

- 2 层 Transformer Encoder，隐藏维度 128，4 个注意力头，FFN 中间维度 512。
- 使用 Pre-LayerNorm、GELU，dropout 为 0。
- 每个地图格点作为一个 token，线性映射到 128 维，加入固定二维 sin/cos 行列位置编码。
- 前置可学习的 CLS token，屏蔽 padding 格点，取 CLS 输出经全连接层与 ReLU 投影为 256 维地图特征。

## 特征融合与动作头

- CNN：256 维地图特征与状态、目标及 location／wall sensing 数值特征直接拼接，输入投影到 512 维后，经过 4 层 512 维 MLP body。
- CNN 的输入投影与每层 MLP body 均使用 `Linear → LayerNorm → Swish`。
- Transformer：状态与目标经两层 128 维 ReLU MLP，与 256 维地图特征拼接，再经一层 256 维 ReLU MLP 融合；已运行的该配置不含额外 sensing 输入。
- 策略动作头形式不变，使用单层全连接与 tanh，PointMaze 输出 2 维动作，AntMaze 输出 8 维动作。
