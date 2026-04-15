---
theme: seriph
background: https://images.unsplash.com/photo-1517694712202-14dd9538aa97?w=1920&q=80
title: GUI-G1：面向GUI智能体视觉定位的R1-Zero式训练解析
info: |
  论文分享：GUI-G1: Understanding R1-Zero-Like Training for Visual Grounding in GUI Agents
  Zhou et al., 2025
class: text-center
highlighter: shiki
drawings:
  persist: false
mdc: true
---

# GUI-G1

## 面向 GUI 智能体视觉定位的 R1-Zero 式训练解析

<div class="text-gray-300 mt-6 text-base">
Yuqi Zhou · Sunhao Dai · Shuai Wang · Kaiwen Zhou · Qinglin Jia · Jun Xu
</div>
<div class="text-gray-400 mt-2 text-sm">
人民大学高岭人工智能学院 &nbsp;·&nbsp; 华为诺亚方舟实验室 &nbsp;·&nbsp; arXiv 2505.15810 · 2025
</div>
<div class="mt-4 flex justify-center gap-6 text-sm">
  <a href="https://arxiv.org/abs/2505.15810" class="text-blue-400 hover:text-blue-300">arxiv.org/abs/2505.15810</a>
  <a href="https://github.com/Yuqi-Zhou/GUI-G1" class="text-blue-400 hover:text-blue-300">github.com/Yuqi-Zhou/GUI-G1</a>
</div>

<!--
开场：这篇论文探讨如何把 DeepSeek-R1-Zero 的训练范式迁移到 GUI 智能体的视觉定位任务，找出其中存在的问题并提出改进方案。
-->

---
layout: default
---

# 背景与动机

<div class="grid grid-cols-2 gap-8 mt-6">
<div>

**什么是 GUI 定位？**

给定截图 + 自然语言描述，模型需预测目标 UI 元素的**边界框**

```
输入：截图 + "打开名为 Vclass 的文档"
输出：{"bbox_2d": [x1, y1, x2, y2]}
```

**为什么重要？**

- 定位是 GUI 智能体与界面交互的**核心能力**
- 定位准确 → 后续点击/输入才能执行
- 是 GUI Agent 任务链的基础模块

</div>
<div>

**现有方法的局限**

| 方法 | 问题 |
|------|------|
| SFT 监督微调 | 需大规模高质量标注，成本高 |
| SFT 模型 | 对分布外场景泛化能力差 |

**R1-Zero 训练的优势**

- 无需 SFT 作为中间步骤
- 直接在基础模型上用 RL 训练
- 使用 **GRPO 算法** + 规则奖励函数
- 已在数学推理等任务上展示出强大能力

</div>
</div>

<!--
GUI 定位就是让模型在屏幕截图中找到目标元素。这是 GUI 智能体的核心能力，也是本论文聚焦的任务。
-->

---
layout: default
---

# R1-Zero 训练框架概览

<div class="flex justify-center mt-4">
  <img src="/img/figure_1.png" class="max-h-58 rounded shadow-lg" />
</div>

<div class="grid grid-cols-3 gap-4 mt-6 text-sm">
<div class="bg-blue-50 border-l-4 border-blue-400 p-3 rounded">

**① 输入设计**

提示模板决定模型是否生成推理链，影响输出质量

</div>
<div class="bg-teal-50 border-l-4 border-teal-400 p-3 rounded">

**② 输出评估**

奖励函数 $f_{hit}$、$f_{iou}$、$f_{box}$ 衡量定位质量

</div>
<div class="bg-orange-50 border-l-4 border-orange-400 p-3 rounded">

**③ 策略更新**

GRPO 目标函数中存在长度偏差与难度偏差

</div>
</div>

<div class="mt-4 text-sm text-gray-500 text-center">
本文对三个组件逐一分析，每个都发现了关键问题
</div>

<!--
图1 展示了完整的 R1-Zero 训练框架。三个核心组件分别对应三个问题，也对应三个解决方案。
-->

---
layout: default
---

# GRPO 算法回顾

<div class="grid grid-cols-2 gap-8 mt-4">
<div>

**训练流程**

1. 模板引导输入格式
2. 旧策略采样 $N$ 个候选输出 $\{o_1, ..., o_N\}$
3. 规则奖励函数打分 $\{r_1, ..., r_N\}$
4. 计算相对优势 $A_i$
5. 最小化裁剪目标函数更新策略

$$A_i = \frac{r_i - \text{mean}(\{r_j\})}{\text{std}(\{r_j\})}$$

</div>
<div>

**GRPO 目标函数**

$$\mathcal{J}_{\text{GRPO}} = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\left[\rho_{i,t}\hat{A}_{i,t},\ \text{clip}(\rho_{i,t}, 1\pm\epsilon)\hat{A}_{i,t}\right]$$

其中 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}$

**注意** $\frac{1}{|o_i|}$ 这一项会引入**长度偏差**（后续分析）

</div>
</div>

<!--
GRPO 是 DeepSeekMath 提出的算法，通过组内相对奖励来稳定训练。但在 GUI 定位任务中，其目标函数存在两个系统性偏差。
-->

---
layout: default
---

# 问题一：推理链越长，定位越差

<div class="grid grid-cols-2 gap-6 mt-4">
<div>

**实验发现**

<img src="/img/figure_2.png" class="max-h-52 rounded shadow mb =10" />

- **左图**：输出 token 数越多，文本类目标定位准确率持续下降
- **右图**：低文字比例组（蓝色）始终优于高文字比例组（灰色）

</div>
<div>

**核心结论**

> **定位依赖图像 token，而非文字推理**

GUI 定位是视觉识别任务，类比《思考，快与慢》：
- 识别 UI 元素 = **系统1**（快速、直觉）
- 数学推理 = **系统2**（慢速、深思）

**解决方案：Fast Thinking Template**

```
User: Grounding instruction: {question}
Please output bbox in JSON format.
Assistant: {"bbox_2d": [x1,y1,x2,y2]}
```

去掉 `<think>` 标签，鼓励直接输出答案

</div>
</div>

<!--
这是最反直觉的发现——R1 的核心是推理链，但在定位任务中反而有害。原因是视觉定位依赖图像特征，文字 token 过多会稀释图像注意力。
-->

---
layout: default
---

# 问题二：奖励函数导致"奖励黑客"

<div class="grid grid-cols-2 gap-5 mt-2 text-sm">
<div>

**三种奖励函数的完整定义**

设预测框中心 $(x_p, y_p) = \left(\frac{\hat{x}_1+\hat{x}_2}{2},\ \frac{\hat{y}_1+\hat{y}_2}{2}\right)$

| 奖励 | 公式 | 含义 |
|------|------|------|
| $R_{\text{Hit}}$ | $\mathbf{1}\bigl[(x_p,y_p)\in B_{gt}\bigr]$ | 预测框**中心点**是否落在真值框内，0/1 离散奖励 |
| $R_{\text{IoU}}$ | $\text{IoU}(B_{pred},\ B_{gt})$ | 预测框与真值框的**交并比**，衡量面积重叠程度，连续值 $[0,1]$ |
| $R_{\text{Box}}$ | $\frac{1}{4}(x_{p1}+x_{p2}+y_{p1}+y_{p2})$ | 四条边与真值的**归一化偏差倒数均值**，惩罚尺寸失配 |

其中 $x_{p1} = \dfrac{1}{1 - \dfrac{|\hat{x}_1 - x_1|}{\text{W}}}$，其余三项类似（分别对应四条边）

</div>
<div>

**单独优化导致相反方向的 Hacking**

<img src="/img/figure_3.png" class="w-full rounded shadow" />

<img src="/img/figure_4.png" class="w-full rounded shadow" mb-6/>


- $R_{\text{Hit}}$：只要中心点命中即可 → 倾向预测**更小的框**（Acc ↑，IoU ↓）
- $R_{\text{IoU}}$：面积越大重叠越高 → 倾向预测**更大的框**（IoU ↑，Acc ↓）
- **联合方案**：$R = R_{\text{Hit}} + 0.25\, R_{\text{IoU}} + 0.125\, R_{\text{Box}}$

</div>
</div>

<!--
R_Box 的分母用减号而非加号：偏差越大分母越小趋近于0，倒数趋向无穷，起到强惩罚作用。三个奖励各司其职：Hit 保准确，IoU 保重叠，Box 控尺寸。
-->

---
layout: default
---

# 问题三：GRPO 存在两种偏差

<div class="grid grid-cols-2 gap-8 mt-3 text-[12.5px]">
<div>

**偏差一：长度偏差（Length Bias）**

GRPO 目标对每个 token 的梯度除以回答总长度 $|o_i|$：

$$\text{每token梯度} \propto \frac{\hat{A}_{i,t}}{|o_i|}$$

| 场景 | $\hat{A}$ 符号 | $\|o_i\|$ | 每token梯度 | 结果 |
|------|------|------|------|------|
| 错误的**短**回答 | 负 | 小 | **绝对值大** | 被强力惩罚 → 反而学会拉长错误回答 |
| 正确的**长**回答 | 正 | 大 | **绝对值小** | 奖励信号弱 → 正确行为强化不足 |

> 直觉：短错误受到的"惩罚/token"比长正确受到的"奖励/token"更强，模型学会用**拉长**来稀释惩罚

**修复**：将 $|o_i|$ 替换为常数 $\text{Max\_Tokens}$

</div>
<div>

**偏差二：难度偏差（Difficulty Bias）**

GRPO 用**组内方差**归一化奖励：若一组样本全对或全错，方差=0，梯度消失

| 样本类型 | 现象 | 后果 |
|----------|------|------|
| 简单样本（目标框大）| 8个输出全答对，$\text{std}=0$ | **无梯度，模型学不到东西** |
| 难样本（目标框小）| 部分对部分错，有方差 | 有梯度但权重与简单样本相同 |

**修复**：引入难度权重 $w_q$（框越小=越难=权重越大）

$$\mathcal{J}_{\text{new}} = w_q \cdot \mathcal{J}_{\text{GRPO}}$$

$$w_q = 0.5 + \frac{\frac{1}{\lambda_q} - \min_i(\frac{1}{\lambda_i})}{\max_i(\frac{1}{\lambda_i}) - \min_i(\frac{1}{\lambda_i})}$$

其中 $\lambda$ 为目标框**相对尺寸**（框越小 → 难度越高 → $w_q$ 越大）

</div>
</div>

<!--
长度偏差的核心：GRPO 用长度归一化会让短错误答案每个token受到更强的负梯度，模型"学会"把错误答案说得更长来稀释惩罚。难度偏差的核心：简单题全对导致组内方差为0，梯度消失，模型从简单样本学不到东西。
-->

---
layout: default
---

# GUI-G1 完整方案对比

<div class="mt-2">

| 维度 | 现有 R1 式方法 | **GUI-G1 改进** |
|------|--------------|----------------|
| **模板设计** | Slow Thinking（含 `<think>` 推理链）| **Fast Thinking**（直接输出坐标）|
| **奖励函数** | 仅 $R_{\text{Hit}}$ 或 $R_{\text{IoU}}$ | $R_{\text{Hit}} + 0.25 R_{\text{IoU}} + 0.125 R_{\text{Box}}$ |
| **长度控制** | $\frac{1}{\|o_i\|}$ 归一化 | **Max\_Tokens 常数替换** |
| **难度感知** | 所有样本等权 | **难度加权系数 $w_q$** |
| **RL 算法** | GRPO / RLOO | GRPO（改进版目标）|

</div>

<div class="grid grid-cols-4 gap-3 mt-5 text-center text-sm">
<div class="bg-blue-50 border border-blue-200 rounded-lg p-3">
  <div class="text-xl font-bold text-blue-600">17K</div>
  <div class="text-gray-500">训练样本（全开源）</div>
</div>
<div class="bg-purple-50 border border-purple-200 rounded-lg p-3">
  <div class="text-xl font-bold text-purple-600">Qwen2.5-VL-3B</div>
  <div class="text-gray-500">基础模型</div>
</div>
<div class="bg-green-50 border border-green-200 rounded-lg p-3">
  <div class="text-xl font-bold text-green-600">1 epoch</div>
  <div class="text-gray-500">单阶段训练</div>
</div>
<div class="bg-orange-50 border border-orange-200 rounded-lg p-3">
  <div class="text-xl font-bold text-orange-600">4× H800</div>
  <div class="text-gray-500">3 天训练完成</div>
</div>
</div>

<!--
GUI-G1 是系统性改进，三个问题各对应一个精准解决方案，组合起来效果显著提升。
-->

---
layout: default
---

# 消融实验：各改进组件的贡献

<div class="mt-2 text-sm">

**GRPO 改进消融（ScreenSpot 准确率）**

| 训练目标 | Mobile | Desktop | Web | **平均** |
|---------|--------|---------|-----|---------|
| 标准 GRPO | 87.6 | 76.3 | 77.3 | 82.3 |
| $\|o_i\| \rightarrow \text{Max\_Tokens}$（去长度偏差）| 86.6 | 77.8 | 79.1 | 83.2 |
| $\mathcal{J} \rightarrow w_q \cdot \mathcal{J}$（难度加权）| 85.5 | 76.0 | 81.4 | 83.3 |
| **两者同时（GUI-G1）** | **90.3** | **80.7** | **82.3** | **90.3** |

</div>

<div class="mt-4 grid grid-cols-2 gap-4 text-sm">
<div class="bg-yellow-50 border-l-4 border-yellow-400 p-3 rounded">

**奖励函数消融**

$R_{\text{Hit}} + R_{\text{IoU}} + R_{\text{Box}}$ 联合使用，在准确率和 IoU 上均优于单独使用任意一项

</div>
<div class="bg-blue-50 border-l-4 border-blue-400 p-3 rounded">

**模板消融**

Fast Thinking Template 比 Slow Thinking Template 在定位准确率上高约 2-3%

</div>
</div>

<!--
消融实验清晰展示了每个改进组件的独立贡献，以及两者结合的协同效果。
-->

---
layout: default
---

# 主实验结果：ScreenSpot 基准

<div class=" text-gray-500 mt-1 ">覆盖 Mobile / Desktop / Web 三平台，评估跨平台 GUI 定位准确率</div>

<div class="mt-3 text-[14.5px]">

| 模型 | 参数量 | 训练样本 | Mobile | Desktop | Web | **平均** |
|------|--------|---------|--------|---------|-----|---------|
| GPT-4o | 闭源 | - | 26.9 | 21.1 | 14.2 | 18.8 |
| Qwen2.5-VL-7B | 7B | - | 86.2 | 83.7 | 86.2 | 84.7 |
| OS-Atlas-7B | 7B | 13M | 83.0 | 77.4 | 82.6 | 82.5 |
| UI-TARS-7B | 7B | 大规模 | 91.4 | 85.5 | 88.0 | 88.5 |
| InfiGUI-R1-3B | 3B | 32K | 89.2 | 85.7 | 84.7 | 87.5 |
| **GUI-G1-3B（本文）** | **3B** | **17K** | **92.2** | **88.6** | **86.9** | **90.3** |

</div>

<div class="grid grid-cols-2 gap-4 mt-3">
<div class="bg-green-50 border-l-4 border-green-500 p-3 rounded text-sm">
  以 <b>3B 模型 + 17K 样本</b>超越 7B 的 UI-TARS-7B，刷新同尺寸 SOTA
</div>
<div class="bg-blue-50 border-l-4 border-blue-500 p-3 rounded text-sm">
  平均输出 token 数仅为 InfiGUI-R1-3B 的 <b>1/3</b>（37 vs 107），推理效率大幅提升
</div>
</div>

<!--
最核心的结果：3B 参数 + 17K 数据，超过了 7B 更大模型，效率也更高。这验证了改进方案的有效性。
-->

---
layout: default
---

# 主实验结果：ScreenSpot-Pro 基准

<div class="text-sm text-gray-500 mt-1">更具挑战性：高分辨率桌面场景，包含 CAD / 开发工具 / 创意软件 / 科学工具 / 办公 / OS 六类</div>

<div class="mt-3">

| 模型 | 类型 | 平均准确率 |
|------|------|-----------|
| Claude Computer Use | 闭源 | 17.1% |
| GPT-4o | 闭源 | 18.2% |
| Kimi-VL | 闭源 | 34.5% |
| OS-Atlas-7B | 开源 SFT | 35.0% |
| UI-TARS-7B | 开源 RL | 35.7% |
| InfiGUI-R1-3B | 开源 RL | 35.7% |
| **GUI-G1-3B（本文）** | **开源 RL** | **37.1%** |

</div>

<div class="mt-4 grid grid-cols-2 gap-4 text-sm">
<div class="bg-purple-50 border-l-4 border-purple-400 p-3 rounded">
  以 <b>3B 参数</b>超越所有 7B 及以下的已有模型，包括闭源大模型
</div>
<div class="bg-orange-50 border-l-4 border-orange-400 p-3 rounded">
  这是更难的基准，提升说明改进方案在<b>高难度场景</b>下同样有效
</div>
</div>

<!--
ScreenSpot-Pro 更具挑战性，结果同样有说服力。3B 模型超过更大的闭源和开源模型，验证了方法的泛化性。
-->

---
layout: two-cols
---

# 总结：三问题三方案

<div class="mt-4 space-y-5 text-[15px]">

<div class="bg-red-50 border-l-4 border-red-400 p-3 rounded ">
  <b>问题1：推理越多，定位越差</b><br>
  <span class="text-sm text-gray-600">GUI 定位是视觉任务，文字推理链有害无益</span><br>
  <b class="text-red-600">→ Fast Thinking Template</b>
</div>

<div class="bg-teal-50 border-l-4 border-teal-400 p-2 rounded">

**问题2：奖励函数诱发相反方向的黑客行为**

Hit 奖励缩框，IoU 奖励扩框，各走极端

**→ $R_{\text{Hit}} + R_{\text{IoU}} + R_{\text{Box}}$ 联合奖励**
</div>

<div class="bg-blue-50 border-l-4 border-blue-400 p-3 rounded">

**问题3：GRPO 偏向简单样本**

长度归一化 + 等权对待样本，难样本学不好

**→ 去长度归一化 + 难度加权 $w_q$**

</div>

</div>

::right::

<div class="mt-4 pl-6 ">

**最终成果**

<div class="bg-gradient-to-br from-blue-50 to-purple-50 border border-blue-200 rounded-lg p-5 mt-2">

| 指标 | 数值 |
|------|------|
| ScreenSpot 准确率 | **90.3%** |
| ScreenSpot-Pro 准确率 | **37.1%** |
| 训练样本量 | **17K（全开源）** |
| 模型参数量 | **3B** |


</div>

<div class="mt-4 text-sm text-gray-500">

**核心洞察**

> R1 范式中的推理链并非万能，迁移到新任务时需针对任务特性重新分析每个组件的适配性

</div>

</div>

<!--
三个清晰的问题-方案对，以及最终超越更大模型的实验结果。核心洞察是 R1 的组件需要因任务而异地进行调整。
-->

---
layout: default
---

# 个人思考与讨论：SFT vs RL

<div class="grid grid-cols-2 gap-6 mt-4 text-sm">

<div class="bg-gray-50 rounded-lg p-4 border border-gray-200">

**SFT 的本质：预测 token 序列**

SFT 把坐标当作普通文字来学习：

```
目标：预测 "[ 1 2 3 , 4 5 6 , 7 8 9 , 1 0 1 ]"
      ↑ 每个数字是独立 token，逐个预测
```

- 模型只知道"这个位置该出现哪个字符"
- **没有空间概念**：`123` 和 `124` 对模型来说只是两个不同的 token，感知不到它们在空间上只差 1 像素
- 泛化差：见过的 UI 元素位置能预测，没见过的就崩

</div>

<div class="bg-gray-50 rounded-lg p-4 border border-gray-200">

**RL 的本质：通过奖励感知空间**

奖励函数把空间关系直接编码进训练信号：

- $R_{\text{Hit}}$：预测框中心落没落在目标区域内？→ 模型开始理解"位置对不对"
- $R_{\text{IoU}}$：预测框和真值框重叠多少？→ 模型开始理解"大小和位置是否匹配"
- $R_{\text{Box}}$：框的尺寸偏差多大？→ 模型开始理解"框的形状"

**关键区别**：SFT 的损失函数对空间无感知，RL 的奖励函数直接反映空间质量

> 奖励函数 = 把空间几何知识注入训练信号的桥梁

</div>

</div>

<div class="mt-2 bg-blue-50 border-l-3 border-blue-400 p-1.5 rounded text-xm">

**开源地址**：[github.com/Yuqi-Zhou/GUI-G1](https://github.com/Yuqi-Zhou/GUI-G1)

</div>

<!--
核心观点：SFT 把坐标当文字学，没有空间感；RL 通过奖励函数把空间几何关系编码进训练信号，模型才真正"感知"到空间。
-->

---
layout: default
---

# 奖励函数代码参考（可借鉴）

```python
# ── Hit 奖励：中心点是否命中真值框 ──────────────────────────────
def hit_reward(pred_box, gt_box):
    cx = (pred_box[0] + pred_box[2]) / 2
    cy = (pred_box[1] + pred_box[3]) / 2
    if gt_box[0] <= cx <= gt_box[2] and gt_box[1] <= cy <= gt_box[3]:
        return 1.0
    return 0.0

# ── IoU 奖励：预测框与真值框的交并比 ────────────────────────────
def iou_reward(pred_box, gt_box):
    ix1, iy1 = max(pred_box[0], gt_box[0]), max(pred_box[1], gt_box[1])
    ix2, iy2 = min(pred_box[2], gt_box[2]), min(pred_box[3], gt_box[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (pred_box[2]-pred_box[0])*(pred_box[3]-pred_box[1]) \
          + (gt_box[2]-gt_box[0])*(gt_box[3]-gt_box[1]) - inter
    return inter / union if union > 0 else 0.0

# ── Box 奖励：四条边与真值的归一化偏差，约束预测框尺寸 ────────────
def box_reward(pred_box, gt_box, W, H):
    diffs = [abs(pred_box[0]-gt_box[0])/W, abs(pred_box[1]-gt_box[1])/H,
             abs(pred_box[2]-gt_box[2])/W, abs(pred_box[3]-gt_box[3])/H]
    return sum(1 / (1 - d) for d in diffs) / 4
```


---
layout: center
class: text-center
---

# Rex-Omni
## 基于下一个坐标点预测的通用目标检测

<div class="text-gray-300 mt-6 text-base">
Qing Jiang · Junan Huo · Xingyu Chen · Yuda Xiong · Lei Zhang 等
</div>
<div class="text-gray-400 mt-2 text-sm">
IDEA Research &nbsp;·&nbsp; arXiv 2510.12798 · October 2025
</div>
<div class="mt-4 text-sm">
  <a href="https://github.com/IDEA-Research/Rex-Omni" class="text-blue-400 hover:text-blue-300">github.com/IDEA-Research/Rex-Omni</a>
</div>

<!--
Rex-Omni 探索用 MLLM 做通用目标检测。核心问题：MLLM 语言理解强但定位差，能否与传统检测器的精准定位结合？
-->

---
layout: default
---

# 背景：传统检测器 vs MLLM

<div class="flex justify-center mt-2">
  <img src="/img2/figure_2.png" class="max-h-49 rounded shadow" />
</div>

<div class="grid grid-cols-2 gap-5 mt-3 text-sm">
<div class="bg-blue-50 border-l-4 border-blue-400 p-3 rounded">

**传统检测器的局限**

以 Grounding DINO 为代表，文本编码器（bert）语言理解浅：

- 输入"red apple" → 检测到所有 apple，无视颜色
- 无法处理复杂语义描述和指代关系

</div>
<div class="bg-orange-50 border-l-4 border-orange-400 p-3 rounded">

**MLLM 的局限**

以 Qwen2.5-VL 为代表，语言理解强但定位差：

- 低召回率：漏检多；坐标漂移：框不准
- 重复预测：同一目标输出多次
- 交叉熵损失不感知空间距离，坐标偏 1 像素也被当作完全错误的分类

</div>
</div>

<!--
两张图说明问题：Grounding DINO 分不清"红苹果"，Qwen2.5-VL 定位差。核心是优化方式不同导致的系统性差距。
-->

---
layout: default
---

# Rex-Omni 的三个核心设计

<div class="grid grid-cols-3 gap-4 mt-4 text-sm">
<div class="bg-blue-50 border-l-4 border-blue-400 p-4 rounded">

**① 任务表达**

所有视觉感知任务统一为坐标序列预测：

- 检测 → `[x0,y0,x1,y1]`
- 关键点 → 多个语义点
- OCR → 多边形点序列

坐标量化为 **0~999** 的 1000 个特殊 token

**1 个 bbox = 4 个 token**（对比无特殊 token 需 15 个，效率提升 ~3.7×）

</div>
<div class="bg-teal-50 border-l-4 border-teal-400 p-4 rounded">

**② 数据引擎**

构建三类自动化数据引擎：

- **Grounding**：图像描述→短语提取→**短语过滤（去形容词）**→ DINO-X 标注，~300万图
- **Referring**：生成指代表达 → Molmo 定点 → SAM mask → 点框关联，~300万图
- **Pointing/OCR**：从框标注转换，~700万样本

总计 **2200 万**高质量训练样本

</div>
<div class="bg-orange-50 border-l-4 border-orange-400 p-4 rounded">

**③ 两阶段训练**

**Stage 1 SFT**：在 2200 万数据上监督微调，学习坐标预测基础能力（8 天）

**Stage 2 GRPO**：仅用 **66K 数据 + 24 小时**，引入几何感知奖励，修正 SFT 行为缺陷

关键发现：GRPO **不主要提升坐标精度**，而是消除**重复预测**和**大框预测**这两类 SFT 特有缺陷

</div>
</div>

<!--
三个设计各解决一个痛点：特殊 token 降低学习难度；数据引擎提供大规模监督；GRPO 解决 SFT 的行为问题。
-->

---
layout: default
---

# 关键设计：量化坐标 + 特殊 Token

<div class="grid grid-cols-2 gap-6 mt-4 ">
<div class = "text-sm">

**三种坐标预测方案对比（图 3b）**

| 方案 | 代表模型 | 1个box token数 |
|------|---------|--------------|
| 相对坐标 + 特殊token | **Rex-Omni** | **4** |
| 相对坐标，无特殊token | SEED1.5-VL | 15 |
| 绝对坐标 | Qwen2.5-VL | 15 |

**举例**：坐标值 `518` 的编码方式
| 方案 | 表示方式 | token 数 |
|------|---------|---------|
| 特殊 token（Rex-Omni）| `<518>` | **1** |
| 无特殊 token（Qwen3-VL）| `5`, `1`, `8`（切分成3个token）| **3** |

</div>
<div>

<img src="/img2/figure_3.png" class="w-full rounded shadow mb-10 scale-110 origin-center" />

**为什么选特殊 token？**

- 相对坐标（0~999）比绝对坐标学习分类空间更小
- 专用 token 大幅压缩序列长度
- 密集场景（Dense200）总 token 数从 631 降到 45，节省 **14×**

</div>
</div>

<!--
Figure 3 是技术设计最核心的图。token 效率是 Rex-Omni 区别于其他 MLLM 检测方法的核心优势之一。
-->

---
layout: default
---

# 模型架构与数据引擎

<div class="grid grid-cols-2 gap-6 mt-2">
<div>

**模型架构**

<img src="/img2/figure_4.png" class="w-full rounded shadow mb-2" />

基于 Qwen2.5-VL-3B，**无额外参数**：将词表末尾 1000 个 token 复用为坐标特殊 token（0~999）

</div>
<div>

**数据引擎流程**

<img src="/img2/figure_5.png" class="w-full rounded shadow mb-2" />

**Grounding 引擎亮点**：Step3 短语过滤去形容词（"绿色柠檬"→"柠檬"），避免现有 grounding 模型误标所有同类目标

**Referring 引擎亮点**：Molmo 点 + SAM mask 实现全自动指代标注，支持一个表达对应多个实例

</div>
</div>

<!--
架构改动极小，核心是复用 token 而非新增参数。数据引擎的短语过滤是细节但重要的创新——质量比数量更关键。
-->

---
layout: default
---

# GRPO 三类几何感知奖励函数

<div class="grid grid-cols-3 gap-4 mt-4 text-sm">
<div class="bg-green-50 border-l-4 border-green-400 p-3 rounded text-[13px]">

**Box IoU Reward**

适用：检测、grounding、referring、OCR

**逐框匹配计算过程：**

1. 对每个真值框 $b_j^*$，找 IoU 最大的预测框 $\hat{b}_i$，得到 $r_j = \max_{\hat{b}_i} \text{IoU}(b_j^*, \hat{b}_i)$
2. 若类别不匹配，则 $r_j = 0$
3. 汇总（$n$ 为真值框数，$m$ 为预测框数）：

$$\text{Recall} = \frac{\sum r_j}{n},\quad \text{Precision} = \frac{\sum r_j}{m}$$

$$r^{IoU} = \frac{2 \cdot P \cdot R}{P + R + \varepsilon}$$

- $m > n$（重复预测）→ Precision ↓
- $m < n$（漏检）→ Recall ↓

</div>
<div class="bg-blue-50 border-l-4 border-blue-400 p-3 rounded">

**Point-in-Mask Reward**

适用：点定位、pointing 任务

用 SAM 对每个真值框生成 mask，判断预测点是否在 mask 内：

- 落在 mask 内 → 奖励 1
- 落在 mask 外 → 奖励 0

比 Point-in-Box 更严格，要求点落在目标**真实形状**内部，而非外接矩形内

</div>
<div class="bg-purple-50 border-l-4 border-purple-400 p-3 rounded">

**Point-in-Box Reward**

适用：GUI Grounding 专用

判断预测点是否落在 UI 元素真值框内：

- 落在框内 → 奖励 1
- 落在框外 → 奖励 0

简单高效的二值奖励，与 GUI-G1 的 $R_{\text{Hit}}$ 设计思路一致

</div>
</div>

<!--
三个奖励各司其职，覆盖不同任务类型。Box IoU 用 F1 同时惩罚重复和漏检；Point-in-Mask 比 Point-in-Box 更严格；Point-in-Box 与 GUI-G1 的设计思路呼应。
-->

---
layout: default
---

# 两阶段训练：SFT 的缺陷与 GRPO 的修复

<div class="flex justify-center mt-2">
  <img src="/img2/figure_6.png" class="max-h-52 rounded shadow-lg" />
</div>

<div class="grid grid-cols-2 gap-5 mt-3 text-sm">
<div class="bg-red-50 border-l-4 border-red-400 p-3 rounded">

**SFT 的两类缺陷**

- **几何离散化**：交叉熵损失不感知空间距离，预测差 1 像素与差 100 像素惩力度相同
- **行为调控缺失**：SFT 每步均以完整 GT 序列作为输入前缀，模型在训练阶段始终接受真实标注的引导，从未暴露于自身错误预测的后续影响。→ **重复预测** + **大框预测**

</div>
<div class="bg-green-50 border-l-4 border-green-400 p-3 rounded">

**GRPO 的修复**

- 模型自主生成输出并接受奖励反馈，暴露自身错误
- 引入**几何感知奖励**替代交叉熵损失，感知空间
- 重复/大框预测得低奖励，从根本上纠正行为

仅 **66K 数据 + 24 小时**，显著修复 SFT 的行为缺陷

</div>
</div>

<!--
Figure 6 左边展示 SFT teacher forcing，右边展示 GRPO rollout 过程。
-->

---
layout: default
---

# 深度分析（一）：GRPO 修复了哪些行为缺陷？

<div class="grid grid-cols-2 gap-6 mt-4 text-sm">
<div>

**重复预测：SFT 出现，GRPO 消除**

对两个模型分别去除重复预测后重新评估 F1：

| 数据集 | SFT 去重后提升 | GRPO 去重后提升 |
|--------|-------------|--------------|
| COCO | +1.23% | +0.08% |
| LVIS | +1.38% | 微小 |
| VisDrone | **+15.3%** | **+0.1%** |

> SFT 模型存在大量重复预测，去重后 VisDrone 暴增 15.3%；GRPO 模型几乎没有重复预测，去重几乎无收益

</div>
<div>

**大框预测：SFT 的另一重缺陷**

Dense200 数据集上，单框面积超过图像 95% 定义为"大框预测"：

| 模型 | 大框占比 | Dense200 F1@mIoU |
|------|---------|-----------------|
| SFT | **20.5%** | 44.9 |
| SFT（去大框后） | — | 56.7（+11.8） |
| GRPO | **3.5%** | 58.3 |
| GRPO（去大框后） | — | 60.0（+1.7） |

> SFT 五分之一的预测是无效大框；GRPO 将其降低到 3.5%，性能从 44.9 提升至 58.3

</div>
</div>

<div class="mt-2 bg-orange-50 border-l-4 border-orange-400 p-3 rounded text-sm ">

**结论**：GRPO 的核心贡献不是提升坐标精度，而是从根本上纠正 SFT 引发的两类行为缺陷 —— 重复预测与大框预测

</div>

<!--
第一张分析页：用具体数字说明 GRPO 修复了什么行为。重复预测用去重前后对比，大框预测用占比 + F1 变化对比。
-->

---
layout: default
---

# 深度分析（二）：GRPO 提升精度，还是解锁潜力？

<div class="grid grid-cols-2 gap-6 mt-4 text-sm">
<div>

**坐标精度：GRPO 提升有限**

在 COCO / LVIS   上对比严格 IoU（mIoU）：

| 数据集 | SFT F1@mIoU | GRPO F1@mIoU | 提升 |
|--------|------------|-------------|------|
| COCO | 63.0 | 63.5 | +0.5 |
| LVIS | 56.6 | 56.9 | +0.3 |

> 交叉熵损失已足够让 SFT 学到精确坐标；GRPO 的几何奖励对精度的边际贡献很小

</div>
<div>

**SFT 已有潜力，GRPO 提升稳定性**

对 SFT 模型做 8 路高温采样，取最优输出（SFT-Sampling-Vote）：

| 数据集 | SFT | SFT-Vote | GRPO |
|--------|-----|---------|------|
| COCO F1@0.5 | 68.2 | **72.6** | 72.0 |
| LVIS F1@0.5 | — | 低于 GRPO | **更高** |
| Dense200 F1@mIoU | — | 低于 GRPO | **更高** |

> COCO 上 SFT 采样最优甚至超过 GRPO，说明能力已在，GRPO 让每次推理都能稳定命中；Dense200 / LVIS 上采样最优也不如 GRPO，说明复杂任务中 GRPO 带来的是性能的提升

</div>
</div>

<div class="mt-3 bg-blue-50 border-l-4 border-blue-400 p-3 rounded text-sm ">

**总结**：GRPO = 行为纠正（消除重复/大框）+ 稳定性提升（简单任务）+ 性能提升（复杂任务）

</div>

<!--
第二张分析页：精度提升和潜力解锁。SFT-Sampling-Vote 实验是论文最精彩的分析之一，说明 GRPO 不只是加了奖励，而是从根本上改变了模型的推理行为。
-->

---
layout: default
---

# 实验结果：多任务 SOTA

<div class="grid grid-cols-2 gap-5 mt-3 text-sm">
<div>

**COCO 目标检测（零样本）**

| 模型 | 类型 | F1@0.5 |
|------|------|--------|
| Grounding DINO-SwinT | 开源检测器 | 68.2 |
| DINO-R50 | 闭集检测器 | 71.5 |
| Qwen2.5-VL-7B | MLLM (7B) | 60.3 |
| SEED1.5-VL | MLLM | 70.5 |
| **Rex-Omni-3B** | **MLLM (3B)** | **72.0** |

零样本超越传统检测器，**MLLM 检测的里程碑**

**注**：IoU=0.95 严格精度下仍弱于传统检测器，极精确框定位仍是 MLLM 弱点

</div>
<div>

**其他任务亮点**

| 任务 | 表现 |
|------|------|
| GUI Grounding (ScreenSpot-V2) | 3B 模型中 **Top-1** |
| 密集检测 (Dense200) | 大幅领先其他 MLLM |
| 空间指代 (RefSpatial) | 大幅超越专有模型 |
| OCR | 与专用 PaddleOCRv5 相当 |

**推理效率**

Rex-Omni 每框 **7.6 token** vs SEED1.5-VL **148.8 token**（约 20× 差距）

检测 0~29 个目标 < 2 秒；检测 400+ 个目标 > 16 秒，仍慢于传统检测器

</div>
</div>

<!--
零样本超越传统检测器是核心贡献。但速度瓶颈是实际部署的挑战——token 数量随目标数线性增长，这是 MLLM 检测的固有问题。
-->

---
layout: default
---

# 与 GUI-G1 的对比：两篇论文的共同洞察

<div class="grid grid-cols-2 gap-6 mt-4 text-sm">

<div class="bg-gray-50 rounded-lg p-4 border border-gray-200">

**两篇论文的异同**

| | GUI-G1 | Rex-Omni |
|--|--------|---------|
| 任务规模 | 单目标 GUI 定位 | 多目标通用检测 |
| SFT 阶段 | 无（纯 RL）| 有（2200 万数据）|
| GRPO 数据量 | 17K | 66K |
| 奖励设计 | Hit+IoU+Box | IoU F1+Point-in-Mask |
| GRPO 核心作用 | 去推理链+修正奖励 hacking | 修复重复预测+大框预测 |

</div>

<div class="bg-gray-50 rounded-lg p-4 border border-gray-200">

**共同结论：对我们工作的启发**

1. **交叉熵损失预测坐标有根本缺陷**：几何感知奖励是更好的训练信号，无论是 Hit、IoU 还是 F1 风格

2. **GRPO 修复行为比提升精度更重要**：两篇论文都发现 GRPO 的主要贡献在行为层面

3. **小规模 RL 撬动大收益**：Rex-Omni 用 66K 数据（相比 2200 万 SFT 数据）获得巨大提升，数据效率极高

4. **奖励函数设计至关重要**：单一奖励容易被钻空子（GUI-G1 的 reward hacking），多维度组合更稳健

</div>

</div>

<!--
把两篇论文放在一起看，可以总结出更普遍的规律。这对我们自己在定位任务上应用 RL 有直接指导意义。
-->

---
layout: default
---

# AI 工具使用说明

<div class="grid grid-cols-2 gap-8 mt-4 text-sm">
<div>

**Slidev 幻灯片框架** · [cn.sli.dev/guide/](https://cn.sli.dev/guide/)

[Slidev](https://sli.dev) 是面向开发者的 Markdown 驱动演示框架：

- 用 `slides.md` 一个文件管理所有幻灯片
- 支持 Vue 组件、Tailwind CSS、LaTeX 公式
- 实时热重载，本地预览即所见即所得
- 可导出为 PDF 或部署为网页

```bash
# 安装（全局，可选）
npm i -g @slidev/cli

# 启动本地预览
npx slidev slides.md

# 构建为静态网页
npx slidev build slides.md

# 导出为 PDF
npx slidev export slides.md
```

</div>
<div>

**Codeflicker + Slidev Skill**

本次 PPT 借助 [Codeflicker](https://codeflicker.com) CLI 工具配合 Claude Sonnet 4.6 制作：

```bash
# 安装 Slidev skill
npx skills add slidevjs/slidev
```

安装后 Claude 具备 Slidev 专项知识，可以：

- 理解 Slidev 的布局、MDC 语法规范
- 直接编辑 `slides.md` 调整排版与内容
- 处理 LaTeX 公式渲染、Tailwind 样式等细节

**使用方式**：提供论文的 Markdown 文本（如 `rex-mini.md`）以及对应的图片文件（`img/`、`img2/` 目录），Claude 即可自动解析论文结构、提炼核心内容并生成完整幻灯片



</div>
</div>

<!--
介绍制作工具：Slidev 负责渲染，Codeflicker + Claude 负责内容生成与排版调整。
-->

---
layout: center
class: text-center
---

# 谢谢！欢迎提问与讨论

<div class="mt-6 text-gray-400 text-sm">
Rex-Omni: Detect Anything via Next Point Prediction<br>
Qing Jiang et al. · IDEA Research · arXiv 2510.12798 · Oct 2025
</div>

<div class="mt-8 grid grid-cols-3 gap-6 text-sm max-w-lg mx-auto">
<div class="bg-blue-50 rounded-lg p-3">
  <div class="font-bold text-blue-600">COCO F1@0.5</div>
  <div class="text-2xl font-bold">72.0</div>
  <div class="text-xs text-gray-500">零样本超越检测器</div>
</div>
<div class="bg-purple-50 rounded-lg p-3">
  <div class="font-bold text-purple-600">训练数据</div>
  <div class="text-2xl font-bold">22M</div>
  <div class="text-xs text-gray-500">GRPO 仅用 66K</div>
</div>
<div class="bg-green-50 rounded-lg p-3">
  <div class="font-bold text-green-600">Token 效率</div>
  <div class="text-2xl font-bold">20×</div>
  <div class="text-xs text-gray-500">vs SEED1.5-VL</div>
</div>
</div>

<!--
三个数字总结 Rex-Omni 的核心贡献：零样本性能、训练规模、推理效率。
-->
