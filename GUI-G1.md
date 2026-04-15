# GUI-G1: Understanding R1-Zero-Like Training for Visual Grounding in GUI Agents
**Yuqi Zhou¹, Sunhao Dai¹, Shuai Wang², Kaiwen Zhou², Qinglin Jia², Jun Xu¹**  
¹Gaoling School of Artificial Intelligence, Renmin University of China  
²Huawei Noah’s Ark Lab  
{yuqizhou,sunhaodai,junxu}@ruc.edu.cn, {wangshuai231,jiaqinglin2,zhoukaiwen2}@huawei.com

arXiv:2505.15810v2 [cs.CL] 22 May 2025 | Preprint  
Project repository: https://github.com/Yuqi-Zhou/GUI-G1

---

## Abstract
Recent Graphical User Interface (GUI) agents replicate the R1-Zero paradigm, coupling online Reinforcement Learning (RL) with explicit chain-of-thought reasoning prior to object grounding and thereby achieving substantial performance gains. In this paper, we first conduct extensive analysis experiments of three key components of that training pipeline: input design, output evaluation, and policy update—each revealing distinct challenges arising from blindly applying general-purpose RL without adapting to GUI grounding tasks.

- Input design: Current templates encourage the model to generate chain-of-thought reasoning, but longer chains unexpectedly lead to worse grounding performance.
- Output evaluation: Reward functions based on hit signals or box area allow models to exploit box size, leading to reward hacking and poor localization quality.
- Policy update: Online RL tends to overfit easy examples due to biases in length and sample difficulty, leading to under-optimization on harder cases.

To address these issues, we propose three targeted solutions. First, we adopt a Fast Thinking Template that encourages direct answer generation, reducing excessive reasoning during training. Second, we incorporate a box size constraint into the reward function to mitigate reward hacking. Third, we revise the RL objective by adjusting length normalization and adding a difficulty-aware scaling factor, enabling better optimization on hard samples. Our GUI-G1-3B, trained on 17K public samples with Qwen2.5-VL-3B-Instruct, achieves 90.3% accuracy on ScreenSpot and 37.1% on ScreenSpot-Pro. This surpasses all prior models of similar size and even outperforms the larger UI-TARS-7B, establishing a new state-of-the-art in GUI agent grounding.

![Figure 1](img/figure_1.png)

---

## 1 Introduction
DeepSeek-R1-Zero revolutionizes the post-training pipeline of Large Language Models (LLMs) by introducing the R1-Zero paradigm, which applies RL directly to base LLMs without relying on supervised fine-tuning (SFT) as an intermediate step. Motivated by this approach, recent work in the domain of GUI agents has increasingly adopted RL, particularly the GRPO algorithm, in order to address two key limitations: (1) SFT requires large-scale, high-quality labeled datasets, resulting in significant computational costs; (2) existing open-source GUI agents trained with SFT often exhibit poor generalization to out-of-domain (OOD) scenarios.

While RL has emerged as a popular choice for training GUI agents in recent work, attributing performance gains solely to the algorithm itself remains nontrivial. These R1-style models often differ in multiple dimensions—including backbone architectures, data sources, and training protocols—making it difficult to isolate the specific contribution of online RL. To better isolate the role of RL, we focus exclusively on the grounding task, which we consider the core capability for effective GUI interaction. Building on these observations, this work rethinks the role of RL in R1-style GUI agents training by (1) disentangling its algorithmic contributions from other system-level factors, and (2) focusing exclusively on grounding as the reinforcement objective.

For this, we decompose the R1-Zero-like training pipeline into three core components: input design, output evaluation, and policy update. Each reveals distinct challenges arising from blindly applying general-purpose RL without adapting to grounding tasks. First, we observe that the grounding performance of the state-of-the-art R1-style model, InfiGUI-R1, drops as reasoning increases, suggesting that reasoning templates may not benefit grounding in GUI agents. Second, we find that commonly used reward functions based on hit signals or box area lead to opposite forms of reward hacking: the former encourages smaller boxes with higher accuracy, while the latter favors larger boxes to increase Intersection over Union (IoU). Finally, we identify two biases in the GRPO objective: length bias and difficulty bias. Length bias encourages longer but incorrect responses, which, as previously observed, further degrade grounding performance. Difficulty bias treats all samples equally, hindering the model’s ability to learn from more challenging examples. Together, these biases make it harder for the model to learn from difficult samples.

To address the above issues, we implement the following improvements. First, we introduce the Fast Thinking Template, which encourages the policy to generate answers directly during training. Second, to counteract the hacking in common reward functions that prefer boxes of different sizes during policy optimization, we propose a box-size-based reward function as a constraint. Finally, we remove the length normalization term from the original GRPO objective and introduce a difficulty coefficient for each sample’s loss, allowing the model to receive greater gradients for more challenging samples. The difficulty coefficient is calculated from the relative box size, which serves as a proxy difficulty indicator in the grounding task.

Building on the above solutions, we train our model, GUI-G1-3B, using Qwen2.5-VL-3B-Instruct and a small (about 17K) set of grounding samples, showing strong performance with limited supervision from public datasets such as UI-BERT and OS-Atlas. Our model achieves new state-of-the-art performance on GUI grounding benchmarks, with 90.3% accuracy on ScreenSpot and 37.1% on ScreenSpot-Pro. It surpasses the previous best R1-style GUI agent, InfiGUI-R1, while requiring significantly less data, fewer output tokens, and fewer training stages.

In summary, the contributions of this paper are as follows: (1) We identify three distinct challenges in the R1-Zero-Like training pipeline of R1-style GUI agents: grounding is harmed by longer reasoning due to grounding’s reliance on image tokens; common reward functions induce size-sensitive reward hacking; and GRPO biases agents toward simpler examples due to its objective. (2) We further analyze and propose three solutions: a Fast Thinking Template for policy training, a box size–based reward to regularize box size, and a modified GRPO with difficulty weighting and no length normalization. (3) Trained on only 17K fully open-source grounding samples, our GUI-G1-3B achieves state-of-the-art performance while using fewer tokens when testing.

---

## 2 R1-Zero-Like Training Paradigm for GUI Grounding
We begin by explaining how to train Multimodal Large Language Models (MLLMs) in grounding tasks. Given a screenshot \(s\) and a textual description \(d\), the MLLM is trained to predict the target location \(B\), typically represented as a bounding box or a point. Following prior work, we formulate grounding as a language generation task, where the MLLM produces a response \(O\) that includes the predicted location as well as other elements such as the reasoning process or objective descriptions. In our implementation, the predicted location is expressed as a bounding box:
\[
B_{pred}=(\hat{x}_{1}, \hat{y}_{1}, \hat{x}_{2}, \hat{y}_{2})
\]
where \(x\) and \(y\) denote the horizontal and vertical coordinates, respectively. This prediction is evaluated against the ground-truth box:
\[
B_{gt}=(x_{1}, y_{1}, x_{2}, y_{2})
\]

When RL is applied via the algorithm like GRPO, a template is first used to guide the response format, and the model generates \(N\) candidate responses \(O=\{o_{1}, o_{2}, ..., o_{N}\}\). Each response is then evaluated using a set of rule-based reward functions, yielding a reward set \(\{r_{1}, r_{2}, ..., r_{N}\}\). The relative advantage \(A_{i}\) of each response is computed as:
\[
A_{i}=\frac{r_{i}-\text{mean}\left(r_{1}, r_{2}, ..., r_{N}\right)}{\text{std}\left(r_{1}, r_{2}, ..., r_{N}\right)} \tag{1}
\]
where mean and std denote the mean and standard deviation of the rewards, respectively. Finally, the policy model is optimized using the GRPO objective with KL-divergence regularization.

---

## 3 How R1-Zero-Like Training Affects Grounding for GUI Agents?
We first aim to understand R1-Zero-like training paradigm for grounding task in GUI agents by examining three essential components: the input design (template), the output evaluation (reward function), and policy update (RL objective). Finally, we present our model, GUI-G1, where we also summarize and compare our approach with existing R1-style agents to demonstrate its advantages in grounding tasks.

### 3.1 Analysis on Template
Recent R1-style GUI agents have increasingly incorporated explicit reasoning by prompting the model to “think before action”. While such reasoning-augmented agents achieve strong performance, it remains unclear whether the gains truly arise from the reasoning process itself. In fact, we find that reasoning is often unnecessary for the grounding task in GUI agents. Before diving into the analysis, we formalize the model’s input and output for consistency across experiments. The input includes an image \(s\) and an instruction prompt \(t_{ins}\), while the output \(o\) comprises the reasoning process \(t_{think}\) and the final answer \(t_{ans}\), which contains the predicted location \(B_{pred}\). We define the number of reasoning tokens \(n_{think}\) as output tokens, and the tokens derived from the image \(n_{img}\) as image tokens. The text ratio is given by:
\[
\text{text\_ratio}=\frac{n_{ins}+n_{think}}{n_{img}+n_{mas}+n_{think}}
\]

![Figure 2](img/figure_2.png)

Longer thinking leads to worse grounding performance. While prior work, such as OpenAI o1 and DeepSeek-R1 demonstrates that longer reasoning chains can enhance performance on System-2 tasks like mathematics and programming, more recent studies have found that introducing intermediate reasoning steps may impair performance in tasks such as image classification and GUI grounding. Building on these observations, we further find that longer reasoning chains consistently degrade grounding accuracy on the ScreenSpot dataset. This suggests that longer chains are not only unnecessary but can be increasingly detrimental in GUI grounding, especially when the target item to be grounded is text.

Grounding benefits from appropriately scaled image tokens rather than from scaled text thinking. We observe that the grounding performance of InfiGUI-R1-3B improves as the number of image tokens increases. This observation raises a central question: Is grounding more reliant on image tokens or text tokens? To investigate this, we first partition the test samples based on the number of image tokens, ensuring each subset has a comparable level of visual input. Within each subset, we further divide samples into two categories according to their text ratio and evaluate grounding accuracy for each. A higher text ratio consistently correlates with lower grounding performance, indicating that enriching visual content is more effective than injecting additional textual reasoning.

The phenomenon echoes the insight from *Thinking, Fast and Slow*, which suggests that recognizing familiar visual patterns—such as grounding visual elements—relies on fast, intuitive processes rather than slow, effortful reasoning. Inspired by this, we adopt a Fast Thinking Template that encourages the model to generate responses without explicit deliberation:

**Template 1 (Fast Thinking Template)**
```
You are a helpful assistant.
User: Grounding instruction is: {question} Please help to locate and output the bbox coordinates in JSON format.
Assistant:
```

**Template 2 (Slow Thinking Template)**
```
You FIRST think about the reasoning process as an internal monologue and then provide the final answer.
The reasoning process MUST BE enclosed within   tags.
User: The screen’s resolution is {width}x{height}.
Point to the UI element most relevant to “{question}”, output its coordinates using JSON format:
```json
[
{"point_2d": [x, y], "label": "object name/description"}
]
```
Assistant:
```

---

### 3.2 Analysis on Reward Function
The rule-based reward function introduced in DeepSeek-R1 exemplifies a simple yet effective approach based on exact match. In grounding tasks, current reward functions for R1-style GUI agents are mainly categorized into Hit-based rewards and IoU-based rewards. Here, \((x_{p}, y_{p})\) is the center of the predicted box, computed as:
\[
x_{p}=\frac{\hat{x}_{1}+\hat{x}_{2}}{2},\quad y_{p}=\frac{\hat{y}_{1}+\hat{y}_{2}}{2}
\]

The Hit-based reward checks whether predicted box center hits within \(B_{gt}\), while the IoU-based reward measures the IoU between \(B_{pred}\) and \(B_{gt}\). While prior work has employed \(R_{Hit}\) and \(R_{IoU}\) as reward signals for grounding-based RL, it remains unclear how these objectives jointly influence training dynamics. To answer this, we implement both types of reward functions for a comparative analysis.

Individually optimizing \(R_{Hit}\) and \(R_{IoU}\) leads to conflicting reward hacking behaviors. Optimizing \(R_{Hit}\) improves accuracy but causes IoU to drop in later training. Conversely, optimizing \(R_{IoU}\) enhances overlap quality but reduces accuracy. This illustrates reward hacking in GUI grounding, where models overfit to one objective at the cost of others. These metrics capture complementary yet competing aspects: \(R_{Hit}\) focuses on correctly identifying the target box, while \(R_{IoU}\) measures overlap with ground truth. Their conflict when optimized separately highlights the challenge of designing balanced rewards.

GRPO’s sample selection bias toward different box sizes leads to reward hacking. Models trained with \(R_{Hit}\) tend to produce boxes smaller than the ground truth, while \(R_{IoU}\) leads to significantly larger boxes. The cause of these opposite trends lies in how GRPO’s sample selection interacts with the reward functions: optimizing \(R_{Hit}\) encourages the model to pick smaller boxes that better capture the core target region, improving accuracy, whereas optimizing \(R_{IoU}\) favors larger boxes that yield higher overlap with ground truth, thus boosting IoU.

![Figure 3](img/figure_3.png)

\(R_{Box}\) helps mitigate reward hacking by regularizing box size. To address reward hacking, a straightforward solution is to jointly optimize both \(R_{Hit}\) and \(R_{IoU}\). However, training may still be dominated by one of the two, resulting in suboptimal balance. To alleviate this, we introduce a new reward function \(R_{Box}\). This reward encourages the predicted bounding box to match the ground truth in terms of size. Incorporating \(R_{Box}\) leads to further improvements in both accuracy and IoU, with predicted box sizes becoming more aligned with the ground truth. We also experiment with using \(R_{Box}\) alone, but the model fails to produce outputs in the correct format. We hypothesize this is because \(R_{Box}\) assigns non-zero rewards even to poorly grounded predictions, encouraging optimization on uninformative samples. Therefore, \(R_{Box}\) should be used in conjunction with \(R_{Hit}\) and \(R_{IoU}\), which directly reflect the evaluation metrics and serve as auxiliary constraints.

![Figure 4](img/figure_4.png)

### Table 1: Comparison of rule-based reward functions and their effects on training dynamics
| Reward | Formula | Driven By | Box Size | Accuracy | IoU |
|--------|---------|-----------|----------|----------|-----|
| \(R_{Hit}\) | \(1((x_p, y_p) \in B_{gt})\) | Point Accuracy | ↓ | ↑ | ↓ |
| \(R_{IoU}\) | \(\text{IoU}(B_{pred}, B_{gt})\) | IoU | ↑ | ↓ | ↑ |
| \(R_{Box}\) | \(R_{Box} = \frac{1}{4}(x_{p1}+x_{p2}+y_{p1}+y_{p2})\) | Box Size | – | – | – |

Where:
\[
x_{p1}=\frac{1}{1-\frac{|\hat{x}_1 - x_1|}{\text{image\_width}}}
\]

---

### 3.3 Analysis on GRPO Objective
Recent approaches to improving GUI agents have adopted RL techniques, such as the GRPO algorithm proposed by DeepSeekMath. GRPO optimizes the policy \(\pi_{\theta}\) by sampling a set of candidate responses \(\{o_{i}\}_{i=1}^{N}\) from the old policy \(\pi_{\theta_{old}}\) for each input query \(q\), where each response \(O_{i}\) has length \(|o_{i}|\). The policy is updated based on a normalized advantage \(\hat{A}_{i,t}\) computed for each token, forming the objective:
\[
\begin{aligned}
\mathcal{J}_{\text{GRPO}}\left(\pi_{\theta}\right) & =\mathbb{E}_{q \sim p_{\mathcal{Q}},\left\{o_{i}\right\} \sim \pi_{\theta_{\text{old }}}(\cdot | q)} \\
& \frac{1}{N} \sum_{i=1}^{N} \frac{1}{|o_{i}|} \sum_{t=1}^{|o_{i}|}\left\{\min \left[\frac{\pi_{\theta}\left(o_{i, t} | q, o_{i,<t}\right)}{\pi_{\theta_{\text{old }}}\left(o_{i, t} | q, o_{i,<t}\right)} \hat{A}_{i, t}, \text{clip}\left(\frac{\pi_{\theta}\left(o_{i, t} | q, o_{i,<t}\right)}{\pi_{\theta_{\text{old }}}\left(o_{i, t} | q, o_{i,<t}\right)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_{i, t}\right]\right\},
\end{aligned} \tag{2}
\]

In the setting of GUI grounding tasks, the equation introduces two biases:

![Figure 5](img/figure_5.png)

**Response-level length bias**: It has been observed that GRPO introduces a length bias: longer responses are preferred among incorrect ones, while shorter responses are favored among correct ones. This arises from dividing the objective by \(|o_{i}|\), which amplifies the per-token gradient for shorter responses when the advantage is positive, pushing the policy toward simpler correct outputs. Conversely, it encourages unnecessarily long incorrect answers. Training gradually results in longer incorrect and shorter correct responses. This trend further harms performance, as longer outputs are shown to degrade accuracy. Therefore, length bias in grounding tasks is especially problematic: it not only increases token count but also reduces overall quality.

**Question-level difficulty bias**: It has been noted that dividing the centered outcome rewards by std can lead the model to focus disproportionately on either harder or easier samples. However, we argue that assigning higher weights to harder samples during policy updates is desirable. In grounding tasks, the relative box size of the target can serve as a proxy for task difficulty. Based on this intuition, we modify the original objective to \(w_{q} \cdot \mathcal{J}_{\text{GRPO}}(\pi_{\theta})\), where \(w_{q}\) reflects the difficulty of query \(q\). The weight \(w_{q}\) is computed based on the relative box size, where a larger relative size indicates an easier grounding instance. Multiplying the objective by \(w_{q}\) assigns greater gradients to harder samples, thus encouraging the model to focus on more challenging instances. In fact, length bias can also be viewed as a form of difficulty bias, as it guides the model toward generating longer incorrect responses, which exacerbates the difficulty of learning from such examples and indirectly shifts the focus toward easier samples.

The relative box size is defined as:
\[
\lambda =\frac{\hat{y}_{2}+\hat{x}_{2}-\hat{y}_{1}-\hat{x}_{1}}{\text{IMAGE\_WIDTH}+\text{IMAGE\_HEIGHT}}
\]

The difficulty weight is computed as:
\[
w_{q}=0.5+\frac{\frac{1}{\lambda_{q}}-\min _{i}\left(\frac{1}{\lambda_{i}}\right)}{\max _{i}\left(\frac{1}{\lambda_{i}}\right)-\min _{i}\left(\frac{1}{\lambda_{i}}\right)}
\]

### Table 2: Evaluation results on ScreenSpot after mitigating length and difficulty biases
| Training Objective | Mobile | Desktop | Web | Avg |
|--------------------|--------|---------|-----|-----|
| Standard GRPO | 87.6 | 76.3 | 77.3 | 82.3 |
| \(|o_i|\to\text{Max\_Tokens}\) | 86.6 | 77.8 | 79.1 | 83.2 |
| \(\mathcal{J}\to w_q\cdot\mathcal{J}\) | 85.5 | 76.0 | 81.4 | 83.3 |
| Our method | 90.3 | 80.7 | 82.3 | 90.3 |

---

### 3.4 GUI-G1: A Tailored RL Visual Grounding Model
Based on the above analysis, we identify key limitations in existing training paradigms for grounding tasks. We now summarize our proposed improvements and present a comparison with prior methods.

Our method, GUI-G1, addresses the identified issues through:
- Longer thinking leads to poorer grounding performance: We adopt a template without intermediate reasoning to prevent the policy from generating long thinking during training.
- \(R_{Hit}\) and \(R_{IoU}\) cause opposing types of reward hacking: We combine \(R_{Hit}\) and \(R_{IoU}\) as the reward signal and introduce an additional \(R_{box}\) term to regularize predicted box sizes, mitigating reward hacking caused by box size mismatch.
- Original GRPO introduces length and difficulty biases: We remove these biases by replacing \(|o_{i}|\) with a constant Max_Tokens and by weighting the GRPO objective with a difficulty coefficient \(w_{p}\).

### Table 3: Comparison of R1-style GUI agents for grounding tasks
| Method | RL | Template Design | Reward Design | Length Control | Difficulty Aware |
|--------|----|-----------------|---------------|----------------|------------------|
| UI-R1 | GRPO | Thinking Template | \(R_{Hit}\) | ✗ | ✗ |
| GUI-R1 | GRPO | Thinking Template | \(R_{Hit}\) | ✗ | ✗ |
| InfiGUI-R1 | RLOO | Thinking Template | \(R_{Hit}+R_{IoU}\) | ✗ | ✗ |
| GUI-G1 (Ours) | GRPO | No-Thinking Template | \(R_{Hit}+\alpha R_{IoU}+\beta R_{Box}\) | ✓ | ✓ |

---

## 4 Experiments
In this section, we introduce the experimental setup for training and evaluating our proposed GUI-G1-3B agent. We outline the implementation details, describe the training dataset and evaluation benchmarks, and provide a detailed comparison with state-of-the-art methods.

### Implementation Details
Our model is built upon the Qwen2.5-VL-3B-Instruct and trained using the VLM-R1 framework. The reward function follows the form \(R_{Hit}+\alpha R_{IoU}+\beta R_{Box}\), where \(\alpha\) is set to 0.25 and \(\beta\) to 0.125. We conduct training on 4 NVIDIA H800 GPUs over 3 days, with a global batch size of 32 and a learning rate of \(1 ×10^{-6}\). No KL divergence regularization is applied. Only one training epoch is required.

### Training Dataset and Evaluation Benchmarks
We construct a 17K-sample grounding dataset spanning three domains: Mobile (from UI-BERT), Web (from OS-Atlas), and Desktop (from OS-Atlas, covering Windows, Linux, and MacOS). To ensure data quality, each sample is prompted eight times using Qwen2.5-VL-3B-Instruct, and those with consistently correct or incorrect responses are discarded. For evaluation, we adopt ScreenSpot and ScreenSpot-Pro. While ScreenSpot assesses grounding performance across diverse platforms, including Mobile, Web, and Desktop, ScreenSpot-Pro emphasizes more challenging desktop scenarios, featuring high-resolution screens.

### Table 4: Performance on ScreenSpot across Mobile, Desktop, and Web
| Model | #Training Samples | Accuracy (Avg) |
|------|----------|---------|
| InfiGUI-R1-3B | 32K | 87.5 |
| GUI-G1-3B | 17K | 90.3 |

### Table 5: Comparison on ScreenSpot-Pro
| Model | Avg |
|------|-----|
| UI-TARS-7B | 35.7 |
| InfiGUI-R1-3B | 35.7 |
| GUI-G1-3B | 37.1 |

### Table 6: Statistics of the grounding dataset
| Platform | Source | Size |
|----------|--------|------|
| Mobile | UI-BERT | 575 |
| Web | OS-Atlas | 7,832 |
| Windows | OS-Atlas | 5,576 |
| Linux | OS-Atlas | 1,667 |
| MacOS | OS-Atlas | 1,835 |

### Table 7: Average number of output tokens generated per example
| Model | Mobile | Desktop | Web |
|------|--------|---------|-----|
| InfiGUI-R1-3B | 107 | 107 | 114 |
| GUI-G1-3B | 37 | 39 | 39 |

---

## 5 Related Work
### Grounding for GUI Agents
Grounding is central to GUI Agents research, driving advancements in data collection and model architecture. Early works, like VUT and Spotlight, focused on aligning task structures and modalities using BERT-based representations. RUIG used reinforcement learning to map instructions to UI coordinates. With the rise of MLLMs, the focus shifted to fine-tuning pretrained models across platforms for better interaction and adapting to GUI visuals. ShowUI optimized GUI image processing by reducing redundant tokens, improving efficiency. Ferret-UI 2 enhanced GUI image understanding through high-resolution encoding and cross-platform adaptability. In contrast, Aria-UI introduces a multi-turn grounding model with sequential reasoning, enabling dynamic multi-step interaction beyond single-shot grounding. More recently, OS-Atlas and UGround have advanced the field by creating large, open-source datasets and training models that can handle out-of-distribution tasks, achieving state-of-the-art results in GUI grounding. Unlike these approaches, which rely on large datasets and supervised fine-tuning, our work explores how minimal data and an R1-Zero-Like training method can unlock MLLM grounding capabilities for GUI tasks.

### R1-Zero-Like Training for MLLMs
DeepSeek-R1-Zero introduces a GRPO-based posttraining framework that improves reasoning by encouraging structured outputs. This approach has been extended to multimodal models, with Vision-R1, MM-EUREKA, and VisualThinkerR1-Zero demonstrating improved performance in vision-language and multimodal reasoning tasks. LMM-R1 applied a two-stage RL method, achieving strong results with low computational costs. However, recent work challenged and showed that for multimodal classification tasks, reasoning-averse models can outperform reasoning-based ones, suggesting that reasoning is not universally beneficial across tasks. In GUI agents, studies like UI-R1, GUI-R1, and InfiGUI-R1 demonstrated the effectiveness of R1-Zero-Like training in action prediction and grounding. These approaches have shown significant improvements in performance on GUI grounding benchmarks (ScreenSpot and ScreenSpot-Pro) and the AndroidControl benchmark. In this work, we focus solely on the grounding task in GUI agents and explore whether the original settings for R1-Zero-like training in the grounding task are reasonable for GUI scenarios.

---

## 6 Conclusion
In this work, we revisit the current R1-Zero-Like training setup for R1-style GUI agents on grounding tasks, from the perspectives of input design, output evaluation, and the policy update. We first show that longer text thinking can degrade grounding performance, and propose a Fast Thinking Template for training. We then find and analyze opposing types of reward hacking issues in existing reward designs and introduce a box-size constraint to mitigate them, leading to improved performance. Finally, we examine GRPO’s length and difficulty biases in grounding tasks and address them by removing length normalization and incorporating difficulty-based weighting. With these upgrades, our GUI-G1-3B, trained on just 17K samples, outperforms larger and other R1-style models on both ScreenSpot and ScreenSpot-Pro, all while requiring fewer tokens and training stages.

---

## Limitations
While our method demonstrates strong performance in GUI grounding, there remain several limitations that offer directions for future work: (1) Focus on grounding. The current work focuses on grounding, which is essential for GUI agents, but does not cover tasks like action prediction or long-horizon planning. Future research can extend this approach to support full decision-making in GUI interaction. (2) Scope of RL analysis. The study mainly examines online reinforcement learning, especially GRPO. Other factors such as dataset composition, model design, and hyperparameter tuning are not fully explored and deserve further analysis. (3) Limited training data. Our model is trained on a relatively small set of public datasets, which constrains its performance ceiling. In future work, we plan to scale up training using larger and more diverse datasets, such as those adopted in GUI-R1, to further improve generalization and robustness.

---

## Acknowledgements
We thank Yuchong Sun for helpful discussions and insights during the development of this work.

---

## References
[1] A. Ahmadian, C. Cremer, M. Gallé, M. Fadaee, J. Kreutzer, O. Pietquin, A. Üstün, and S. Hooker. Back to basics: Revisiting reinforce-style optimization for learning from human feedback in llms. ACL 2024.  
[2] Anthropic. Developing a computer use model. 2024.  
[3] C. Bai, X. Zang, Y. Xu, S. Sunkara, A. Rastogi, J. Chen, et al. Uibert: Learning generic multimodal representations for ui understanding. arXiv 2021.  
[4] S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, et al. Qwen2.5-vl technical report. arXiv 2025.  
[5] Y. Chai, S. Huang, Y. Niu, H. Xiao, L. Liu, D. Zhang, P. Gao, S. Ren, and H. Li. Amex: Android multi-annotation expo dataset for mobile gui agents. arXiv 2024.  
[6] Z. Chen, Y. Min, B. Zhang, J. Chen, J. Jiang, D. Cheng, W. X. Zhao, Z. Liu, X. Miao, Y. Lu, et al. An empirical study on eliciting and improving r1-like reasoning models. arXiv 2025.  
[7] K. Cheng, Q. Sun, Y. Chu, F. Xu, L. YanTao, J. Zhang, and Z. Wu. Seeclick: Harnessing gui grounding for advanced visual gui agents. ACL 2024.  
[8] G. DeepMind. Gemini-2.0 (project mariner). 2024.  
[9] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. NAACL 2019.  
[10] B. Gou, R. Wang, B. Zheng, Y. Xie, C. Chang, Y. Shu, H. Sun, and Y. Su. Navigating the digital world as humans do: Universal visual grounding for gui agents. ICLR 2025.  
[11] D. Guo, D. Yang, H. Zhang, J. Song, R. Zhang, R. Xu, Q. Zhu, S. Ma, P. Wang, X. Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv 2025.  
[12] W. Hong, W. Wang, Q. Lv, J. Xu, W. Yu, J. Ji, Y. Wang, Z. Wang, Y. Dong, M. Ding, et al. Cogagent: A visual language model for gui agents. CVPR 2024.  
[13] W. Huang, B. Jia, Z. Zhai, S. Cao, Z. Ye, F. Zhao, Z. Xu, Y. Hu, and S. Lin. Vision-r1: Incentivizing reasoning capability in multimodal large language models. arXiv 2025.  
[14] D. Kahneman. Thinking, Fast and Slow. Farrar, Straus and Giroux, 2011.  
[15] W. Kool, H. van Hoof, and M. Welling. Buy 4 reinforce samples, get a baseline for free! 2019.  
[16] G. Li and Y. Li. Spotlight: Mobile ui understanding using vision-language models with a focus. ICLR 2023.  
[17] K. Li, Z. Meng, H. Lin, Z. Luo, Y. Tian, J. Ma, Z. Huang, and T.-S. Chua. Screenspot-pro: Gui grounding for professional high-resolution computer use. arXiv 2025.  
[18] M. Li, J. Zhong, S. Zhao, Y. Lai, and K. Zhang. Think or not think: A study of explicit thinking in rule-based visual reinforcement fine-tuning. arXiv 2025.  
[19] W. Li, W. Bishop, A. Li, C. Rawles, F. Campbell-Ajala, D. Tyamagundlu, and O. Riva. On the effects of data scale on computer control agents. arXiv 2024.  
[20] Y. Li, G. Li, X. Zhou, M. Dehghani, and A. Gritsenko. Vut: Versatile ui transformer for multi-modal multi-task user interface modeling. arXiv 2021.  
[21] Z. Li, K. You, H. Zhang, D. Feng, H. Agrawal, X. Li, M. P. S. Moorthy, J. Nichols, Y. Yang, and Z. Gan. Ferret-ui 2: Mastering universal user interface understanding across platforms. arXiv 2024.  
[22] K. Q. Lin, L. Li, D. Gao, Z. Yang, S. Wu, Z. Bai, W. Lei, L. Wang, and M. Z. Shou. Showui: One vision-language-action model for gui visual agent. arXiv 2024.  
[23] X. Liu, B. Qin, D. Liang, G. Dong, H. Lai, H. Zhang, H. Zhao, I. L. Iong, J. Sun, J. Wang, et al. Autoglm: Autonomous foundation agents for guis. arXiv 2024.  
[24] Y. Liu, P. Li, C. Xie, X. Hu, X. Han, S. Zhang, H. Yang, and F. Wu. Infigui-r1: Advancing multimodal gui agents from reactive actors to deliberative reasoners. arXiv 2025.  
[25] Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, and M. Lin. Understanding r1-zero-like training: A critical perspective. arXiv 2025.  
[26] Y. Lu, J. Yang, Y. Shen, and A. Awadallah. Omniparser for pure vision based gui agent. arXiv 2024.  
[27] Z. Lu, Y. Chai, Y. Guo, X. Yin, L. Liu, H. Wang, G. Xiong, and H. Li. Ui-r1: Enhancing action prediction of gui agents by reinforcement learning. arXiv 2025.  
[28] F. Meng, L. Du, Z. Liu, Z. Zhou, Q. Lu, D. Fu, T. Han, B. Shi, W. Wang, J. He, et al. Mm-eureka: Exploring the frontiers of multimodal reasoning with rule-based reinforcement learning. arXiv 2025.  
[29] OpenAI. Learning to reason with llms. 2025.  
[30] OpenAI. Gpt-4o. 2024.  
[31] Y. Peng, G. Zhang, M. Zhang, Z. You, J. Liu, Q. Zhu, K. Yang, X. Xu, X. Geng, and X. Yang. Lmm-r1: Empowering 3b lmms with strong reasoning abilities through two-stage rule-based rl. arXiv 2025.  
[32] Y. Qin, Y. Ye, J. Fang, H. Wang, S. Liang, S. Tian, J. Zhang, J. Li, Y. Li, S. Huang, et al. Ui-tars: Pioneering automated gui interaction with native agents. arXiv 2025.  
[33] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv 2024.  
[34] H. Shen, P. Liu, J. Li, C. Fang, Y. Ma, J. Liao, Q. Shen, Z. Zhang, K. Zhao, Q. Zhang, R. Xu, and T. Zhao. Vlm-r1: A stable and generalizable r1-style large vision-language model. arXiv 2025.  
[35] K. Team, A. Du, B. Yin, B. Xing, B. Qu, B. Wang, C. Chen, C. Zhang, C. Du, C. Wei, et al. Kimi-vl technical report. arXiv 2025.  
[36] P. Wang, S. Bai, S. Tan, S. Wang, Z. Fan, J. Bai, K. Chen, X. Liu, J. Wang, W. Ge, et al. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. arXiv 2024.  
[37] S. Wang, W. Liu, J. Chen, Y. Zhou, W. Gan, X. Zeng, Y. Che, S. Yu, X. Hao, K. Shao, et al. Gui agents with foundation models: A comprehensive survey. arXiv 2024.  
[38] Z. Wu, Z. Wu, F. Xu, Y. Wang, Q. Sun, C. Jia, K. Cheng, Z. Ding, L. Chen, P. P. Liang, et al. Os-atlas: A foundation action model for generalist gui agents. ICLR 2025.  
[39] X. Xia and R. Luo. Gui-r1: A generalist r1-style vision-language action model for gui agents. arXiv 2025.  
[40] Y. Xu, Z. Wang, J. Wang, D. Lu, T. Xie, A. Saha, D. Sahoo, T. Yu, and C. Xiong. Aguvis: Unified pure vision agents for autonomous gui interaction. arXiv 2024.  
[41] Y. Yang, Y. Wang, D. Li, Z. Luo, B. Chen, C. Huang, and J. Li. Aria-ui: Visual grounding for gui instructions. arXiv 2024.  
[42] L. Zhang, L. Gao, and M. Xu. Does chain-of-thought reasoning help mobile gui agent? an empirical study. arXiv 2025.  
[43] Z. Zhang, W. Xie, X. Zhang, and Y. Lu. Reinforced ui instruction grounding: Towards a generic ui task automation api. arXiv 2023.  
[44] H. Zhou, X. Li, R. Wang, M. Cheng, T. Zhou, and C.-J. Hsieh. R1-zero’s" aha moment" in visual reasoning on a 2b non-sft model. arXiv 2025.  
[45] Y. Zhou, S. Wang, S. Dai, Q. Jia, Z. Du, Z. Dong, and J. Xu. Chop: Mobile operating assistant with constrained high-frequency optimized subtask planning. arXiv 2025.

---

