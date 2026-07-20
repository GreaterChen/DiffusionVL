# DiffusionVL × MIMIC-CXR 轨迹监督实验协议 v2.0

> 工作标题：**Clinically Grounded Teacher Trajectories for Diffusion Vision-Language Models**  
> 基础模型：`hustvl/DiffusionVL-Qwen2.5VL-7B`  
> 数据：MIMIC-CXR / MIMIC-CXR-JPG  
> 文档性质：研究假设、实验预注册、工程执行规范和论文实验蓝图  
> 当前阶段：300 样本仅用于流水线验证，尚不属于正式论文实验

---

## 0. 文档目标与一句话研究问题

本文档在原有 DiffusionVL 医学微调规范上，进一步明确：

1. 我们究竟想验证哪些科学假设；
2. 每个假设对应什么方法、对照组和可证伪条件；
3. 如何将“教师模型给出解码顺序”这一想法变成可实现、可比较、可发表的算法；
4. 如何避免把“解码顺序”“mask 暴露次数”“token 难度”和“临床重要性”混为一谈；
5. 如何在 MIMIC-CXR 上同时评价临床质量、轨迹质量和扩散并行效率。

### 0.1 一句话研究问题

> 对于由自回归 VLM 转换而来的医学 block-diffusion VLM，能否使用强教师提供的、具有视觉和临床依据的 token/span 解码轨迹，替代无结构随机 mask，从而改善临床正确性与并行解码效率的 Pareto 前沿？

### 0.2 预期论文主张

主张不应写成“教师更强，所以它的顺序一定正确”，而应写成可验证的形式：

> 强教师的轨迹可以作为有信息量的先验；当该轨迹满足稳定、可迁移、路径内和临床有效四个条件时，教师引导的轨迹监督能够让 DiffusionVL 更早确定可靠的临床锚点，并对高风险子问题获得更多有效训练，从而提升 matched-compute 条件下的临床质量—并行度权衡。

### 0.3 本文不声称的内容

- 不声称教师的内容能力等同于教师的调度能力；
- 不声称所有视觉相关 token 都应该提前或延后；
- 不声称仅凭 300 条样本可以得到 SOTA；
- 不声称标准 DiffusionVL 可以在整篇报告上任意顺序生成；其默认自由度主要存在于每个 block 内；
- 不将普通文本扩散能力等同于医学图像生成能力。

---

## 1. 当前项目状态与不可忽略的边界

### 1.1 已完成

- 官方 DiffusionVL 代码：`external/DiffusionVL`
- 官方 7B 权重：`.models/DiffusionVL-Qwen2.5VL-7B`
- 专用环境：`diffusionvl`
- 推理 smoke test：`DiffusionVLexer/inference_smoke_test.py`
- MIMIC-CXR 转换 JSON：`data/mimic_cxr/diffusionvl_reportgen.json`
- 数据转换 manifest：`data/mimic_cxr/diffusionvl_reportgen.manifest.md`
- 图片路径验证：300/300 可读，0 missing，0 unreadable
- mask hook 入口记录：`DiffusionVLexer/mask_hook_notes.md`
- trajectory exposure 诊断脚手架：`DiffusionVLexer/trajectory_exposure_diagnostic.py`

### 1.2 当前 300 样本的定位

当前 300 条数据只允许完成：

- 数据加载和图像读取验证；
- token 对齐验证；
- teacher score 生成验证；
- mask 策略是否真正改变的机制诊断；
- 5–100 step 的 smoke training；
- 发现 NaN、错位、路径和显存问题。

它不应用于：

- 宣称方法优于 baseline；
- 进行 SOTA 对比；
- 做稳定的消融结论；
- 选择最终超参数；
- 报告临床有效性。

### 1.3 DiffusionVL 的 block-local 约束

DiffusionVL 默认是：

```text
block 间：从左到右、自回归式推进
block 内：双向扩散、可并行解码
```

默认 `bd3lm_block_size=8` 时，教师轨迹首先必须定义为：

> **每个 8-token block 内的局部解码顺序。**

若不修改 multi-block inference，则不能把全报告任意位置的全局排序解释为模型实际可执行的推理顺序。

因此 trajectory 文件必须至少存储：

```json
{
  "example_id": "...",
  "block_id": 3,
  "token_positions": [24, 25, 26, 27, 28, 29, 30, 31],
  "rank_in_block": [5, 1, 2, 0, 6, 7, 3, 4]
}
```

全局排序可以保留用于分析，但主训练和主结论必须以 block-local order 为准。

---

## 2. 核心概念审计：当前思路哪里成立，哪里需要修正

### 2.1 “权威教师”是合理假设，但不是自动成立的事实

教师可能具有两种不同能力：

1. **内容权威性**：报告内容更正确、更完整；
2. **调度权威性**：它知道哪些位置应该先解码，才能使剩余位置更容易、更可靠。

二者不能直接等同。一个报告生成很强的 AR 模型，仍然只按左到右生成；它没有天然的任意顺序策略。一个扩散教师可以提供真实 unmask trajectory，但其轨迹也可能只是自身置信度启发式的产物，而非学生的最优轨迹。

因此教师在进入正式训练前必须通过四项审计：

- **内容正确性**：RadGraph、CheXbert、GREEN/RadFact 等；
- **顺序稳定性**：多次运行或图像轻微扰动后的 rank agreement；
- **顺序效用**：按教师顺序揭示真值 span 后，剩余 token NLL 是否下降得更快；
- **学生兼容性**：教师顺序对当前 DiffusionVL 是否比 random/confidence 更有效。

### 2.2 AR 教师不能“直接给出”非自回归解码轨迹

若教师是 AR 模型，它能直接提供的是：

```text
p_T(y_i | image, prompt, y_<i)
```

由此得到的 token NLL、entropy 或视觉对比得分只是 **pseudo-order signal**，不是实际的扩散轨迹。

若要获得真实任意顺序轨迹，教师应当是：

- diffusion VLM；
- 带 schedule policy 的模型；
- 或通过 counterfactual reveal/value-of-information 构造出的 oracle-like teacher。

论文中必须准确区分：

```text
AR difficulty ranking ≠ diffusion rollout trajectory
```

### 2.3 当前 visual-delay 把两个问题混在了一起

原设想是：

```text
视觉依赖强 → 放到后面 → 被 mask 更多次 → 学得更充分
```

这里同时包含两个独立变量：

- **decode order**：推理时希望它早解还是晚解；
- **training exposure**：训练时希望它贡献多少次 loss。

二者不应绑定。

一个视觉相关、临床关键的 span 可能应该：

- 在推理中早解，作为后续报告的临床锚点；
- 但在训练中仍获得更高 loss 权重和更多 frontier exposure。

因此 v2.0 的核心修正是：

> **将“轨迹排序”和“困难 token 暴露权重”拆成两个轴。**

### 2.4 visual-delay 与 visual-anchor 都是合理、互相竞争的假设

#### 假设 A：Visual Delay

视觉依赖强且难确定的 token 应晚解，以便获得更多已确定上下文并避免过早提交。

#### 假设 B：Visual Anchor

视觉依赖强且临床关键的 token 应早解，先确定“肺水肿 / 胸腔积液 / 无气胸 / 左右侧”等锚点，再让其他 token 围绕这些锚点并行补全。

两者都不能只靠直觉决定。尤其在医学报告中，“高视觉依赖”还应再拆成：

- **高证据、高稳定**：适合早锚定；
- **高证据需求、低稳定**：适合延后或多次修正。

因此更可能有效的是动态混合策略，而不是所有视觉 token 统一提前或延后。

### 2.5 token 粒度对医学报告过细

医学语义常由完整 span 决定，例如：

```text
no pleural effusion
small left apical pneumothorax
mild bibasilar atelectasis
right IJ central venous catheter
```

若按 BPE token 独立排序，可能把：

- 否定词与疾病拆开；
- 左右侧与病灶拆开；
- 程度词与实体拆开；
- 一个医学实体拆进不同 bucket。

正式方法应优先使用 **clinical span / RadGraph entity-relation unit** 排序，再映射回 token。

### 2.6 black image 只能作为快速诊断，不能作为唯一视觉反事实

黑图可能是明显的分布外输入。它测到的 log-prob 差异可能混合：

- 视觉证据消失；
- 图像编码器遇到异常输入；
- 亮度和边界统计变化；
- processor 的特殊行为。

正式视觉依赖分数至少比较：

1. 原图；
2. zero/null visual embedding；
3. 数据集均值图或均值 embedding；
4. 同 view、同大致标签分布的错配 CXR；
5. 轻微图像扰动。

### 2.7 只改 mask 不一定能保证推理顺序改变

官方 inference 按模型置信度选择待 unmask token。仅改变训练 mask，可能通过学习间接改变置信度，但这种因果链并不稳定。

因此需要分两层实验：

- **训练分布塑形**：只改 mask，推理保持官方 low-confidence static；
- **显式顺序监督**：增加 rank loss 或轻量 schedule head，使学生置信度/调度器直接拟合教师顺序。

---

## 3. 研究假设与可证伪条件

### H0：随机 BD3LM 是强而必要的基线

**假设：** random masking 提供广覆盖，但没有显式轨迹监督。  
**支持条件：** trajectory 方法在相同数据、步数、mask budget、推理设置下显著优于 random。  
**否证条件：** trajectory 方法只在某个 seed 或某个阈值上提升，主临床指标和效率前沿无稳定收益。

### H1：显式轨迹状态本身有价值

**假设：** 即便 bucket 顺序随机，只要训练状态更接近逐步 reveal 路径，也可能优于独立随机 mask。  
**关键对照：** `random BD3LM` vs `bucket-random trajectory`。  
**意义：** 防止把 bucket 结构带来的收益错误归因于教师顺序。

### H2：教师顺序可以迁移给学生

**假设：** 稳定且有用的教师顺序能够提升学生的质量—并行度前沿。  
**支持条件：** 教师顺序的 counterfactual utility 高于随机；训练后学生与教师的 block-local Kendall τ 上升，同时临床指标和 TPF 改善。  
**否证条件：** 仅 order agreement 上升但临床质量不升，说明学生学会模仿而非受益。

### H3：语言难度足以改善轨迹

**假设：** AR teacher NLL/entropy 可以作为低成本 pseudo-order。  
**对照：** easy-first、hard-first、random bucket。  
**否证条件：** 在 MIMIC-CXR 上三者无差别，或 hard/easy 的方向跨 seed 不稳定。

### H4：视觉依赖应被延后

**假设：** 高视觉依赖 token 需要更多上下文和修正，延后能降低幻觉和过早提交。  
**支持条件：** `VIS-DELAY` 在 critical finding precision、negation/laterality consistency 和临床错误率上优于 language-only。  
**否证条件：** 高视觉依赖 span 的早期 NLL/错误持续增大，最终遗漏率上升。

### H5：视觉依赖应作为临床锚点提前

**假设：** 高视觉依赖且高稳定的临床 span 先被确定后，会降低剩余报告的不确定性。  
**支持条件：** `VIS-ANCHOR` 的 remaining-NLL reduction、早期临床实体正确率和最终 RadGraph/RadFact 更好。  
**否证条件：** 早解导致错误锚点被锁定，critical false positive 增加。

### H6：Safe-and-Useful Teacher Order 优于单纯难度顺序

**假设：** 最佳早解位置不是最容易或最难，而是同时满足：

- 预测较可靠；
- 对剩余 token 有高信息增益；
- 依赖真实图像；
- 临床重要；
- 跨时间/扰动稳定。

**支持条件：** 综合顺序在 matched TPF 下优于 easy-first、hard-first、visual-only。  
**否证条件：** 复杂分数不如单一 NLL，说明额外信号噪声大于收益。

### H7：span-level 顺序优于 subword-level 顺序

**支持条件：** span-level 方法显著改善否定、左右侧、程度和实体完整性，同时减少跨 token 轨迹冲突。  
**否证条件：** span 解析误差抵消收益，或 block=8 下 span 映射过于粗糙。

### H8：静态教师顺序存在 off-policy 上限

**假设：** 随学生更新，最优轨迹会变化；定期使用学生真实 rollout 做教师重排或自蒸馏会进一步提升。  
**支持条件：** on-policy refresh 在固定总训练 FLOPs 下优于静态 trajectory。  
**否证条件：** rollout 噪声导致训练不稳定或成本收益比过低。

---

## 4. 文献定位与本工作的差异

| 工作 | 核心做法 | 对本项目的直接启示 |
| :--- | :--- | :--- |
| Mask-Predict / MaskGIT | 随机 mask 训练，按置信度迭代补全 | 说明 confidence-first 是经典但启发式的基础策略 |
| DiffusionVL | block 间因果、block 内双向扩散 | 我们的可执行轨迹首先是 block-local |
| d3LLM | 从 diffusion teacher 的实际 rollout 提取 pseudo-trajectory，并做课程式噪声/窗口训练 | 直接支持“只蒸馏顺序、不蒸馏教师文本”的思路，但采样代价高 |
| TRIMS | 一次 AR teacher-forcing 得到 token NLL，分桶后做 hard-to-easy 轨迹 mask | 是最重要的低成本 baseline；同时提示 hard-first 可能优于 easy-first |
| dParallel | certainty-forcing，使多个 token 更快达到高置信 | 提示仅调整 mask 之外，还可以直接监督置信度收敛 |
| SAS | 冻结 denoiser，学习轻量 order policy，并沿学到的轨迹继续微调 | 说明最优顺序不必等于任何固定启发式，顺序可以被优化 |
| SWD | 使用跨去噪步骤的预测稳定性，避免过早 unmask 不稳定 token | 支持把 temporal stability 加入医学轨迹分数 |
| dOPSD | 从学生自己的真实去噪轨迹取 later-step privileged teacher；随机重 mask 会偏离真实推理路径 | 支持第二阶段 on-policy refresh，并要求训练状态必须 path-consistent |
| MAIRA-2 / CheXagent | 胸片领域的强报告生成/解释模型 | 可作为医学内容教师或 span-level 共识教师，但需先审计调度效用 |
| RadGraph / GREEN / RadFact / RaTEScore | 临床实体、关系和错误导向的报告评价 | 可同时用于 span 构造、临床重要度和主评价指标 |

### 4.1 可能的论文新意

本项目不应只做“TRIMS 加一个 image score”。更完整的贡献可以是：

1. 首个面向医学 block-diffusion VLM 的视觉—临床轨迹监督；
2. 将 teacher schedule 与 hard-token exposure 解耦的双轴训练；
3. 使用 clinical span 而非 subword token 作为调度单位；
4. 以 value-of-reveal、视觉依赖和时间稳定性构造 safe-and-useful order；
5. 用临床质量—并行度曲线，而非单点 BLEU/TPS，评价医学 dVLM。

---

## 5. 方法族定义

### 5.1 统一符号

对一条样本：

```text
I: 胸片图像或多视图图像
x: 指令 / prompt
y = (y_1, ..., y_L): 参考报告 token
b(i): token i 所在 DiffusionVL block
G = {g_1, ..., g_M}: 临床 span 集合
r_g: span 在对应 block 内的期望解码 rank
w_g: span 的训练暴露/损失权重
```

### 5.2 必须保留的基线

#### B0 — `RND-BD3LM`

官方 random BD3LM mask，不使用 trajectory。

#### B1 — `BKT-RND`

随机把 token/span 分到 K 个 bucket，再用和主方法完全相同的 path mask。

用途：隔离“轨迹状态结构”与“教师排序信息”的贡献。

#### B2 — `LANG-EASY`

语言教师高置信 token 先解：

```text
early_score_g = mean(log p_T(y_i | I, x, y_<i))
```

#### B3 — `LANG-HARD`

语言教师低置信 / 高 NLL span 先解，作为 TRIMS-like hard-first baseline：

```text
early_score_g = mean(-log p_T(y_i | I, x, y_<i))
```

注意：B2、B3 都是 pseudo-order，不是教师真实 diffusion rollout。

### 5.3 原始视觉假设组

#### M1 — `VIS-DELAY`

```text
early_score_g = z(confidence_g) - lambda_v * z(visual_dependence_g)
```

高视觉依赖 span 更晚。

#### M2 — `VIS-ANCHOR`

```text
early_score_g = z(confidence_g) + lambda_v * z(visual_dependence_g)
```

高视觉依赖 span 更早。

M1 与 M2 应作为平级竞争假设，而不是把 M2 仅当作“反向消融”。

### 5.4 教师真实/伪轨迹组

#### M3 — `T-PATH`

若教师为 diffusion VLM：

1. 固定 ground-truth 长度和 block size；
2. 令教师每一步只 unmask 一个位置；
3. 记录 block 内真实选择顺序；
4. 不使用教师生成文本，只把位置顺序应用到 ground-truth 报告；
5. 用教师中间 mask state 训练学生。

若教师为 AR VLM，则不能称作真实 path，只能使用 NLL 或以下 counterfactual utility 构造伪轨迹。

### 5.5 推荐主方法：Clinically Grounded Teacher Scheduling（CGTS）

CGTS 不把“最难”或“最容易”直接等同于“最该先解”，而是选择 **安全且有用的临床锚点**。

#### 5.5.1 语言难度

```text
difficulty_g = mean_i[-log p_T(y_i | I, x, y_<i)]
```

#### 5.5.2 视觉依赖

推荐用多反事实均值：

```text
VD_g = mean_i[
  log p_T(y_i | I, x, context)
  - E_{I_cf} log p_T(y_i | I_cf, x, context)
]
```

其中 `I_cf` 从以下集合采样：

- null/zero visual embedding；
- 同 view 错配 CXR；
- 均值图或均值 embedding；
- 轻度扰动图。

black image 仅作为一个 ablation。

#### 5.5.3 临床重要度

由 RadGraph/规则映射得到：

```text
criticality_g =
  w_entity_type
  + w_negation
  + w_laterality
  + w_severity
  + w_rare_finding
  + w_support_device
```

建议优先级：

```text
关键阳性 finding / 关键否定 / laterality
> 程度、解剖部位、设备位置
> 一般描述
> 模板和标点
```

#### 5.5.4 Value of Reveal（推荐的教师顺序信号）

对当前 block state `s` 和候选 span `g`：

```text
VoR(g | s)
  = NLL_T(remaining gold tokens | s)
  - NLL_T(remaining gold tokens | s with gold span g revealed)
```

直觉：

> 如果先揭示 span `g` 能显著降低其余位置的不确定性，那么它是有用的早期锚点。

该信号直接评价顺序效用，比只看自身 confidence 更贴近最终目标。

#### 5.5.5 时间/扰动稳定性

```text
instability_g = mean JS(
  p_T(. | state_t, position g),
  p_T(. | state_{t+1}, position g)
)
```

或在不同图像轻微扰动、不同教师、不同 dropout pass 之间计算 JS/variance。

高 instability 表示不应过早提交。

#### 5.5.6 Safe-and-Useful early score

```text
early_score_g =
    lambda_u * z(VoR_g)
  + lambda_v * z(VD_g)
  + lambda_c * z(criticality_g)
  + lambda_p * z(confidence_g)
  - lambda_s * z(instability_g)
```

其中：

- 高 `VoR`：先解后可帮助更多 token；
- 高 `VD`：更受图像支持；
- 高 `criticality`：临床价值高；
- 高 `confidence`：过早提交风险低；
- 高 `instability`：推迟。

这比“视觉一律延后”或“困难一律提前”更符合医学报告生成。

### 5.6 双轴训练：解码顺序与困难暴露分离

#### 5.6.1 顺序轴

由 `early_score_g` 决定 `r_g`。

#### 5.6.2 暴露轴

困难、高视觉依赖、临床关键 span 可获得更高 loss 权重：

```text
w_g = clip(
  1
  + alpha_d * z(difficulty_g)
  + alpha_v * z(VD_g)
  + alpha_c * z(criticality_g),
  w_min,
  w_max
)
```

每个 batch 内归一化：

```text
mean(w_g over valid report spans) = 1
```

这样可以实现用户原始动机：

> 高频训练真正困难和高风险子问题，但不强迫这些子问题一定晚解。

### 5.7 Path-consistent 三段式 mask

对每个 block 的局部 rank `r_g ∈ {0, ..., K-1}`，随机采样 stage `k`：

```text
Past/context:   r_g < k
Frontier:       r_g = k
Future:         r_g > k
```

推荐第一版：

```text
p_mask_context  = 0.05
p_mask_frontier = 1.00
p_mask_future   = 0.95
```

推荐 loss：

```text
L =
  1.0 * L_frontier
  + alpha_future * L_future
  + alpha_context * L_context_dropout
```

初始值：

```text
alpha_future = 0.25
alpha_context = 0.10
```

对照：

- `all-masked-loss`：所有 masked token 同权；
- `frontier-only-loss`：只训练当前 frontier；
- `hybrid-loss`：上式。

重要：对不同方法必须匹配每个样本/每个 block 的 mask 数量分布，避免把更多 target token 当成方法收益。

### 5.8 直接顺序监督：Teacher Order Rank Loss

为了让官方 confidence-based inference 更直接地复现教师顺序，可在 CE 外增加 rank loss。

对同一 block 中教师要求 `g_a` 早于 `g_b` 的 pair：

```text
q_g = mean_i p_theta(y_i | state)
L_rank = max(0, margin - q_{g_a} + q_{g_b})
```

也可用 listwise 分布：

```text
P_T(g) ∝ exp(-rank_T(g) / tau_T)
P_S(g) ∝ exp(q_g / tau_S)
L_rank = KL(P_T || P_S)
```

总损失：

```text
L_total = L_BD3LM_weighted + lambda_rank * L_rank
```

必须消融：

- trajectory mask only；
- rank loss only；
- trajectory mask + rank loss。

### 5.9 On-policy 轨迹刷新

静态教师排序训练若有效，再进入第二阶段：

1. 使用当前学生在训练样本上生成真实 diffusion trajectory；
2. 记录每个 block 的实际中间状态；
3. 由教师对学生剩余位置进行重评分，或使用学生后续更完整状态作为 privileged teacher；
4. 只保留临床验证通过或高质量 rollout；
5. 每 `N` 个 epoch / `M` 个 step 更新一部分 trajectory cache；
6. 控制 on-policy 数据占比，初始建议 10%–25%。

该阶段命名：

```text
CGTS-OP
```

它是高潜力但高复杂度的扩展，不应作为第一轮实现。

---

## 6. 教师模型设计与选择

### 6.1 Tier A：同家族 AR 教师，优先推荐

候选：

```text
Qwen2.5-VL-7B-Instruct
→ 在同一 MIMIC-CXR train split 上做标准 AR report SFT
```

优点：

- 与学生 tokenizer 一致；
- 图像 processor 和输出风格接近；
- token/span 映射最简单；
- 便于做 matched-architecture 对照；
- 可直接提供 teacher-forced NLL 和视觉反事实分数。

局限：

- 不是实际 diffusion trajectory；
- 报告能力可能不如专用 CXR 模型；
- 左到右偏好可能影响难度估计。

### 6.2 Tier B：医学专用外部教师

候选：

- MAIRA-2；
- CheXagent；
- 其他在固定 validation 上验证过的 CXR report VLM。

建议只在 **clinical span level** 使用，避免 tokenizer 不一致。

外部教师不能因为“医学专用”就直接被视为权威，必须在本项目 split 上测：

- report quality；
- token/span calibration；
- image-swap sensitivity；
- order utility；
- order stability。

### 6.3 推荐：调度教师与临床教师分工

不要强迫同一个教师同时承担“生成内容正确”和“顺序最优”两种职责。更稳妥的双教师设计是：

```text
Schedule teacher
  = 同家族 DiffusionVL 的真实 one-token rollout，或同家族 AR teacher 的伪轨迹
  → 负责 path utility、confidence、instability 和 block-local rank

Clinical teacher
  = MAIRA-2 / CheXagent / RadGraph-based verifier
  → 负责 span 正确性、临床重要度、否定/左右侧/程度一致性
```

融合时只让临床教师校正或过滤调度信号：

```text
final_order_score_g
  = schedule_utility_g
  + lambda_c * clinical_criticality_g
  - lambda_e * clinical_error_risk_g
```

这样能够体现“权威教师”的医学价值，同时避免把强内容模型误当成天然的 diffusion scheduler。该设计应与单教师方案做消融。

### 6.4 Tier C：教师共识

对每个 clinical span 汇总多个教师：

```text
score_g = robust_mean(score_g^teacher_1, ..., score_g^teacher_m)
uncertainty_g = disagreement among teachers
```

只对高共识 pair 提供 rank supervision；低共识位置回退为 random 或学生 on-policy。

优点：鲁棒。  
缺点：离线打分成本高，必须单独报告 curation compute。

### 6.5 教师选择门槛

教师进入正式训练前，应达到：

```text
1. 临床质量不低于同家族 AR baseline；
2. block-local order utility 显著优于 random；
3. 多次运行的 Kendall τ / span agreement 稳定；
4. image-swap 后视觉相关 span 的分数显著下降；
5. 对正常与异常病例都不出现极端失衡。
```

若不满足，教师只能作为消融，不能作为主方法来源。

---

## 7. 数据协议

### 7.1 正式数据版本

正式实验使用：

- MIMIC-CXR 报告；
- MIMIC-CXR-JPG 图像；
- 官方 recommended split；
- study/patient 级严格隔离。

### 7.2 阶段化数据规模

| 阶段 | 数据规模 | 用途 |
| :--- | :--- | :--- |
| P0 | 300 | 工程 smoke、token 对齐、mask 诊断 |
| P1 | 3K–10K | 单 seed 方法筛选、方向验证 |
| P2 | 20K–50K | 稳定性和超参数缩小 |
| P3 | 全量 train | 正式论文主结果 |

禁止用 P0 结果选择“主方法”并直接宣称有效。

### 7.3 报告目标文本

第一篇实验建议固定一种目标，避免多因素混杂：

```text
FINDINGS + IMPRESSION
```

若 Findings 缺失：

- 可用 Impression-only；
- 需记录缺失类型；
- 不应把空 section 拼入目标。

另设独立消融：

- Impression-only；
- Findings-only；
- Findings + Impression。

### 7.4 图像输入

主实验建议 study-level 多图，若当前 loader 不稳定则分阶段：

1. 第一轮：单张 frontal；
2. 第二轮：frontal + lateral；
3. 同一 study 的所有图像必须在同一 split；
4. 报告不可复制到多个图像后跨 split。

### 7.5 文本清洗

保留：

- FINDINGS；
- IMPRESSION；
- 可选 COMPARISON。

默认不输入：

- indication/history；
- administrative text；
- 可能泄漏诊断的非影像信息。

若研究“带临床上下文报告”，必须作为单独实验。

### 7.6 临床 span 构造

推荐优先级：

1. RadGraph entity + relation；
2. 医学 NER + 规则合并；
3. noun phrase / dependency chunk；
4. 无法解析时回退到 word span；
5. 最后才是独立 subword token。

span 合并规则至少覆盖：

- negation + finding；
- uncertainty + finding；
- severity + finding；
- laterality + anatomy + finding；
- device + position；
- multi-token disease names。

---

## 8. 训练前必须完成的机制诊断

### 8.1 Teacher content audit

对固定 validation 子集输出：

```text
RadGraph F1
CheXbert micro/macro F1
GREEN or RadFact
RaTEScore
report length / repetition
```

### 8.2 Teacher order stability

每个样本运行 `R=4–8` 次：

- 固定温度，不同随机 seed；
- 轻微图像扰动；
- 可选多教师。

报告：

```text
block-local Kendall tau
Spearman rho
pairwise order agreement
span first-quartile agreement
```

### 8.3 Counterfactual order utility

对一个 block 的候选 span `g`，将 gold `g` 揭示给当前学生或教师，测量：

```text
Delta remaining NLL
Delta remaining clinical-span NLL
Delta top-1 correct count
Delta entropy
```

比较：

```text
random
language easy-first
language hard-first
visual-delay
visual-anchor
teacher path
CGTS / VoR
```

如果教师顺序在“无需训练”的 intervention test 中都没有收益，不应直接投入昂贵全量训练。

### 8.4 Mask exposure audit

对每个方法确认：

- 每样本 mask 数量分布一致；
- 每 block mask 数量分布一致；
- high/low bucket 的 context/frontier/future 比例符合设计；
- loss token 数一致或有明确归一化；
- clinical span 不出现大量内部 rank 冲突；
- path state 可由真实 inference trajectory 访问。

### 8.5 Off-path rate

定义：训练 mask state 中，有多少 masked/visible 位置不符合目标推理路径。

```text
off_path_rate = invalid_state_positions / valid_report_positions
```

主方法应显著低于独立随机重 mask。

---

## 9. 实验矩阵：分阶段而不是一次跑完

### 9.1 Phase A：最小科学验证

固定：

```text
model: DiffusionVL-Qwen2.5VL-7B
subset: 3K–10K official-train samples
block_size: 8
same steps / same global batch / same seed
inference: official low_confidence_static
```

| Run | Mask/order | 目的 |
| :--- | :--- | :--- |
| A0 | `RND-BD3LM` | 官方 baseline |
| A1 | `BKT-RND` | bucket/path 结构控制 |
| A2 | `LANG-EASY` | confidence-first |
| A3 | `LANG-HARD` | TRIMS-like hard-first |
| A4 | `VIS-DELAY` | 原始主假设 |
| A5 | `VIS-ANCHOR` | 竞争假设 |

Phase A 的目标不是 SOTA，而是回答：

```text
1. trajectory supervision 是否比 random 有价值？
2. hard/easy 哪个方向更合适？
3. visual-delay 和 visual-anchor 谁更符合 CXR？
```

### 9.2 Phase B：教师轨迹主结果

选择 Phase A 中最强的 1–2 个基础方法，再加入：

| Run | 方法 | 目的 |
| :--- | :--- | :--- |
| B0 | `RND-BD3LM` | 固定基线 |
| B1 | `LANG-HARD` 或 Phase A 最强 | 强低成本 baseline |
| B2 | `T-PATH` | 教师真实/伪轨迹 |
| B3 | `CGTS-MASK` | safe-and-useful path mask |
| B4 | `CGTS-RANK` | path mask + rank loss |
| B5 | `CGTS-DUAL` | rank/order + difficulty exposure 双轴 |

### 9.3 Phase C：高风险高收益扩展

| Run | 方法 | 条件 |
| :--- | :--- | :--- |
| C1 | multi-teacher consensus | 单教师已有效 |
| C2 | `CGTS-OP` | 静态教师有效且 rollout 可验证 |
| C3 | learned schedule head | rank loss 显示顺序可学 |
| C4 | multi-block trajectory | block-local 已证明，且愿意改 inference |

### 9.4 必须增加的 AR 对照

在同一数据和报告目标上训练：

```text
Qwen2.5-VL-7B-Instruct + standard AR SFT
```

用途：

- 判断扩散模型医学质量是否接近 AR；
- 评估速度优势是否以临床质量下降为代价；
- 作为同 tokenizer 的 teacher 候选；
- 避免只在 diffusion 方法内部自我比较。

### 9.5 外部医学模型的定位

MAIRA-2、CheXagent 等可报告为 reference models，但不能与本方法做不加说明的“同训练预算公平对比”。需明确：

- 预训练数据不同；
- 架构和图像编码器不同；
- 输入视图/临床上下文不同；
- 报告格式不同。

---

## 10. 训练配置与公平性

### 10.1 官方入口

```text
external/DiffusionVL/train/scripts/diffusionvl_qwenvl_finetune.sh
external/DiffusionVL/train/llava/train/train_mem.py
```

核心参数：

```text
--force_model_type diffusionvl_qwenvl
--enable_bd3lm True
--bd3lm_block_size 8
--use_conversation_mask False
--model_name_or_path <DiffusionVL checkpoint>
--vision_tower <DiffusionVL checkpoint>
```

mask 入口：

```text
external/DiffusionVL/train/llava/model/language_model/llava_diffusionvl_qwenvl.py
_apply_bd3lm_noise_embedding(...)
```

### 10.2 学习率起点

论文原始扩散微调可作为上限参考；医学继续训练建议从更保守设置开始：

```text
LLM / projector: 5e-6 to 1e-5
vision encoder:  1e-6 to 2e-6
```

首轮可冻结 vision encoder，正式实验至少做：

- frozen vision；
- unfreeze last N layers；
- full/near-full tuning。

### 10.3 必须匹配的量

不同方法间固定或记录：

```text
model checkpoint
training examples
optimizer steps
effective target tokens
mask-count distribution
global batch size
learning rate schedule
block size
precision
seed
image resolution
max sequence length
LoRA/full tuning setting
```

### 10.4 轨迹数据混合比例

为避免突然偏离原始 BD3LM 分布，建议 sweep：

```text
trajectory_mix ∈ {0.10, 0.25, 0.50, 1.00}
```

低成本首轮优先：

```text
0.10, 0.25
```

### 10.5 curriculum

若 trajectory 强度较大，可分阶段：

```text
warmup: random BD3LM
middle: random + trajectory mix
late: higher trajectory mix / rank loss
```

或逐步增加：

```text
mask ratio
frontier weight
rank-loss weight
on-policy data share
```

---

## 11. 评估协议

### 11.1 主评价原则

不能只报告单一推理设置。扩散模型天然位于质量—并行度曲线上，应 sweep：

```text
denoising steps
confidence threshold
parallel tokens per step
可选 dynamic threshold
```

### 11.2 主临床指标

建议预注册两个 co-primary：

1. `RadGraph F1` 或 RadFact clinical correctness/completeness；
2. `CheXbert macro/micro F1` 或关键 finding F1。

辅助临床指标：

- GREEN；
- RaTEScore；
- critical finding precision/recall；
- negation consistency；
- laterality accuracy；
- support-device position accuracy。

语言指标仅作辅助：

- BLEU；
- ROUGE-L；
- METEOR；
- BERTScore；
- CIDEr。

### 11.3 效率指标

必须同时报告：

```text
TPF: tokens per forward
TPS: tokens per second
wall-clock latency per report
number of forward passes
first-block latency
peak memory
average generated length
```

TPF 用于算法层公平比较；TPS/latency 用于实际系统表现。

### 11.4 Clinical Accuracy Under Parallelism（cAUP）

建议在论文中增加医学版本的质量—并行度面积：

```text
x-axis: TPF or forward-pass reduction
y-axis: normalized clinical quality
```

clinical quality 可由以下归一化平均构成：

```text
Q_clinical = mean(
  z(RadGraph F1),
  z(CheXbert F1),
  z(RadFact/GREEN)
)
```

主表仍应保留原始指标，cAUP 只作为统一汇总。

### 11.5 轨迹指标

#### Order agreement

```text
Kendall tau / Spearman rho
teacher vs student
within each block
```

#### Early clinical commit precision

在前 25%、50%、75% denoising steps 中已 unmask 的 clinical spans：

```text
precision of committed clinical spans
critical false-positive rate
```

#### Remaining uncertainty curve

每一步记录：

```text
remaining token NLL
remaining clinical-span NLL
entropy
number of correct committed tokens
```

#### Category reveal curve

绘制不同类别的 reveal-time survival curve：

- positive findings；
- negative findings；
- anatomy/laterality；
- severity；
- devices；
- function/style tokens。

#### Calibration

模型用于 unmask 的 confidence 必须评估：

```text
ECE
Brier score
confidence vs token correctness
confidence vs clinical-span correctness
```

### 11.6 matched-compute 对照

至少提供：

- matched denoising steps；
- matched TPF；
- matched wall-clock latency；
- matched clinical quality。

不能只选择对本方法最有利的一个阈值。

---

## 12. 统计规范

### 12.1 seeds

- 工程 smoke：1 seed；
- pilot：1–2 seeds；
- 正式主结果：至少 3 seeds。

### 12.2 置信区间

对 test study 做 paired bootstrap：

```text
1000–5000 bootstrap resamples
95% confidence interval
```

### 12.3 显著性

- 使用 paired bootstrap/permutation；
- 同一组 test samples 上比较；
- 多方法多指标时使用 Holm correction 或明确主指标，避免无控制的多重比较。

### 12.4 checkpoint 选择

只使用 validation 选择：

- 预先指定综合 clinical score；
- 或预先指定 RadGraph F1；
- test 只能在方案冻结后运行。

### 12.5 最小有意义提升

建议预注册：

```text
临床主指标绝对提升 >= 1.0 point
或
在临床质量下降 <= 0.5 point 时，TPF 提升 >= 20%
```

具体阈值可在 pilot 后、正式 full-data 前锁定。

---

## 13. Go / No-Go 决策门

### Gate 0：工程正确性

通过条件：

- loss 非 NaN；
- token 对齐正确；
- mask budget 匹配；
- trajectory 能一键关闭；
- 同 seed baseline 可复现。

### Gate 1：教师顺序有离线效用

通过条件：

- counterfactual reveal 的 remaining-NLL reduction 优于 random；
- order stability 可接受；
- 视觉分数对 image swap 敏感。

未通过：先修教师和分数，不进入大训练。

### Gate 2：3K–10K pilot 有一致方向

通过条件：

- 至少两个临床指标同向；
- 不仅 lexical metric 上升；
- 至少一个效率点改善；
- 无明显 critical false positive 增长。

### Gate 3：主方法是否值得 full data

只保留：

- random baseline；
- 最强低成本 baseline；
- 1–2 个教师方法；
- 必要消融。

不把所有 pilot 变体都跑全量。

### Gate 4：是否进入 on-policy / schedule head

条件：

- 静态教师 trajectory 已稳定优于 random；
- 学生 order agreement 与质量提升相关；
- rollout 生成和验证成本可控。

---

## 14. 风险清单与对应实验

| 风险 | 表现 | 对策 |
| :--- | :--- | :--- |
| 教师内容强但顺序无效 | teacher report 好，VoR 不优于 random | 先做 order utility audit |
| tokenizer/位置不匹配 | 外部教师 token rank 难映射 | 使用 clinical span 对齐 |
| visual score 被黑图 OOD 污染 | VD 极端、与临床实体无关 | 多反事实与 image-swap |
| 错误锚点过早锁定 | critical FP 增加 | stability/confidence gate，保留延后策略 |
| 轨迹与 block 约束冲突 | 全局排序无法执行 | block-local rank；multi-block 另立实验 |
| 顺序和 exposure 混淆 | 方法提升来自更多 loss token | 双轴分离、mask/target budget 匹配 |
| 只改 mask 但推理顺序不变 | Kendall τ 不变 | 加 rank loss / schedule head |
| 静态 teacher off-policy | 后期收益消失 | on-policy refresh |
| 医学 span 解析错误 | 否定/左右侧拆错 | RadGraph + 规则 + 人工审计样本 |
| 300 样本偶然性 | 指标剧烈波动 | 300 只做 smoke；正式用官方 split |
| 通用能力遗忘 | 普通图像能力下降 | 可选 5%–20% 通用数据 replay，单独报告 |
| 报告模板化 | BLEU 高、临床信息低 | clinical metrics、rare finding recall、重复率 |

---

## 15. 数据文件与 trajectory schema

### 15.1 建议文件

```text
data/mimic_cxr/
  diffusionvl_reportgen_train.json
  diffusionvl_reportgen_val.json
  diffusionvl_reportgen_test.json
  diffusionvl_reportgen_split.manifest.md

trajectories/mimic_cxr/
  teacher_scores_train.jsonl
  span_map_train.jsonl
  order_language_easy.jsonl
  order_language_hard.jsonl
  order_visual_delay.jsonl
  order_visual_anchor.jsonl
  order_teacher_path.jsonl
  order_cgts.jsonl
  trajectory_manifest.md
```

### 15.2 建议 schema

```json
{
  "example_id": "s50414267",
  "teacher": {
    "name": "qwen2.5vl7b_mimic_ar",
    "checkpoint_hash": "...",
    "score_version": "v1"
  },
  "answer_token_ids": [1, 2, 3],
  "blocks": [
    {
      "block_id": 0,
      "positions": [0, 1, 2, 3, 4, 5, 6, 7],
      "span_ids": [0, 0, 1, 1, 2, 3, 3, 4],
      "difficulty": [0.2, 0.2, 1.1, 1.1, 0.4, 1.8, 1.8, 0.1],
      "visual_dependence": [0.1, 0.1, 0.8, 0.8, 0.2, 1.3, 1.3, 0.0],
      "clinical_criticality": [0.0, 0.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.0],
      "value_of_reveal": [0.1, 0.1, 1.4, 1.4, 0.3, 0.8, 0.8, 0.0],
      "instability": [0.1, 0.1, 0.2, 0.2, 0.4, 0.8, 0.8, 0.0],
      "early_score": [0.1, 0.1, 1.6, 1.6, 0.2, 0.5, 0.5, 0.0],
      "rank_in_block": [5, 6, 0, 1, 4, 2, 3, 7],
      "exposure_weight": [0.8, 0.8, 1.5, 1.5, 1.0, 1.8, 1.8, 0.6]
    }
  ]
}
```

### 15.3 版本控制

trajectory manifest 至少记录：

```text
source data hash
split version
tokenizer hash
teacher checkpoint
teacher prompt
image counterfactual type
span parser version
score normalization scope
lambda values
bucket/rank construction
random seed
code commit
```

---

## 16. 代码接入规范

### 16.1 最小改动原则

官方代码保留在：

```text
external/DiffusionVL
```

本项目代码放在：

```text
DiffusionVLexer
```

可复制官方文件到本项目 patch 区，或使用小 patch；不直接大范围改写 upstream。

### 16.2 新增参数

```text
--trajectory_masking none|bucket_random|language_easy|language_hard|visual_delay|visual_anchor|teacher_path|cgts
--trajectory_path <jsonl>
--trajectory_unit token|span
--trajectory_block_local True
--trajectory_mix 0.25
--trajectory_match_budget True
--trajectory_context_mask_prob 0.05
--trajectory_future_mask_prob 0.95
--trajectory_frontier_loss_weight 1.0
--trajectory_future_loss_weight 0.25
--trajectory_exposure_weight True
--trajectory_rank_loss_weight 0.0
--trajectory_onpolicy_path <optional>
```

### 16.3 数据流

```text
Dataset
→ tokenization
→ answer-token alignment
→ block assignment
→ span-to-token mapping
→ load rank / exposure weights
→ collator
→ forward
→ _apply_bd3lm_noise_embedding(...)
→ weighted BD3LM loss + optional rank loss
```

### 16.4 回退开关

任何新 run 必须可通过：

```text
--trajectory_masking none
```

恢复官方 random baseline。

### 16.5 单元测试

至少增加：

```text
test_token_alignment.py
test_block_local_rank.py
test_span_mapping.py
test_mask_budget.py
test_path_state_validity.py
test_weight_normalization.py
test_random_fallback.py
```

---

## 17. 环境与运行规范

### 17.1 环境

```bash
conda create -n diffusionvl python=3.10 -y
conda activate diffusionvl
pip install -r DiffusionVLexer/requirements_diffusionvl.txt
```

关键版本：

```text
torch==2.6.0
torchvision==0.21.0
torchaudio==2.6.0
transformers==4.55.0
accelerate==1.10.1
pillow==10.4.0
requests==2.32.5
```

每台机器记录：

```bash
python -V
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
nvidia-smi
```

### 17.2 推理 smoke test

```bash
CUDA_VISIBLE_DEVICES=0 python DiffusionVLexer/inference_smoke_test.py \
  --model-path .models/DiffusionVL-Qwen2.5VL-7B \
  --device-map cuda:0 \
  --gen-length 32 \
  --steps 4
```

该测试只证明模型和 processor 可运行，不代表医学性能。

### 17.3 数据转换

```bash
python DiffusionVLexer/build_mimic_diffusionvl_json.py \
  --input data/mimic_cxr/reportgen.jsonl \
  --out data/mimic_cxr/diffusionvl_reportgen.json \
  --summary-out data/mimic_cxr/diffusionvl_reportgen.summary.json \
  --image-mode as_is
```

### 17.4 图像验证

```bash
python DiffusionVLexer/verify_diffusionvl_json.py \
  --json data/mimic_cxr/diffusionvl_reportgen.json \
  --image-folder . \
  --pil
```

### 17.5 路径

从：

```bash
cd external/DiffusionVL/train
```

启动时：

```text
PRETRAINED_CHECKPOINT="../../../.models/DiffusionVL-Qwen2.5VL-7B"
DATA_PATH="../../../data/mimic_cxr/diffusionvl_reportgen_train.json"
IMAGE_FOLDER="../../.."
OUTPUT_DIR="../../../outputs/diffusionvl"
```

---

## 18. 实验记录模板

每个 run：

```text
outputs/diffusionvl/<run_name>/
  run_manifest.md
  hypothesis_card.md
  train_command.sh
  train.log
  config_snapshot.json
  data_manifest.md
  trajectory_manifest.md
  teacher_audit.json
  checkpoints/
  eval/
    generation_config.json
    predictions.jsonl
    clinical_metrics.json
    efficiency_metrics.json
    trajectory_metrics.json
```

`hypothesis_card.md`：

```text
run_name:
hypothesis_id:
expected_mechanism:
primary_metric:
expected_direction:
falsification_condition:
comparison_runs:
```

`run_manifest.md`：

```text
run_name:
date:
host:
gpu:
conda_env:
git_commit:
official_diffusionvl_commit:
model_path:
teacher_path:
data_path:
image_folder:
split:
report_target:
trajectory_unit:
mask_strategy:
trajectory_path:
trajectory_mix:
score_lambdas:
block_size:
training_steps:
global_batch_size:
learning_rate:
vision_learning_rate:
rank_loss_weight:
seed:
notes:
```

---

## 19. 论文表格与图的预规划

### Table 1 — 主结果

```text
AR baseline
DiffusionVL random
best language trajectory
T-PATH
CGTS-MASK
CGTS-RANK / CGTS-DUAL
```

列：

```text
RadGraph
CheXbert
GREEN/RadFact
RaTEScore
BERTScore
TPF
TPS
latency
cAUP
```

### Table 2 — 顺序信号消融

```text
random bucket
easy-first
hard-first
visual-delay
visual-anchor
VoR only
CGTS full
```

### Table 3 — 方法组件

```text
span unit
visual dependence
clinical criticality
stability
VoR
rank loss
exposure weighting
```

### Figure 1 — 方法图

```text
image + report
→ clinical span parsing
→ teacher scoring
→ safe-and-useful order
→ block-local path state
→ weighted diffusion training
```

### Figure 2 — 机制图

- 不同类别 span 的 reveal-time survival curve；
- teacher/student order agreement；
- remaining clinical NLL 随 step 变化。

### Figure 3 — Clinical quality vs parallelism

多阈值/多 steps 下的 Pareto curve 和 cAUP。

### Figure 4 — 个案可视化

选择：

- 正常；
- 胸腔积液；
- 气胸；
- 肺水肿；
- 支持设备；
- laterality 错误高风险病例。

展示每一步被揭示的 clinical spans，而不是只展示最终报告。

---

## 20. 推荐执行顺序

### 立即执行

1. 用官方 split 生成 train/val/test manifest；
2. 把 300 样本明确标记为 smoke subset；
3. 写同家族 AR teacher 的 token NLL scorer；
4. 增加 span parser 和 span-to-token alignment；
5. 将 trajectory 改为 block-local；
6. 生成 `BKT-RND / LANG-EASY / LANG-HARD / VIS-DELAY / VIS-ANCHOR`；
7. 做 counterfactual order utility，不训练先验证方向；
8. 实现 path-consistent 三段式 mask；
9. 跑 5–10 step random 和 trajectory smoke；
10. 用 3K–10K 做 Phase A。

### Phase A 通过后

11. 训练/验证 AR CXR teacher；
12. 实现 VoR 和 stability；
13. 生成 `T-PATH / CGTS`；
14. 加 rank loss；
15. 跑 Phase B；
16. 冻结主方案与超参数；
17. 全量 MIMIC-CXR 正式训练；
18. 3 seeds + paired bootstrap；
19. 画临床质量—并行度曲线；
20. 若静态方法有效，再做 on-policy。

### 当前最重要的一步

```text
不是立刻训练四个大模型，
而是先证明教师顺序在 block-local counterfactual reveal test 中确实有用。
```

---

## 21. 预注册结论模板

### 若 CGTS 成功

可写：

> 通用 confidence-based decoding 在医学报告中倾向先处理语言模板 token，而忽略高价值视觉临床锚点。CGTS 使用经审计的教师信号，将视觉证据、临床重要性、信息增益和时间稳定性结合为 block-local 调度监督，并将解码顺序与困难 token 暴露解耦。结果表明，该方法在相同训练预算和推理并行度下提高临床事实正确性，并在质量—并行度曲线上形成更优 Pareto 前沿。

### 若 visual-delay 失败、visual-anchor 成功

不能写“原假设失败所以工作失败”，而应写：

> 医学视觉 token 的最优处理不是统一延后。高视觉依赖且稳定的 finding 更适合作为早期临床锚点，而高不稳定位置才需要延后。该结果促使我们从单轴 visual-delay 转向 safe-and-useful scheduling。

### 若教师顺序无收益

应检查：

1. 教师 order utility 是否本来就不优于随机；
2. 是否使用了全局排序而模型只能 block-local；
3. span/token 对齐是否错误；
4. inference confidence 是否没有受到训练影响；
5. 静态教师是否与学生路径不兼容；
6. clinical metric 是否与训练目标不一致。

---

## 22. 参考文献与实现依据

- DiffusionVL: Translating Any Autoregressive Models into Diffusion Vision Language Models. arXiv:2512.15713.
- d3LLM: Ultra-Fast Diffusion LLM using Pseudo-Trajectory Distillation. arXiv:2601.07568.
- TRIMS: Trajectory-Ranked Instruction Masked Supervision for Diffusion Language Models. arXiv:2604.00666.
- dParallel: Learnable Parallel Decoding for dLLMs. arXiv:2509.26488.
- Fast-dLLM v2: Efficient Block-Diffusion LLM. arXiv:2509.26328.
- Diffusion LLMs Can Do Faster-Than-AR Inference via Discrete Diffusion Forcing. arXiv:2508.09192.
- Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models. arXiv:2606.23567.
- Stability-Weighted Decoding for Diffusion Language Models. arXiv:2604.17068.
- dOPSD: On-Policy Self-Distillation for Diffusion Language Models. arXiv:2607.04428.
- Locally Confident, Globally Stuck: The Quality-Exploration Dilemma in Diffusion Language Models. arXiv:2604.00375.
- Mask-Predict: Parallel Decoding of Conditional Masked Language Models. arXiv:1904.09324.
- MaskGIT: Masked Generative Image Transformer. arXiv:2202.04200.
- MAIRA-2: Grounded Radiology Report Generation. arXiv:2406.04449.
- A Vision-Language Foundation Model to Enhance Efficiency of Chest X-ray Interpretation / CheXagent. arXiv:2401.12208.
- GREEN: Generative Radiology Report Evaluation and Error Notation. arXiv:2405.03595.
- RaTEScore: A Metric for Radiology Report Generation. arXiv:2406.16845.
- Style-Aware Radiology Report Generation with RadGraph and Few-Shot Prompting. arXiv:2310.17811.
- Token Imbalance Adaptation for Radiology Report Generation. arXiv:2304.09185.

---

## 23. 最终执行原则

- 先做可证伪的顺序效用测试，再做大规模训练；
- 把教师内容能力与教师调度能力分开评价；
- 把解码顺序与困难 token 暴露权重分开控制；
- 主轨迹必须尊重 DiffusionVL 的 block-local 可执行性；
- 医学报告优先 span-level，而非独立 subword-level；
- random、bucket-random、easy-first、hard-first 都必须保留；
- 不只评价最终文本，还要评价每一步的临床轨迹；
- 不只报告 TPS，还要报告 TPF 和临床质量—并行度曲线；
- 300 条只做工程验证，正式结论必须使用官方 split 和多 seed；
- 所有创新都要能通过开关退回官方 random baseline。
