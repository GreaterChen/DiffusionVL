# DiffusionVLexer 系统层面说明

> 目标读者：协助审查的师兄。  
> 文档目的：从系统工程角度说明当前 DiffusionVLexer overlay 是什么、放在 DiffusionVL fork 里怎么工作、哪些模块已经跑通、哪些模块只是后续计划。  
> 当前日期：2026-07-20。

## 1. 先说结论

当前项目不是重新实现 DiffusionVL，也不是已经完成医学微调。当前系统做的是一个 **最小可审查的轨迹抽取 overlay**：

```text
官方 DiffusionVL fork
+ DiffusionVLexer 工具层
-> 真实多模态 expanded-label 对齐
-> block-local teacher rollout 抽取
-> rollout JSONL 验证
-> 后续再接训练 hook
```

系统层面的核心原则是：

1. 不修改官方 `train/`、`eval/`、`llava/` 主代码路径；
2. 先把所有新逻辑放在 `DiffusionVLexer/`；
3. 只在真实 DiffusionVL 数据流上做 alignment 和 rollout；
4. 先用 synthetic fixture 做 1 条和 3 条样本验证；
5. Phase 2B 通过后，才考虑训练 hook。

## 2. 建议师兄先看什么

建议审查顺序如下。

### 2.1 先看系统文档

```text
DiffusionVLexer/senior_review_experiment_route.md
DiffusionVLexer/senior_system_overview.md
DiffusionVLexer/migrate_to_senior_diffusionvl_repo.md
```

三份文档分别回答：

| 文档 | 回答的问题 |
|---|---|
| `senior_review_experiment_route.md` | 研究路线是什么，哪些是已完成，哪些未完成 |
| `senior_system_overview.md` | 系统怎么组织，数据流和模块边界是什么 |
| `migrate_to_senior_diffusionvl_repo.md` | 如何把当前 overlay 放进师兄 DiffusionVL fork |

### 2.2 再看核心代码

```text
DiffusionVLexer/inspect_real_multimodal_alignment.py
DiffusionVLexer/extract_block_local_teacher_rollout.py
DiffusionVLexer/teacher_rollout_schema.py
DiffusionVLexer/validate_teacher_rollout.py
```

这四个文件是当前最重要的系统闭环。

### 2.3 最后看 schema 和 fixture

```text
DiffusionVLexer/trajectory_schema.py
DiffusionVLexer/span_to_token_mapping.py
DiffusionVLexer/block_local_parallelism.py
DiffusionVLexer/fixtures/block_local_ptd_demo_inputs.json
```

这些文件主要支撑 Phase 1 的离线 schema 和 synthetic demo。

## 3. 当前仓库结构

师兄 fork 的根目录本身就是官方 DiffusionVL：

```text
DiffusionVL/
  train/
  eval/
  docs/
  scripts/
  assets/
  README.md
```

我们新增的内容建议作为 overlay 放在根目录：

```text
DiffusionVL/
  DiffusionVLexer/
  tests/
  picture/
  diagnostics/
```

不要再套一层：

```text
DiffusionVL/external/DiffusionVL/
```

因为当前大项目里的：

```text
MedDiffScale/external/DiffusionVL/
```

等价于师兄 fork 的仓库根目录。

## 4. 系统模块划分

### 4.1 官方 DiffusionVL 层

位置：

```text
train/
eval/
docs/
```

作用：

- 提供官方 `load_pretrained_model`；
- 提供 `preprocess_qwen`；
- 提供 `prepare_inputs_labels_for_multimodal`；
- 提供 BD3LM block diffusion forward；
- 提供 vision tower 和 multimodal expansion。

当前原则：

```text
Phase 1 / Phase 2A / Phase 2B 不修改这一层。
```

### 4.2 DiffusionVLexer overlay 层

位置：

```text
DiffusionVLexer/
```

作用：

- 新增实验工具；
- 抽取真实对齐表；
- 抽取 block-local teacher rollout；
- 保存 schema JSONL；
- 验证 rollout 是否满足硬约束；
- 生成给师兄审查的文档和方法图。

这一层是目前主要开发区域。

### 4.3 Synthetic fixture 层

位置：

```text
DiffusionVLexer/fixtures/block_local_ptd_demo_inputs.json
```

作用：

- 不使用真实 MIMIC 报告；
- 用人工构造的英文 MIMIC 风格报告做系统验证；
- 覆盖 normal、effusion、pneumothorax、edema、support device 等情况；
- 至少包含一个故意跨 block 的 clinical span。

设计原因：

```text
先用可公开、可分享、可复现的 fixture 验证系统逻辑。
不在早期把 MIMIC 数据带进 GitHub。
```

### 4.4 Diagnostics 层

位置：

```text
diagnostics/diffusionvlexer/
```

作用：

- 保存 alignment summary；
- 保存 rollout summary；
- 保存 validator 输出；
- 为师兄提供轻量审查证据。

建议提交到 Git 的只应是小型 summary：

```text
*.summary.json
*.diagnostic.json
```

不建议提交大型 JSONL 或真实数据中间结果。

## 5. 系统数据流

当前系统的数据流是：

```text
synthetic fixture
  |
  v
conversation JSON
  |
  v
official preprocess_qwen
  |
  v
input_ids / labels
  |
  v
prepare_inputs_labels_for_multimodal
  |
  v
expanded inputs_embeds / new_labels
  |
  v
真实 expanded_sequence_position / block_id / position_in_block
  |
  v
eligible clinical target positions
  |
  v
block-local teacher rollout
  |
  v
rollout JSONL
  |
  v
validator
```

这个数据流里最关键的一点是：

```text
block_id 必须来自真实 expanded_sequence_position。
不能用 answer token ordinal // block_size 近似。
```

原因是图像 token 会被展开成大量视觉 feature positions，例如当前 fixture 中是 196 个视觉位置。报告 token 的真实位置会被整体后移。

## 6. Phase 2A：真实对齐系统

核心文件：

```text
DiffusionVLexer/inspect_real_multimodal_alignment.py
```

它做的事情：

1. 读取 synthetic fixture；
2. 调用官方 `preprocess_qwen`；
3. 调用真实 `prepare_inputs_labels_for_multimodal`；
4. 得到真实 `new_labels`；
5. 回填 Phase 1 中为空的 expanded positions；
6. 给每个 token 标注：
   - token role；
   - loss target；
   - trajectory eligibility；
   - block_id；
   - position_in_block；
   - semantic span fragment；
   - aligned EOS。

已验证结果：

```text
num_records = 3
image_feature_token_count = 196
all_validations_passed = true
```

这说明系统已经能在真实 DiffusionVL 多模态数据流中定位报告 token 和 block。

## 7. Phase 2B：teacher rollout 系统

核心文件：

```text
DiffusionVLexer/extract_block_local_teacher_rollout.py
DiffusionVLexer/teacher_rollout_schema.py
DiffusionVLexer/validate_teacher_rollout.py
```

固定定义：

```text
block_size = 8
tokens_per_step = 1
trajectory_unit = token
temperature = 0
state_update = gold_reveal
target_source = ground_truth
model.eval()
torch.no_grad()
```

每个 block 内的流程：

```text
1. 找到当前 block 内 eligible clinical target positions；
2. 将这些位置替换为 mask embedding；
3. 调用真实 DiffusionVL block forward；
4. 在当前仍 masked 的 eligible positions 中选 predicted-token confidence 最高的位置；
5. 记录 predicted token、predicted confidence、gold confidence、entropy、correctness；
6. 用 ground-truth token reveal 该位置；
7. 重复直到当前 block 内所有 eligible positions 都 reveal。
```

注意：

```text
teacher 预测 token 只用于记录。
状态更新写回的是 ground-truth token。
```

因此当前轨迹应称为：

```text
gold-conditioned block-local pseudo-trajectory
```

不要称为完全 free-running teacher trajectory。

## 8. 最新服务器运行状态

在师兄 fork 仓库目录：

```text
/home/linzx/repo_review/DiffusionVL
```

已经完成：

```bash
python -m py_compile \
  DiffusionVLexer/inspect_real_multimodal_alignment.py \
  DiffusionVLexer/extract_block_local_teacher_rollout.py \
  DiffusionVLexer/teacher_rollout_schema.py \
  DiffusionVLexer/validate_teacher_rollout.py
```

结果：

```text
py_compile 通过。
```

`pytest` 未运行成功，原因是环境未安装 pytest：

```text
No module named pytest
```

这不是代码错误。

Phase 2B 单样本已经运行成功：

```text
schema_version = diffusionvl_block_local_teacher_rollout.v1
num_records = 3
valid = true
issues = []
example = demo_normal
block_count = 3
eligible_token_count = 13
teacher_forward_count = 13
elapsed_s = 19.859
```

这说明：

```text
1 条 synthetic fixture 中有 3 个 block 产生 rollout；
13 个 eligible token 全部被逐步 reveal；
teacher forward 次数等于 eligible token 数；
schema validator 初步通过。
```

下一步应该再跑：

```bash
python DiffusionVLexer/validate_teacher_rollout.py \
  --jsonl diagnostics/diffusionvlexer/block_local_teacher_rollout.1.jsonl \
  --summary-out diagnostics/diffusionvlexer/block_local_teacher_rollout.1.validation.json
```

然后再跑三样本：

```text
--max-examples 3
```

## 9. 当前系统不包含什么

师兄审查时需要特别注意：以下内容不是当前系统已经完成的东西。

| 内容 | 当前状态 |
|---|---|
| 训练 hook | 未接入 |
| 修改 DiffusionVL forward/loss | 未做 |
| MIMIC-CXR 正式训练 | 未开始 |
| 临床指标评价 | 未开始 |
| visual support score | 未实现 |
| stability score | 未实现 |
| clinical importance exposure | 未接入真实训练 |
| RadGraph 自动抽取 | 未作为强依赖 |
| multi-block inference 修改 | 未做 |
| 全报告任意顺序解码 | 不属于当前方法 |

## 10. 系统层面建议

### 10.1 保持 overlay 与 upstream 分离

建议继续保持：

```text
DiffusionVLexer/ 新增工具
train/ 官方代码暂不修改
```

这样师兄审查时容易区分：

```text
哪些是官方 DiffusionVL
哪些是我们新增的实验逻辑
```

### 10.2 先把 Phase 2B 做成硬闭环

在进入训练前，建议先完成：

```text
max-examples=1 valid=true
max-examples=3 valid=true
determinism-check passed=true
```

只有这三个通过，后续训练 hook 才有可靠输入。

### 10.3 第一版训练只做最小对比

建议第一版训练只比较：

```text
RND vs BL-PTD
```

暂时不要把以下因素同时放进第一版：

```text
visual support
stability
clinical weight
span-level rank
rank loss
schedule head
RadGraph
```

否则如果结果变化，很难判断是哪一个因素起作用。

### 10.4 不要把 MIMIC 数据放进 Git

GitHub 里只放：

```text
synthetic fixture
summary json
方法图
代码
文档
```

不要放：

```text
MIMIC 原文报告
MIMIC 图像
大规模 JSONL 中间结果
模型权重
```

### 10.5 单独开 PR 或 branch 给师兄审查

建议 branch 名：

```text
linzx/diffusionvlexer-phase2
```

建议第一批 commit：

```text
Add DiffusionVLexer block-local teacher trajectory prototype
```

第一批 PR 不要混入训练 hook。先让师兄审：

```text
路径是否干净
schema 是否合理
Phase 2A 对齐是否可信
Phase 2B rollout 是否真的复用了 DiffusionVL block forward
```

## 11. 建议师兄重点问的问题

### 11.1 系统边界

- 当前系统是否真的没有修改官方 DiffusionVL 主路径？
- overlay 放在根目录是否合适？
- 是否需要将 `DiffusionVLexer` 改名为更正式的模块名？

### 11.2 数据流正确性

- Phase 2A 是否足够证明 expanded position 和 block_id 真实可靠？
- `labels != IGNORE_INDEX` 是否被正确区分为 clinical content、format token、aligned EOS？
- image feature expansion 是否正确进入位置计算？

### 11.3 rollout 正确性

- Phase 2B 是否真正是 block-local？
- teacher forward 是否保留了官方 block diffusion 行为？
- gold reveal 是否合理？
- selected position 是否确实是当前候选中的 argmax？
- aligned EOS 和 assistant format token 是否确实没有进入 reveal order？

### 11.4 后续训练可行性

- rollout JSONL 现在的字段是否足够训练 hook 使用？
- 后续训练应该改 mask state sampling，还是增加 rank loss？
- 第一版是否只做 RND vs BL-PTD？

## 12. 当前最小系统闭环

当前最小系统闭环应当是：

```text
1. synthetic fixture
2. real multimodal alignment
3. block-local teacher rollout
4. rollout validator
5. summary report
6. 师兄审查
```

当这个闭环稳定后，再进入：

```text
7. trajectory utility audit
8. training hook
9. MIMIC-CXR small-scale fine-tuning
10. clinical evaluation
```

## 13. 给师兄的一句话

这套系统当前不是完整训练方案，而是一个可审查的前置基础设施：

> 它先证明我们能在真实 DiffusionVL 多模态 expanded sequence 中定位临床 token，再用真实 block diffusion teacher 抽取 block-local reveal order。这个 order 通过 validator 后，才作为后续训练 hook 的输入。

如果这套前置基础设施本身不可靠，后面任何训练结果都没有解释力。因此当前阶段的审查重点应放在系统路径、对齐正确性和 rollout 约束，而不是急着看 MIMIC 训练结果。

