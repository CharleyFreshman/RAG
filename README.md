# 基于文献的事实验证（QASPER）— 技术报告

**任务**：给定文献库 `original_data.csv`（21841 个章节），对 test 中每条陈述输出
`review_id + section_name + label(1 真 / 0 伪)`。评分要求文献与章节全对，再看 label。

**成绩**：线上 0.794（榜单最高 0.95）。

## 方案

```
陈述 ──> 分词 ──> BM25 全库打分(21841 章节) ──> top1 即 review_id + section_name
       └─> 前 3 段原文 + 陈述 ──> LLM 只输出 {"label": 0/1} ──> submission_bm25_tinybert.csv
```

两段式：**定位交给检索，判定交给 LLM**。主文件 `rag_bm25_tinybert.py`，Vanda 上 8 并发跑完 1975 条去重陈述约 7 分钟。

## 结果

| 口径 | 定位 | 判定 | 端到端 |
|---|---|---|---|
| train 200 条 | 0.785 | 0.815 | 0.635 |
| test（线上） | — | — | **0.794** |

- 上下文条数：CTX=1 → 0.610，CTX=3 → **0.635**，CTX=5 → 0.620。
- 判定模型对比（同 100 条）：`nemotron-3.5-bolt-e4b` 0.670 / 0.5s 每条，优于 `ultra-550b` 0.650 / 25s 每条。
- 提交分布 label 0=1133 / 1=851（train 基准 503/497，模型偏保守）。

## 关键取舍

1. **定位不给 LLM**：让模型在 20 条候选里选编号时，它基本退化成选第 1 条，定位准确率仅 0.60，低于 BM25 全库 argmax 的 0.785。
2. **弃用 TinyBERT 重排**：cross-encoder 重排把 top1 压到 0.615，还不如纯 BM25（hit@20 0.83 但 top1 更差），顺带省掉 4.5s/条 的 CPU 开销和 `sentence-transformers` 依赖。
3. **LLM 只做二分类**：prompt 压到 4k 字符级，输出稳定可解析；不用 `response_format`（NIM 不支持），解析按 `label` 字段 → 首个 0/1 数字逐级降级。
4. **后端容错**：按 `NIM → OpenRouter → DeepSeek` 取第一个有令牌的后端；连续失败的后端本轮停用，避免逐条撞 401/429；全挂时回退「数字缺失 / 否定错配」规则判定，保证提交完整。
5. **续跑**：结果按陈述落 `*.ckpt.jsonl`，中断后重跑自动跳过已完成条目。

## 文件

| 文件 | 说明 |
|---|---|
| `rag_bm25_tinybert.py` | 当前方案：BM25 定位 + LLM 判定 + 续跑 + 后端容错 |
| `.tmp/rag_bm25.pbs` | Vanda 作业脚本（PBS，8 核，eval 200 + 全量） |
| `rag_fact_verify.py` / `rag_run_audit.py` / `rag_llm_api.py` | 早期版本：IDF 检索 + 多平台模型管线（train 1-400 端到端 0.728），保留作对照 |
| `train.csv` / `test.csv` / `original_data.csv` | 数据；`submission_bm25_tinybert.csv` 为当前提交 |

## 运行

```bash
# Vanda：令牌写 ~/rag/.env（chmod 600），pbs 内 set -a && . ./.env
NVIDIA_API_KEY=nvapi-xxx
OPENROUTER_API_KEY=sk-or-v1-xxx   # 可选，免费额度 50 次/天
DEEPSEEK_API_KEY=sk-xxx           # 可选，优先级最低

qsub ~/rag/.tmp/rag_bm25.pbs            # eval 200 + 全量
python -u rag_bm25_tinybert.py --limit 20 --out sub20.csv   # 小样本
python -u rag_bm25_tinybert.py --eval 200                   # 只评估
```

环境变量：`CAND_K`(候选数) `CTX`(判定上下文段数) `WORKERS` `EXCERPT` `MAXTOK` `NIM_MODEL`。

## 踩坑

1. **模型下架**：NIM 的 `nemotron-3-super-120b-a12b` 已 410 Gone；`/models` 列表不可信，必须实打实调一次。现可用：`nemotron-3.5-bolt-e4b`、`ising-calibration-1.5-31b`、`laguna-xs-2.1`。
2. **推理型模型烧 token**：`finish_reason=length` 且 `content=None` 说明预算全花在 reasoning 上（ultra-550b 需 2k+ tokens、25s 每条），做批量判定不合适。
3. **`{"match": 0}` 不是坏输出**：旧版把它当解析失败，40% 条目白重试三次后掉进规则回退，端到端被压掉约 20 个点；合法区间是 `1 <= match <= n`。
4. **环境变量按 shell 生效**：`set -a; . ./.env; set +a` 只对当前 shell 有效，手动跑脚本漏了这两步就会「无令牌」静默降级。
5. **词面检索已到顶**：金标约 8% 的文献不在语料中，定位上限约 0.92；与 0.95 的差距主要在判定侧（弱模型二分类 0.815）与长尾文献，再提分需语义向量检索 + 更强判定模型。
