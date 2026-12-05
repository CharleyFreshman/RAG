# 文献级事实验证（QASPER）

给定一条陈述，从 21841 个论文章节中定位其来源（`review_id + section_name`），并判断其真伪（`label` 1 真 / 0 伪）。

## 方法

定位与判定解耦：

1. **定位**：BM25（`k1=0.8, b=0.5`，索引=段落正文 + 章节名×2）→ 文献分 = 段内最高分 + 0.2×标题摘要分 → 文献内段落 argmax。
2. **判定**：取 BM25 top-3 段落，每段保留与陈述词重合最高的 3 句，交 LLM 输出 `{"label": 0/1}`。

只判 0/1 而不让模型挑候选，是因为小模型在 20 个候选里选编号会退化成选第 1 条（定位 0.60），不如检索直接 argmax（0.85）；判定上下文压到聚焦句后，弱模型对 paraphrase 的漏判显著减少。

## 结果（线上）

| 版本 | 定位 | 判定 | 线上 |
|---|---|---|---|
| IDF + 规则标签 | 0.78 | 0.63 | 0.701 |
| BM25 + LLM（整段上下文） | 0.85 | 0.79 | 0.794 |
| BM25 + 标题摘要先验 + 句子聚焦 | 0.85 | 0.86 | **0.852** |

线上分与 label 准确率高度一致（定位从 0.78 提到 0.85 只换来 0.09，判定从 0.63 提到 0.86 换来 0.15），**瓶颈在判定模型**：免费档 4B 模型已到上限，换强模型是唯一还能大幅提分的单点。

## 文件

```
rag_bm25_llm.py     主方案（定位 + 判定 + 断点续跑 + 后端容错）
archive/            早期 IDF 检索与多平台 LLM 管线，仅作对照
original_data.csv   论文库（21841 章节）  train.csv / test.csv  标注与待预测
```

提交文件与中间产物统一放在本地 `csv/`，不入库。

## 运行

```bash
pip install openai
export NVIDIA_API_KEY=...                 # 任一 OpenAI 兼容端点均可，改 Judge.BACKENDS 即可

python rag_bm25_llm.py --eval 200         # 在 train 前 200 条上评估
python rag_bm25_llm.py                    # 全量，输出 csv/submission_bm25_llm.csv
```

环境变量：`CAND_K` 候选数、`CTX` 判定段数、`DOC_W` 标题摘要权重、`SENT`/`SENT_K`/`SENT_LEN` 句子聚焦、`WORKERS` 并发、`MAXTOK`、`NIM_MODEL`。

纯 CPU，8 并发下 1975 条去重陈述约 8 分钟。
