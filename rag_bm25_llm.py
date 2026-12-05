"""BM25 两阶段定位（文献 → 章节 argmax）→ LLM 只判 0/1

用法:
  python rag_bm25_llm.py --eval 200        # 在 train 前 200 条上评估
  python rag_bm25_llm.py --limit 20        # 小样本试跑
  python rag_bm25_llm.py                   # 全量，输出 csv/submission_bm25_llm.csv（csv/ 不入库）

定位：段落分最高者 + DOC_W × 标题摘要分 选文献，再在文献内取段落 argmax。
判定：前 CTX 段原文 + 陈述，LLM 输出 {"label": 0/1}。
后端：NVIDIA NIM → OpenRouter → DeepSeek，连续失败者本轮停用，全挂回退规则判定。
"""
import argparse
import ast
import csv
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

os.chdir(os.path.dirname(os.path.abspath(__file__)))
csv.field_size_limit(sys.maxsize)

TOKEN_RE = re.compile(r"[a-z0-9]+")
CAND_K = int(os.environ.get("CAND_K", 100))       # 判定上下文候选数
CTX = int(os.environ.get("CTX", 3))               # 送模型判定的段落数
DOC_W = float(os.environ.get("DOC_W", 0.2))       # 标题摘要分权重
EXCERPT = int(os.environ.get("EXCERPT", 1200))    # 每段送模型的字符数
WORKERS = int(os.environ.get("WORKERS", 8))
MAXTOK = int(os.environ.get("MAXTOK", 256))
PROMPT = int(os.environ.get("PROMPT", 1))
SENT = int(os.environ.get("SENT", 1))             # 1=判定上下文只送与陈述重合最高的句子
SENT_K = int(os.environ.get("SENT_K", 3))         # 每段取几句
SENT_LEN = int(os.environ.get("SENT_LEN", 600))   # 每段聚焦后字符上限
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPTS = {
    1: """You verify a statement against passages from scientific papers.
Return ONLY JSON: {"label": <0 or 1>}
- 1: a passage entails the statement (faithful paraphrase or summary)
- 0: no passage entails it, or the statement distorts numbers, quantifiers, negation, direction of effect, or scope""",
    2: """You verify a statement against passages from scientific papers.
Compare them on: numbers/dates/quantities, quantifiers (all/most/some), negation,
direction of effect (increase vs decrease), and scope (population, condition).
Return ONLY JSON: {"label": <0 or 1>}
- 1: some passage entails the statement exactly on all the above
- 0: the closest passage differs on any of them, or none is relevant""",
    3: """You verify a statement against passages from scientific papers.
The statement is usually a paraphrase of one passage; paraphrase is acceptable.
Return ONLY JSON: {"label": <0 or 1>}
- 1: a passage makes the same claim (same entities, numbers, direction of effect)
- 0: the closest passage differs in numbers, quantifiers, negation, direction or scope, or none is related""",
}


# ---------------- 语料 ----------------
def parse_full_text(ft):
    try:
        d = ast.literal_eval(ft)
    except Exception:
        return []
    names = d.get("section_name") or []
    paras = d.get("paragraphs") or []
    out = []
    for i, name in enumerate(names):
        p = paras[i] if i < len(paras) else []
        text = " ".join(p) if isinstance(p, list) else str(p or "")
        if name and text.strip():
            out.append((name, text))
    return out


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def focus(text, q, max_sent=2, max_len=600):
    """取与查询词重合最高的句子，压缩判定上下文"""
    sents = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sents) <= max_sent:
        return text[:max_len]
    pick = sorted(sorted(range(len(sents)), key=lambda i: -len(q & set(tokenize(sents[i]))))[:max_sent])
    out = " ".join(sents[i] for i in pick)
    return out if len(out) <= max_len else out[:max_len]


def load_corpus(path="original_data.csv"):
    units = []          # (doc_id, section_name, text)
    doc_text = []       # 标题 + 摘要，按文献出现顺序
    doc_pos = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            doc_pos[r["id"]] = len(doc_text)
            doc_text.append(f'{r["title"]} {r["abstract"]}')
            for name, text in parse_full_text(r["full_text"]):
                units.append((r["id"], name, text))
    return units, doc_text, doc_pos


class BM25:
    def __init__(self, docs_tokens, k1=0.8, b=0.5):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.doc_len = [len(t) for t in docs_tokens]
        self.avgdl = sum(self.doc_len) / max(self.N, 1)
        self.tfs = [Counter(t) for t in docs_tokens]
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score_one(self, q, i):
        tf = self.tfs[i]
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
        s = 0.0
        for t in q:
            f = tf.get(t)
            if f:
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + norm)
        return s


class Locator:
    """文献分 = 文献内段落最高分 + DOC_W × 标题摘要分；章节分仍用 section 文本"""

    def __init__(self, units, doc_text, doc_pos):
        self.units = units
        self.bm25 = BM25([tokenize(f"{u[2]} {u[1]} {u[1]}") for u in units])
        self.docbm = BM25([tokenize(t) for t in doc_text])
        self.doc_pos = doc_pos
        self.by_doc = [[] for _ in doc_text]
        for i, (did, _, _) in enumerate(units):
            self.by_doc[doc_pos[did]].append(i)

    def locate(self, statement):
        q = set(tokenize(statement))
        sec = [self.bm25.score_one(q, i) for i in range(self.bm25.N)]
        doc = [(max(sec[i] for i in idxs) + DOC_W * self.docbm.score_one(q, p)) if idxs else -1.0
               for p, idxs in enumerate(self.by_doc)]
        p = max(range(len(doc)), key=doc.__getitem__)
        inner = max(self.by_doc[p], key=sec.__getitem__)
        order = sorted(range(len(sec)), key=sec.__getitem__, reverse=True)[:CAND_K]
        ctx = [self.units[i] for i in order[:CTX]]
        if SENT:
            ctx = [(d, n, focus(t, q, SENT_K, SENT_LEN)) for d, n, t in ctx]
        return self.units[inner], ctx


# ---------------- LLM 判定 ----------------
class Judge:
    BACKENDS = [
        ("nim", "https://integrate.api.nvidia.com/v1",
         os.environ.get("NIM_MODEL", "nvidia/nemotron-3.5-bolt-e4b"), "NVIDIA_API_KEY"),
        ("openrouter", "https://openrouter.ai/api/v1",
         os.environ.get("OR_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"), "OPENROUTER_API_KEY"),
        ("deepseek", "https://api.deepseek.com", DEEPSEEK_MODEL, "DEEPSEEK_API_KEY"),
    ]

    def __init__(self, system_prompt):
        self.system = system_prompt
        self.backends = []
        try:
            from openai import OpenAI
        except ImportError:
            OpenAI = None
        for name, base, model, key in self.BACKENDS:
            k = os.environ.get(key, "").strip()
            if OpenAI and k:
                self.backends.append((name, model, OpenAI(api_key=k, base_url=base,
                                                          timeout=120, max_retries=0)))
        print(f"[judge] 后端顺序: {[b[0] for b in self.backends] or '无令牌，全部走规则判定'}")
        self.lock = threading.Lock()
        self.seen = set()
        self.dead = set()

    @staticmethod
    def _parse(txt):
        good = re.findall(r'"?label"?\s*[:=]?\s*"?([01])', txt, re.I)
        if good:
            return int(good[-1])
        nums = re.findall(r"\b([01])\b", txt)
        return int(nums[-1]) if nums else None

    def label(self, statement, passages):
        if not self.backends:
            return self._rule(statement, passages)
        body = "\n\n".join(f"[{i + 1}] {name}\n{text[:EXCERPT]}"
                           for i, (_, name, text) in enumerate(passages))
        user = f"Statement:\n{statement}\n\nPassages:\n{body}"
        for name, model, client in self.backends:
            if name in self.dead:
                continue
            for attempt in range(3):
                try:
                    resp = client.chat.completions.create(
                        model=model, temperature=0, max_tokens=MAXTOK,
                        messages=[{"role": "system", "content": self.system},
                                  {"role": "user", "content": user}],
                    )
                    got = self._parse(resp.choices[0].message.content or "")
                    if got is not None:
                        with self.lock:
                            if name not in self.seen:
                                self.seen.add(name)
                                print(f"[judge] {name} 生效")
                        return got
                    raise ValueError("输出无法解析")
                except Exception as e:
                    if attempt == 2:
                        with self.lock:
                            if str(e).startswith("输出无法解析"):
                                print(f"  [judge:{name}] 解析失败: {str(e)[:60]}")
                            else:
                                self.dead.add(name)
                                print(f"  [judge:{name}] 不可用，本轮停用: {str(e)[:60]}")
                    else:
                        time.sleep(2 + 4 * attempt)
        return self._rule(statement, passages)

    @staticmethod
    def _rule(statement, passages):
        text = " ".join(p[2] for p in passages)
        nums_missing = bool(set(re.findall(r"\d+(?:\.\d+)?", statement))
                            - set(re.findall(r"\d+(?:\.\d+)?", text)))
        neg = bool(re.search(r"\b(not|no|never|without|none|cannot)\b", statement.lower())) != \
              bool(re.search(r"\b(not|no|never|without|none|cannot)\b", text.lower()))
        return 0 if (nums_missing or neg) else 1


# ---------------- 主流程 ----------------
def run(items, locator, judge, out_path, ckpt_path):
    done = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    done[d["stmt"]] = d
                except Exception:
                    continue
        print(f"续跑：已有 {len(done)} 条缓存")

    lock = threading.Lock()
    fout = open(ckpt_path, "a", encoding="utf-8")

    def work(item):
        stmt = item["raw_input"]
        with lock:
            if stmt in done:
                return done[stmt]
        best, ctx = locator.locate(stmt)
        label = judge.label(stmt, ctx)
        rec = {"stmt": stmt, "review_id": best[0], "section_name": best[1], "label": label}
        with lock:
            done[stmt] = rec
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
        return rec

    t0 = time.time()
    unique = {it["raw_input"]: it for it in items}
    print(f"待核验 {len(unique)} 条去重陈述（原始 {len(items)} 条）")
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(work, unique.values()))
    fout.close()

    rows = []
    for it in items:
        r = done[it["raw_input"]]
        rows.append({"ID": it["ID"], "review_id": r["review_id"],
                     "section_name": r["section_name"], "label": r["label"]})
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ID", "review_id", "section_name", "label"])
        w.writeheader()
        w.writerows(rows)
    dist = Counter(r["label"] for r in rows)
    print(f"已写出 {out_path}（{len(rows)} 行，label 0={dist[0]} 1={dist[1]}，耗时 {time.time() - t0:.0f}s）")


def evaluate(locator, judge, limit):
    train = pd_read_csv("train.csv")[:limit]
    hit = joint = 0
    conf = Counter()
    dump = open(os.environ["DUMP"], "w", encoding="utf-8") if os.environ.get("DUMP") else None
    for k, it in enumerate(train, 1):
        best, ctx = locator.locate(it["ans"])
        gold = (it["review_id"], it["section_name"])
        pred = judge.label(it["ans"], ctx)
        truth = int(it["label"])
        loc_ok = (best[0], best[1]) == gold
        hit += loc_ok
        conf[(truth, pred)] += 1
        joint += loc_ok and truth == pred
        if dump:
            dump.write(json.dumps({"truth": truth, "pred": pred, "loc_ok": loc_ok,
                                   "stmt": it["ans"], "gold": list(gold),
                                   "pred_loc": [best[0], best[1]],
                                   "text": best[2][:1500]}, ensure_ascii=False) + "\n")
        if k % 50 == 0:
            print(f"  {k}/{len(train)}  定位={hit / k:.3f} 端到端={joint / k:.3f}")
    if dump:
        dump.close()
    n = len(train)
    label_acc = (conf[(0, 0)] + conf[(1, 1)]) / n
    print(f"\n[train {n} 条] 定位={hit / n:.3f} | 判定={label_acc:.3f} | 端到端={joint / n:.3f}")
    print(f"混淆: 真0判0={conf[(0, 0)]} 真0判1={conf[(0, 1)]} 真1判0={conf[(1, 0)]} 真1判1={conf[(1, 1)]}")


def pd_read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=int, default=0, help="在 train 前 N 条上评估")
    ap.add_argument("--limit", type=int, default=0, help="只跑 test 前 N 条")
    ap.add_argument("--out", default="csv/submission_bm25_llm.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    print("加载章节语料...")
    units, doc_text, doc_pos = load_corpus()
    locator = Locator(units, doc_text, doc_pos)
    judge = Judge(SYSTEM_PROMPTS[PROMPT])
    print(f"章节 {len(units)} 个 / 文献 {len(doc_text)} 篇，DOC_W={DOC_W} CTX={CTX} PROMPT=v{PROMPT}")

    if a.eval:
        evaluate(locator, judge, a.eval)
    else:
        test = pd_read_csv("test.csv")
        if a.limit:
            test = test[:a.limit]
        run(test, locator, judge, a.out, a.out + ".ckpt.jsonl")
