"""BM25 定位（文献+章节 argmax）→ LLM 只判 0/1

用法:
  python rag_bm25_tinybert.py --eval 200        # 在 train 前 200 条上评估
  python rag_bm25_tinybert.py --limit 20        # 小样本试跑
  python rag_bm25_tinybert.py                   # 全量，输出 submission_bm25_tinybert.csv

LLM 后端按可用令牌自动选择（NVIDIA NIM → OpenRouter → DeepSeek），
连续失败的后端本轮停用；全部不可用时退回规则判定，仍能出提交。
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
CAND_K = int(os.environ.get("CAND_K", 100))       # BM25 候选数（定位取 top1，判定取前 CTX 条）
CTX = int(os.environ.get("CTX", 3))               # 送模型判定的段落数
EXCERPT = int(os.environ.get("EXCERPT", 1200))    # 每段送模型的字符数
WORKERS = int(os.environ.get("WORKERS", 8))
MAXTOK = int(os.environ.get("MAXTOK", 256))
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

SYSTEM_PROMPT = """You verify a statement against passages from scientific papers.
Return ONLY JSON: {"label": <0 or 1>}
- 1: a passage entails the statement (faithful paraphrase or summary)
- 0: no passage entails it, or the statement distorts numbers, quantifiers, negation, direction of effect, or scope"""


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


def load_sections(path="original_data.csv"):
    units = []          # (doc_id, section_name, text)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for name, text in parse_full_text(r["full_text"]):
                units.append((r["id"], name, text))
    return units


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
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

    def search(self, query_tokens, k):
        q = set(query_tokens)
        scores = [x for x in ((self.score_one(q, i), i) for i in range(self.N)) if x[0] > 0]
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


# ---------------- LLM 判定 ----------------
class Judge:
    BACKENDS = [
        ("nim", "https://integrate.api.nvidia.com/v1",
         os.environ.get("NIM_MODEL", "nvidia/nemotron-3.5-bolt-e4b"), "NVIDIA_API_KEY"),
        ("openrouter", "https://openrouter.ai/api/v1",
         os.environ.get("OR_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"), "OPENROUTER_API_KEY"),
        ("deepseek", "https://api.deepseek.com", DEEPSEEK_MODEL, "DEEPSEEK_API_KEY"),
    ]

    def __init__(self):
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
        m = re.search(r'"?label"?\s*[:=]?\s*"?([01])', txt, re.I)
        if m:
            return int(m.group(1))
        m = re.search(r"\b([01])\b", txt)
        return int(m.group(1)) if m else None

    def label(self, statement, passages):
        """passages: [(doc_id, section_name, text)] -> 0/1"""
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
                        messages=[{"role": "system", "content": SYSTEM_PROMPT},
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
        """API 不可用：数字缺失或否定错配判 0，否则 1"""
        text = " ".join(p[2] for p in passages)
        nums_missing = bool(set(re.findall(r"\d+(?:\.\d+)?", statement))
                            - set(re.findall(r"\d+(?:\.\d+)?", text)))
        neg = bool(re.search(r"\b(not|no|never|without|none|cannot)\b", statement.lower())) != \
              bool(re.search(r"\b(not|no|never|without|none|cannot)\b", text.lower()))
        return 0 if (nums_missing or neg) else 1


# ---------------- 主流程 ----------------
def locate(statement, units, bm25):
    """返回 (提交定位, 判定用段落)"""
    order = bm25.search(tokenize(statement), CAND_K)
    if not order:
        return units[0], [units[0]]
    return units[order[0]], [units[i] for i in order[:CTX]]


def run(items, units, bm25, judge, out_path, ckpt_path):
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
        best, ctx = locate(stmt, units, bm25)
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


def evaluate(units, bm25, judge, limit):
    train = pd_read_csv("train.csv")[:limit]
    hit = joint = labelok = 0
    for k, it in enumerate(train, 1):
        best, ctx = locate(it["ans"], units, bm25)
        gold = (it["review_id"], it["section_name"])
        label = judge.label(it["ans"], ctx)
        loc_ok = (best[0], best[1]) == gold
        hit += loc_ok
        labelok += int(it["label"]) == label
        joint += loc_ok and int(it["label"]) == label
        if k % 50 == 0:
            print(f"  {k}/{len(train)}  定位={hit / k:.3f} 判定={labelok / k:.3f} 端到端={joint / k:.3f}")
    n = len(train)
    print(f"\n[train {n} 条] 定位={hit / n:.3f} | 判定={labelok / n:.3f} | 端到端={joint / n:.3f}")


def pd_read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=int, default=0, help="在 train 前 N 条上评估")
    ap.add_argument("--limit", type=int, default=0, help="只跑 test 前 N 条")
    ap.add_argument("--out", default="submission_bm25_tinybert.csv")
    a = ap.parse_args()

    print("加载章节语料...")
    units = load_sections()
    bm25 = BM25([tokenize(t) for _, _, t in units])
    judge = Judge()
    print(f"章节 {len(units)} 个，BM25 取前 {CAND_K} 条，定位 top1，判定用前 {CTX} 条")

    if a.eval:
        evaluate(units, bm25, judge, a.eval)
    else:
        test = pd_read_csv("test.csv")
        if a.limit:
            test = test[:a.limit]
        run(test, units, bm25, judge, a.out, a.out + ".ckpt.jsonl")
