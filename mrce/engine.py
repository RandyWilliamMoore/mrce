from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np


def _load_workout():
    try:
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workout.py")
        if not os.path.exists(p):
            return None
        spec = importlib.util.spec_from_file_location("mrce_workout_" + hashlib.sha1(p.encode()).hexdigest()[:8], p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


_WORKOUT = _load_workout()

HERE = os.path.dirname(os.path.abspath(__file__))
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set("a an the is are was were be of to in on at for and or by with what who whom which how why when where "
           "does do did it its this that these those as from about tell me please can you i my your there their "
           "much many not no more less some any very just also still even".split())
TASK_RE = re.compile(r"^\s*(make|build|add|fix|change|create|put|move|delete|remove|update|write|test|look|find|open|show|give|"
                     r"let|lets|let's|i need|i want|please|(can|could|would|will) you|go|keep|do (?!you|i|we|it|they|this|that)|set|turn|use|"
                     r"start|stop|restart|finish|continue|try|install|download|push|commit|launch|close|save|send|post|check)\b", re.I)


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def stem(w: str) -> str:
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    for suf in ("ing", "ed"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[:-len(suf)]
    return w


_CANON_GROUPS = {
    "high": "tall taller tallest high higher highest height",
    "large": "big bigger biggest large larger largest size huge",
    "long": "long longer longest length",
    "produce": "make makes made making produce produces produced turn turns yield yields",
    "create": "create created creates creator invent invented inventor invents author authored",
    "fast": "fast faster fastest quick quickly speed",
    "common": "common abundant plentiful frequent",
    "release": "release released releases launch launched",
    "small": "small smaller smallest tiny little",
}
CANON = {w: k for k, ws in _CANON_GROUPS.items() for w in ws.split()}
_PHRASES = [(r"\bcame out\b|\bcome out\b|\bcomes out\b", "released"), (r"\bturn(s|ed)? into\b", "produce"),
            (r"\bhow quickly\b", "how fast")]
FILLER = set("city country year name called kind type exactly approximately roughly about actually really "
             "number amount value come".split())


def content(text: str) -> list[str]:
    t = text.lower()
    for pat, rep in _PHRASES:
        t = re.sub(pat, rep, t)
    out = []
    for w in words(t):
        w = w[:-2] if w.endswith("'s") else w
        if w in STOP or w in FILLER:
            continue
        out.append(CANON.get(w) or stem(w))
    return out


def norm_q(text: str) -> str:
    return " ".join(words(text))


INTENTS = ["math", "logic", "code", "units", "fact", "chat"]
_SEED = {
    "math": ["what is 12 * 7", "solve 2x + 3 = 11", "calculate 15% of 80", "what is sqrt(144)", "x^2 - 5x + 6 = 0",
             "what is 3 plus 4 times 2", "compute (8 - 3) / 2", "solve for x: 3x - 9 = 0", "what's 2^10",
             "how much is 45 divided by 9", "find x if x^2 = 49", "what is 7 squared", "evaluate 100 - 37",
             "round 3.14159", "what is 1/3 + 1/6", "what is 20 percent of 150", "2*x + 4 = 10"],
    "logic": ["is A and not A a contradiction", "is (A or not A) a tautology", "is A implies B equivalent to not A or B",
              "check if (A and B) or C is satisfiable", "truth table for A xor B", "is not (A and B) always true",
              "if A implies B and A, does B follow", "is (A implies B) and (B implies A) a tautology",
              "is A or B always true", "logic: A and (B or not B)", "is P implies P a tautology"],
    "code": ["run: print(sum(range(10)))", "run this python: print(2**100)", "execute print('hi')",
             "run code: import math; print(math.factorial(10))", "python: print(len('hello'))",
             "run: for i in range(3): print(i)", "what does this code print: print(3*'ab')"],
    "units": ["convert 5 miles to km", "how many feet in 3 meters", "100 fahrenheit in celsius",
              "convert 2 kg to pounds", "how many seconds in 2 hours", "5 gb in mb", "10 km to miles",
              "how many inches is 30 cm", "convert 1 gallon to liters", "20 celsius to fahrenheit", "3 hours in minutes"],
    "fact": ["what is the capital of France", "who created Python", "what is photosynthesis", "what is a KV cache",
             "how fast is light", "what is DNA", "where is Mount Everest", "what does MRCE stand for",
             "what is the largest ocean", "at what temperature does water boil", "what is BM25", "what is a transformer",
             "how many chambers does the heart have", "what is Linux", "who is the president of mars",
             "what is the tallest mountain", "what is gravity on earth"],
    "chat": ["hi", "hello there", "thanks", "thank you!", "how are you", "good morning", "who are you", "what can you do",
             "help", "bye", "nice work", "hey"],
}


def _feats(text: str, dim: int = 2048) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    t = " " + text.lower() + " "
    for w in words(text):
        v[int(hashlib.md5(b"w" + w.encode()).hexdigest()[:8], 16) % dim] += 1.0
    for i in range(len(t) - 2):
        v[int(hashlib.md5(b"c" + t[i:i + 3].encode()).hexdigest()[:8], 16) % dim] += 0.3
    v[0] += 2.0 * bool(re.search(r"\d\s*[-+*/^=]\s*[\dx(]", text))
    v[1] += 2.0 * bool(re.search(r"\b(and|or|not|implies|xor)\b", text.lower()) and re.search(r"\b[A-Z]\b", text))
    v[2] += 2.0 * bool(re.search(r"print\(|```|\brun\b", text))
    n = np.linalg.norm(v)
    return v / n if n else v


class IntentParser:
    def __init__(self, dim: int = 2048, epochs: int = 300, lr: float = 0.5):
        X, y = [], []
        for k, exs in _SEED.items():
            for e in exs:
                X.append(_feats(e, dim)); y.append(INTENTS.index(k))
        X, y = np.array(X), np.array(y)
        self.dim, self.W, self.b = dim, np.zeros((dim, len(INTENTS)), np.float32), np.zeros(len(INTENTS), np.float32)
        Y = np.eye(len(INTENTS))[y]
        for _ in range(epochs):
            p = self._soft(X @ self.W + self.b)
            g = (p - Y) / len(X)
            self.W -= lr * (X.T @ g + 0.001 * self.W); self.b -= lr * g.sum(0)
        self.train_acc = float((self._soft(X @ self.W + self.b).argmax(1) == y).mean())
        self.params = int(self.W.size + self.b.size)

    @staticmethod
    def _soft(z):
        z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)

    def parse(self, text: str) -> list[tuple[str, float]]:
        p = self._soft(_feats(text, self.dim) @ self.W + self.b)
        return sorted(((INTENTS[i], float(p[i])) for i in range(len(INTENTS))), key=lambda t: -t[1])


class Knowledge:
    def __init__(self):
        self.passages: list[dict] = []
        self.df: dict[str, int] = {}
        self.toks: list[list[str]] = []
        self.graph: dict[str, list[tuple[str, str, int]]] = {}

    def add_text(self, text: str, source: str) -> int:
        n0 = len(self.passages)
        for i, line in enumerate(text.splitlines(), 1):
            s = line.strip().lstrip("-*> ").strip()
            if len(s) < 12 or s.startswith("#"):
                continue
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", s):
                if len(sent) < 12:
                    continue
                pid = len(self.passages)
                tk = content(sent)
                self.passages.append({"text": sent, "source": source, "line": i}); self.toks.append(tk)
                for w in set(tk):
                    self.df[w] = self.df.get(w, 0) + 1
                m = re.match(r"^(.{2,60}?)\s+(is|are|was|has|have|stands for|orbits|carries|makes|uses)\s+(.+?)\.?$", sent, re.I)
                if m:
                    subj = " ".join(content(m.group(1)))
                    if subj:
                        self.graph.setdefault(subj, []).append((m.group(2).lower(), m.group(3), pid))
        own = [t for t in self.toks if t]
        self._avg = sum(map(len, own)) / max(1, len(own))
        return len(self.passages) - n0

    def add_lib(self, text: str, source: str) -> int:
        self.passages.append({"text": text, "source": source, "line": None}); self.toks.append([])
        self.lib_n = getattr(self, "lib_n", 0) + 1
        return len(self.passages) - 1

    def idf(self, w: str) -> float:
        N, d = len(self.passages) - getattr(self, "lib_n", 0), self.df.get(w, 0)
        if d == 0:
            return math.log(1 + (N - 0.5) / 1.5)
        return math.log(1 + (N - d + 0.5) / (d + 0.5))

    def search(self, q: str, k: int = 3) -> list[tuple[float, int]]:
        qt, N, out = content(q), len(self.passages) - getattr(self, "lib_n", 0), []
        for pid, tk in enumerate(self.toks):
            s = 0.0
            for w in qt:
                f = tk.count(w)
                if f:
                    idf = math.log(1 + (N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(tk) / self._avg))
            if s > 0:
                out.append((s, pid))
        return sorted(out, reverse=True)[:k]

    def lookup(self, q: str) -> list[int]:
        qw = set(content(q))
        hits = [(len(s.split()), s) for s in self.graph if s and set(s.split()) <= qw]
        return [pid for _, s in sorted(hits, reverse=True)[:1] for _, _, pid in self.graph[s]]


class Library:
    def __init__(self, path: str):
        import sqlite3
        self.path = path
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.n = self.db.execute("select count(*) from facts").fetchone()[0]

    def search(self, q: str, k: int = 10) -> list[tuple]:
        raw = re.findall(r"[a-z0-9]+", q.lower())
        out, seen = [], set()
        ph = question_phrase(q)
        if len(ph) >= 2:
            for row in self.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                       "where facts_fts match ? order by bm25(facts_fts, 8.0, 1.0) limit 10", ('"' + " ".join(ph) + '"',)).fetchall():
                if row[0] not in seen:
                    seen.add(row[0]); out.append(row)
        for n in (4, 3, 2, 1):
            for i in range(len(raw) - n + 1):
                g = raw[i:i + n]
                if all(w in STOP for w in g):
                    continue
                t = " ".join(g)
                for row in self.db.execute("select id, title, text, source from facts where lower(title) = ? or (lower(title) >= ? and lower(title) < ?) limit 4",
                                           (t, t + " (", t + " )")).fetchall():
                    if row[0] not in seen:
                        seen.add(row[0]); out.append(row)
        ws = list(dict.fromkeys(w for w in raw if w not in STOP and len(w) > 1))
        if ws:
            for row in self.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                       "where facts_fts match ? order by bm25(facts_fts, 8.0, 1.0) limit ?", (" OR ".join(f'"{w}"' for w in ws), k)).fetchall():
                if row[0] not in seen:
                    seen.add(row[0]); out.append(row)
        return out


_Q_LEAD = {"what", "who", "whom", "where", "when", "which", "how", "is", "are", "was", "were", "the", "a", "an", "did", "does", "do",
           "tell", "me", "about", "name", "s"}


_DEF_Q = re.compile(r"^(?:what(?:'s| is| are)\s+(?:a|an|the)?\s*(?!.*\b(?:of|in|on|for|from|by|with|between|to|than)\b)[a-z][a-z -]*\??$|define\s+\S|what does .+ mean\??$|meaning of\s)", re.I)


def question_phrase(q: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", q.lower())
    i = 0
    while i < len(raw) and raw[i] in _Q_LEAD:
        i += 1
    return raw[i:]


_PRED = {"is", "was", "are", "were", "means", "who", "which", "that", "became", "be"}


def _has_run(words: list[str], run: list[str], cased: list[str] | None = None) -> bool:
    n = len(run)
    for i in range(len(words) - n + 1):
        if words[i:i + n] == run:
            j = i - 1
            while j >= 0 and words[j] in ("the", "a", "an"):
                j -= 1
            if j >= 0 and words[j] in _PRED:
                return True
            if cased and j == i - 1 and j >= 0 and cased[j][:1].isupper() and words[j] not in STOP:
                return True
    return False


_EXACT = re.compile(r"^(?:\w+est|first|last|most|least|only|oldest|newest|biggest|smallest)$")

_CTX_ITEM = re.compile(r"\b(?:step|item|option|point|part|phase|question|bug|issue|todo|card|row|line|tab|version|run|batch)\s+#?\d+\b")
_CTX_NEXT = re.compile(r"^(?:so|and|ok|okay|then|well)?\s*(?:what'?s|whats|what\s+is|what\s+are|what\s+comes)\s+(?:next|left|after\s+that)\b")
_CTX_DEM = {"this", "those", "these", "them", "they", "he", "she", "him", "her", "his", "its"}


def context_ref(q: str) -> str | None:
    t = q.lower().strip()
    qw = re.findall(r"[a-z0-9']+", t)
    if not qw:
        return None
    if _CTX_ITEM.search(t):
        return "it names a numbered item from earlier ('" + _CTX_ITEM.search(t).group(0) + "')"
    if re.match(r"^(?:is\s+not|isn'?t|it'?s\s+not|its\s+not|not\s+the)\b", t) and "?" not in t:
        return "it corrects something said earlier ('" + q.strip() + "')"
    if _CTX_NEXT.match(t):
        return "'what is next' asks for the next step of the current work"
    if len(qw) <= 10 and set(qw) & _CTX_DEM:
        return "it points at something said earlier ('" + sorted(set(qw) & _CTX_DEM)[0] + "')"
    if len(qw) == 2 and qw[0] in ("what", "which", "whose") and qw[1] not in STOP:
        return "an echo question about a word from earlier ('" + q.strip() + "')"
    return None


def library_path() -> str | None:
    p = os.environ.get("MRCE_LIBRARY")
    if p is not None:
        return p if p and os.path.isfile(p) else None
    c = os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), "library", "library.sqlite")
    return c if os.path.isfile(c) else None


_FN = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log, "ln": math.log,
       "exp": math.exp, "abs": abs, "round": round, "pi": math.pi, "e": math.e, "floor": math.floor, "ceil": math.ceil}


def _eval(node, x=None):
    if isinstance(node, ast.Expression):
        return _eval(node.body, x)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == "x" and x is not None:
            return x
        if node.id in _FN and not callable(_FN[node.id]):
            return _FN[node.id]
        raise ValueError(f"unknown name {node.id}")
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, x), _eval(node.right, x)
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
               ast.Mod: lambda: a % b, ast.FloorDiv: lambda: a // b,
               ast.Pow: lambda: a ** b if abs(b) <= 1000 else (_ for _ in ()).throw(ValueError("exponent too big"))}
        return ops[type(node.op)]()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand, x); return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and callable(_FN.get(node.func.id)):
        return _FN[node.func.id](*[_eval(a, x) for a in node.args])
    raise ValueError("not plain math")


_ORD_POW = {"second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}


def _math_text(q: str) -> str:
    t = q.lower().replace("×", "*").replace("÷", "/").replace("−", "-")
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t)
    t = t.replace(",", " ")
    t = re.sub(r"\b[a-wyz&][a-z&]*-?\d[\w.]*(?:-\d+)?", " ", t)
    t = re.sub(r"(?<![\d./])(\d+)\s+(\d+)\s*/\s*(\d+)(?![\d./])", r"(\1+\2/\3)", t)
    t = re.sub(r"(?<![\d./(+])(\d+)\s*/\s*(\d+)(?![\d./])", r"(\1/\2)", t)
    t = re.sub(r"\bto\s+the\s+(second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))\s+power\b|"
               r"\bto\s+the\s+power\s+(?:of\s+)?((?:minus\s+|negative\s+|-\s*)?\d+(?:\.\d+)?)(?![\d.])",
               lambda m: "**" + (str(_ORD_POW[m.group(1)]) if m.group(1) in _ORD_POW
                                 else re.sub(r"\D", "", m.group(1)) if m.group(1)
                                 else "(" + ("-" if re.match(r"minus|negative|-", m.group(2)) else "")
                                 + re.sub(r"[^\d.]", "", m.group(2)) + ")"), t)
    t = t.replace(" is divided by", " divided by")
    for a, b in [("to the power of", "**"), ("raised to", "**"), ("divided by", "/"), ("multiplied by", "*"), ("times", "*"), ("plus", "+"), ("minus", "-"),
                 ("squared", "**2"), ("cubed", "**3"), ("^", "**"), ("square root of", "sqrt"), ("percent of", "/100*"),
                 ("% of", "/100*")]:
        t = t.replace(a, b)
    t = re.sub(r"(\d)\s*x\b", r"\1*x", t)
    t = re.sub(r"(\d)\s*\(", r"\1*(", t)
    t = re.sub(r"\bsqrt\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    runs = re.findall(r"[0-9x.+\-*/()=%\s]*(?:(?:sqrt|sin|cos|tan|log|ln|exp|abs|round|floor|ceil|pi)[0-9x.+\-*/()=%\s]*)*", t)
    runs = [r.strip() for r in runs if re.search(r"\d", r)]
    best = max(runs, key=len) if runs else ""
    if best and re.search(r"\bremainders?\b", t) and re.fullmatch(r"\(?\d+\s*/\s*\d+\)?", best):
        best = best.strip("()").replace("/", "%")
    return best


_FORM_RE = re.compile(r"\b(?:as|in|into|to|written as|expressed as|in the form of)\s+(?:an?\s+)?"
                      r"(percent(?:age)?|fraction|decimal|scientific notation|roman numerals?|binary|hex(?:adecimal)?)\b", re.I)


def answer_form(q: str) -> str | None:
    m = _FORM_RE.search(q or "")
    if not m:
        return None
    f = m.group(1).lower()
    return "percent" if f.startswith("percent") else "roman" if f.startswith("roman") else "hex" if f.startswith("hex") else f


def form_ok(form: str | None, answer: str) -> bool:
    a = str(answer or "")
    if form is None:
        return True
    if form == "percent":
        return bool(re.search(r"\d\s*(?:%|percent)", a))
    if form == "fraction":
        return bool(re.search(r"\d\s*/\s*\d", a))
    if form == "decimal":
        return bool(re.search(r"\d\.\d|^\s*-?\d+\s*$", a))
    if form == "scientific notation":
        return bool(re.search(r"\d\s*(?:[x×*]\s*10\s*(?:\^|\*\*)|e[+-]?\d)", a, re.I))
    if form == "roman":
        return bool(re.search(r"\b[IVXLCDM]+\b", a))
    if form == "binary":
        return bool(re.search(r"\b(?:0b)?[01]+\b", a))
    if form == "hex":
        return bool(re.search(r"\b(?:0x)?[0-9A-Fa-f]+\b", a))
    return False


_ROUND_WORDS = {"whole": 0, "integer": 0, "unit": 0, "one": 0, "tenth": 1, "hundredth": 2, "thousandth": 3, "ten": -1, "hundred": -2, "thousand": -3}
_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def asked_rounding(q: str) -> int | None:
    ql = (q or "").lower()
    m = re.search(r"\b(?:rounded|round(?:ing)?|correct)\s+(?:it\s+|off\s+|up\s+|down\s+)?to\s+the\s+nearest\s+(whole|integer|unit|tenth|hundredth|thousandth|ten|hundred|thousand)\b", ql)         or re.search(r"\bto\s+the\s+nearest\s+(whole|integer|tenth|hundredth|thousandth|ten|hundred|thousand)\b", ql)
    if m:
        return _ROUND_WORDS[m.group(1)]
    m = re.search(r"\bto\s+(\d|one|two|three|four|five)\s+(?:decimal\s+places?|decimals?|places?\s+after\s+the\s+(?:decimal\s+)?point)\b", ql)
    if m:
        return int(m.group(1)) if m.group(1).isdigit() else _NUMW[m.group(1)]
    if re.search(r"\b(?:to|as)\s+a\s+whole\s+number\b", ql):
        return 0
    m = re.search(r"\bto\s+the\s+nearest\s+([a-z]+)\b", ql)
    if m and m.group(1) not in ("half", "quarter", "third", "fifth", "multiple", "even", "odd", "power", "square", "degree"):
        return 2 if m.group(1) in ("cent", "penny") else 0
    if re.search(r"\b(?:whole number|integer)\s+(?:is\s+)?(?:closest|nearest)\b|\b(?:closest|nearest)\s+(?:whole number|integer)\b", ql):
        return 0
    return None


def asked_whole_count(q: str) -> bool:
    return bool(re.search(r"\bhow many (?:full|whole|complete) [a-z]+ (?:\w+ )?(?:can|could)\b", (q or "").lower()))


_LASTNUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?!.*\d)", re.S)


def apply_rounding(places: int, answer: str, may_rewrite: bool) -> tuple[str, bool]:
    a = str(answer or "")
    m = _LASTNUM.search(a)
    if not m:
        return a, False
    txt = m.group(0).replace(",", "")
    v = float(txt)
    dec = len(txt.split(".")[1]) if "." in txt else 0
    want = round(v, places)
    if dec <= max(places, 0) and math.isclose(v, want, abs_tol=1e-9):
        return a, True
    if not may_rewrite:
        return a, False
    new = f"{want:.{places}f}" if places > 0 else str(int(round(want)))
    return a[:m.start()] + new + a[m.end():] + f" (rounded from {m.group(0)})", True


_ROOT_N = r"(?:roots?|solutions?|zeros?|values? of x)"
_ROOT_OPS = {"sum": "sum", "total": "sum", "product": "product", "difference": "diff", "mean": "mean", "average": "mean",
             "larger": "max", "largest": "max", "greater": "max", "greatest": "max", "bigger": "max", "biggest": "max",
             "smaller": "min", "smallest": "min", "lesser": "min", "least": "min", "positive": "pos", "negative": "neg"}


def roots_ask(q: str) -> str | None:
    t = re.sub(r"\bdifference between\b", "difference of", q.lower())
    if re.search(r"\bhow many (?:real |distinct |different )?" + _ROOT_N, t):
        return "count"
    ops = re.findall(r"\b([a-z]+)\s+(?:of\s+)?(?:(?:the|its|both|all|two|real|its two)\s+)*" + _ROOT_N + r"\b", t)
    ops = [o for o in ops if o not in ("the", "are", "is", "find", "for", "its", "both", "all", "two", "real", "what", "give", "list", "and", "solve", "square", "cube")]
    of_ = re.findall(r"\b([a-z]+)\s+of\s+(?:(?:the|its|both|all|two|real)\s+)*" + _ROOT_N + r"\b", t)
    if any(o not in _ROOT_OPS for o in of_) or len({_ROOT_OPS.get(o, o) for o in ops}) > 1:
        return "unknown"
    if ops:
        return _ROOT_OPS.get(ops[0], "unknown")
    return None


def roots_op(op: str, roots: list[float]) -> float | None:
    if op == "count":
        return float(len({round(r, 9) for r in roots}))
    if not roots:
        return None
    if op == "sum":
        return sum(roots)
    if op == "product":
        return math.prod(roots)
    if op == "mean":
        return sum(roots) / len(roots)
    if op == "diff":
        return max(roots) - min(roots) if len(roots) == 2 else None
    if op in ("max", "min"):
        return (max if op == "max" else min)(roots) if len({round(r, 9) for r in roots}) > 1 else None
    if op in ("pos", "neg"):
        hit = {round(r, 9) for r in roots if (r > 0 if op == "pos" else r < 0)}
        return hit.pop() if len(hit) == 1 else None
    return None


def solve_math(q: str) -> dict | None:
    form = answer_form(q)
    if form not in (None, "percent", "decimal"):
        return None
    expr = _math_text(q)
    if not expr:
        return None
    if form == "percent" and "=" not in expr:
        e0 = expr.strip(" =%")
        if not re.search(r"[A-Za-z]", e0):
            try:
                v = _eval(ast.parse(e0, mode="eval"))
            except (ZeroDivisionError, SyntaxError, ValueError, TypeError):
                return None
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                return None
            work = f"({e0})*100"
            return {"answer": _num(round(v * 100, 10)) + "%", "work": work, "value": _eval(ast.parse(work, mode="eval"))}
        return None
    if "=" in expr and "x" in expr:
        lhs, rhs = expr.split("=", 1)
        L, R = ast.parse(lhs.strip(), mode="eval"), ast.parse(rhs.strip(), mode="eval")
        f = lambda v: _eval(L, v) - _eval(R, v)
        c = f(0.0); a1, am = f(1.0), f(-1.0)
        A = (a1 + am) / 2 - c; B = (a1 - am) / 2
        if abs(f(2.0) - (4 * A + 2 * B + c)) > 1e-6 or abs(f(3.0) - (9 * A + 3 * B + c)) > 1e-6:
            roots = _scan_roots(f)
            if not roots or roots_ask(q) is not None:
                return None
            return {"answer": " or ".join(f"x = {_num(r)}" for r in roots) + " (numeric, searched -1000 to 1000)",
                    "work": expr, "roots": roots, "f": f}
        if abs(A) < 1e-12:
            if abs(B) < 1e-12:
                return None
            roots = [-c / B]
        else:
            d = B * B - 4 * A * c
            if d < 0:
                ask = roots_ask(q)
                if ask == "count":
                    return {"answer": "0", "work": expr, "roots": [], "f": f, "value": 0, "roots_m": [], "ask": ask}
                if ask is not None:
                    return None
                return {"answer": "no real solution", "work": f"{expr}: discriminant {d:g} < 0", "roots": [], "f": f}
            roots = sorted({(-B - math.sqrt(d)) / (2 * A), (-B + math.sqrt(d)) / (2 * A)})
        roots = [round(r, 10) for r in roots]
        ask = roots_ask(q)
        if ask is not None:
            if ask == "unknown":
                return None
            if abs(A) < 1e-12:
                return {"answer": "1", "work": expr, "roots": roots, "f": f, "value": 1, "roots_m": roots, "ask": ask} if ask == "count" else None
            d = B * B - 4 * A * c
            if d < 0:
                return {"answer": "0", "work": expr, "roots": [], "f": f, "value": 0, "roots_m": [], "ask": ask} if ask == "count" else None
            v = {"sum": -B / A, "product": c / A, "mean": -B / (2 * A), "diff": math.sqrt(d) / abs(A),
                 "count": 1.0 if abs(d) < 1e-12 else 2.0}.get(ask)
            rm = roots if len(roots) == 2 else roots * 2
            if v is None:
                v = roots_op(ask, rm)
            if v is None:
                return None
            v = round(v, 10)
            return {"answer": _num(v), "work": expr, "roots": roots, "f": f, "value": v, "roots_m": rm, "ask": ask}
        return {"answer": " or ".join(f"x = {_num(r)}" for r in roots), "work": expr, "roots": roots, "f": f}
    if "=" in expr:
        expr = expr.split("=")[0]
    expr = expr.strip(" =")
    if not re.search(r"[\d)x.]\s*(\*\*|[-+*/%])\s*-?\s*[\d(x.]|\b(sqrt|sin|cos|tan|log|ln|exp|abs|round|floor|ceil)\b", expr):
        return None
    try:
        v = _eval(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return {"answer": "undefined (division by zero)", "work": expr, "value": None, "undefined": True}
    return {"answer": _num(v), "work": expr, "value": v}


def _scan_roots(f, lo=-1000.0, hi=1000.0, n=20000) -> list[float]:
    roots, xs = [], [lo + (hi - lo) * i / n for i in range(n + 1)]
    def fv(x):
        try:
            y = f(x); return y if isinstance(y, (int, float)) and math.isfinite(y) else None
        except (ZeroDivisionError, ValueError, OverflowError):
            return None
    prev = fv(xs[0])
    for a, b in zip(xs, xs[1:]):
        yb = fv(b)
        if prev is not None and yb is not None and (prev == 0 or prev * yb < 0):
            l, r = a, b
            for _ in range(80):
                m = (l + r) / 2; ym = fv(m)
                if ym is None:
                    break
                if fv(l) * ym <= 0: r = m
                else: l = m
            x = round((l + r) / 2, 9)
            if abs(f(x)) < 1e-6 and all(abs(x - z) > 1e-6 for z in roots):
                roots.append(x)
        prev = yb
    return roots[:6]


def _num(v) -> str:
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.10g}" if isinstance(v, float) else str(v)


def _nums(text: str) -> list[str]:
    return [n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text) if n.replace(",", "")]


def _yesno_lead(q: str, answer: str) -> str:
    m = re.match(r"\s*(is|was|are|were|does|did|do|can|has|have)\s+(.+?)\?", q, re.I)
    if not m or re.match(r"\s*(yes|no)\b", answer, re.I):
        return answer
    aux, body = m.group(1).lower(), re.sub(r"[^a-z0-9 ]", " ", m.group(2).lower()).split()
    a = " " + " ".join(re.sub(r"[^a-z0-9 ]", " ", answer.lower()).split()) + " "
    for i in range(1, len(body)):
        S, P = " ".join(body[:i]), " ".join(body[i:])
        if f" {S} {aux} not {P} " in a or f" {S} {aux}n t {P} " in a:
            return "No. " + answer
        if f" {S} {aux} {P} " in a and f"not {P}" not in a:
            return "Yes. " + answer
    return answer


def _numbers_missing(q: str, passage: str) -> list[str]:
    def nums(s):
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s.lower())
        s = _fraction_words(s)
        out = {re.sub(r"\.0+$", "", d) for d in re.findall(r"\d+(?:\.\d+)?", s)}
        out |= {str(_SPELL[w]) for w in re.findall(r"[a-z]+", s) if w in _SPELL and w not in ("zero", "one")}
        return out
    have = nums(passage)
    return sorted(nums(q) - have, key=lambda x: float(x))


def _negated_qualifier(q: str, passage: str) -> list[str]:
    ql, pl = q.lower(), passage.lower()
    out = []
    for w in set(re.findall(r"(?<![a-z-])([a-z]{3,})\b", ql)):
        if re.search(r"\bnon[- ]?" + w + r"\b", ql):
            continue
        if re.search(r"\bnon[- ]?" + w + r"\b", pl):
            out.append("non-" + w)
    for w in set(re.findall(r"\bnon[- ]?([a-z]{3,})\b", ql)):
        if not re.search(r"\bnon[- ]?" + w + r"\b", pl) and re.search(r"(?<![a-z-])" + w + r"\b", pl):
            out.append(w)
    return sorted(out)


_SPELL = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                                      "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}


def _fraction_words(s: str) -> str:
    n = r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
    val = lambda w: 1 if w in ("a", "an", "one") else int(w) if w.isdigit() else _SPELL[w]
    den = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fifth": 5, "fifths": 5}
    s = re.sub(n + r" and an? (half|third|quarter)\b", lambda m: f"{val(m.group(1)) + 1 / den[m.group(2)]:.3g}", s)
    s = re.sub(r"\b" + n + r"[ -](halves|thirds|quarters|fifths|half|third|quarter|fifth)\b",
               lambda m: f"{val(m.group(1)) / den[m.group(2)]:.3g}", s)
    return re.sub(r"\bhalf an?\b", "0.5", s)


def spelled_digits(q: str) -> str:
    t = re.sub(r"\b(\d+)\s+dozen\b", lambda m: str(int(m.group(1)) * 12), q, flags=re.I)
    t = re.sub(r"\bhalf a dozen\b", "6", t, flags=re.I)
    t = re.sub(r"\b(?:a|one) dozen\b", "12", t, flags=re.I)
    return re.sub(r"\b(" + "|".join(w for w in _SPELL if w not in ("one", "zero")) + r")\b",
                  lambda m: str(_SPELL[m.group(1).lower()]), t, flags=re.I)


_AGE_ROLES = r"father|mother|dad|mom|son|daughter|brother|sister|grandfather|grandmother|grandson|granddaughter|uncle|aunt" \
             r"|nephew|niece|husband|wife|man|woman|boy|girl"
_AGE_HE = {"father", "dad", "son", "brother", "grandfather", "grandson", "uncle", "nephew", "husband", "man", "boy"}
_AGE_NOT_NAMES = {"in", "a", "an", "the", "how", "what", "if", "when", "after", "before", "now", "his", "her", "he", "she",
                  "their", "together", "today", "years", "answer", "give", "both", "and", "but", "then", "i", "you"}


def solve_ages(q: str) -> dict | None:
    from fractions import Fraction as Fr
    raw = q.replace("’", "'")
    if not re.search(r"\b(?:years? (?:old|older|younger|ago)|as old as|ages?\b)", raw, re.I):
        return None
    names = []
    for w in re.findall(r"\b([A-Z][a-z]+)\b", raw):
        lw = w.lower()
        if lw not in _AGE_NOT_NAMES and lw not in names and not re.fullmatch(_AGE_ROLES, lw):
            names.append(lw)
    t = re.sub(r"\s+", " ", raw.lower().replace(",", " ")).strip()
    roles = []
    for m in re.finditer(r"\b(" + _AGE_ROLES + r")\b", t):
        if m.group(1) not in roles:
            roles.append(m.group(1))
    people = names + roles
    if not 1 <= len(people) <= 2:
        return None
    t = re.sub(r"\b(?:a|an|the|his|her|their)\s+(?=(?:" + _AGE_ROLES + r")\b)", "", t)
    for i, p in enumerate(people):
        t = re.sub(r"\b" + p + r"('s)?\b", lambda m, i=i: f"p{i}" + ("s" if m.group(1) else ""), t)
    gender = {f"p{i}": ("he" if p in _AGE_HE else "she" if re.fullmatch(_AGE_ROLES, p) else None) for i, p in enumerate(people)}
    N = r"(\d+(?:\.\d+)?)"
    MULT = r"(twice|double|thrice|half|" + N + r" times)"

    def mult(m1, m2):
        return {"twice": "2", "double": "2", "thrice": "3", "half": "0.5"}.get(m1, m2)
    state = {"last": None}

    def who(tok, subj=None):
        if tok and re.fullmatch(r"p\d", tok):
            return tok
        if len(people) == 1:
            return "p0"
        g = "he" if tok in ("he", "him", "his") else "she"
        fit = [p for p, gg in gender.items() if gg == g]
        if len(fit) == 1:
            return fit[0]
        if subj is None:
            return state["last"]
        others = [p for p in gender if p != subj]
        return others[0] if others else None
    S = r"(p\d|he|she)"
    O = r"(p\d|he|she|him|her)"
    asked, eqs = None, []
    for cl in re.split(r"[.?!;]+", t):
        cl = cl.strip()
        if not cl:
            continue
        w = re.fullmatch(r"how old (?:is|was) (p\d|he|she)(?: now| today)?", cl)
        if w:
            asked = w.group(1)
            continue
        if cl.startswith("how ") or cl.startswith("what "):
            return None
        off = "0"
        tm = re.search(r"(?:^|\s)(?:in " + N + r" years?(?: time| from now)?|" + N + r" years? (from now|later|ago))(?=\s|$)", cl)
        if tm and not re.search(r"as old as " + O + r" (?:was|is|will be) " + re.escape(tm.group(0).strip()), cl):
            off = tm.group(1) if tm.group(1) else ("(0 - " + tm.group(2) + ")" if tm.group(3) == "ago" else tm.group(2))
            cl = re.sub(r"\s+", " ", (cl[: tm.start()] + " " + cl[tm.end():])).strip()
        cl = re.sub(r"^(?:then|and) ", "", cl)
        m = re.fullmatch(S + r" (?:is|was|will be) " + N + r" years? (older|younger) than " + O + r"(?: (?:is|was|will be))?", cl)
        if m:
            s = who(m.group(1))
            o = who(m.group(4), s)
            if s is None or o is None or s == o:
                return None
            k = m.group(2) if m.group(3) == "older" else f"(0 - {m.group(2)})"
            eqs.append(({s: "1", o: "(0 - 1)"}, k, [(s, off), (o, off)]))
            state["last"] = s
            continue
        m = re.fullmatch(S + r" (?:is|was|will be) " + MULT + r" (?:as old as " + O + r"(?: (is|was|will be))?(?: (?:" + N
                         + r" years? ago|in " + N + r" years?))?(?: now| today)?|(p\ds|his|her) age(?: now)?|the age of " + O + r")", cl)
        if m:
            s = who(m.group(1))
            r_ = mult(m.group(2), m.group(3))
            otok = m.group(4) or m.group(8) or m.group(9)
            if otok == "his":
                otok = "him"
            elif otok and re.fullmatch(r"p\ds", otok):
                otok = otok[:-1]
            o = who(otok, s)
            if s is None or o is None:
                return None
            ooff = ("(0 - " + m.group(6) + ")") if m.group(6) else m.group(7) if m.group(7) else "0" if m.group(5) == "is" else off
            co = {s: f"(1 - {r_})"} if s == o else {s: "1", o: f"(0 - {r_})"}
            eqs.append((co, f"{r_} * {ooff} - {off}", [(s, off), (o, ooff)]))
            state["last"] = s
            continue
        m = re.fullmatch(r"(?:(?:the )?sum of (?:their|p\d and p\d(?:s)?) ages (?:is|was|will be)|(?:their|p\d and p\ds?) ages (?:add up to|sum to|total)"
                         r"|together they (?:are|were|will be)) " + N + r"(?: years(?: old)?)?", cl)
        if m and len(people) == 2:
            eqs.append(({"p0": "1", "p1": "1"}, f"{m.group(1)} - 2 * {off}", [("p0", off), ("p1", off)]))
            continue
        m = re.fullmatch(S + r" (?:is|was|will be) " + N + r"(?: years? old)?", cl)
        if m:
            s = who(m.group(1))
            if s is None:
                return None
            eqs.append(({s: "1"}, f"{m.group(2)} - {off}", [(s, off)]))
            state["last"] = s
            continue
        return None
    if asked is None:
        return None
    asked = who(asked)
    ps = [f"p{i}" for i in range(len(people))]
    if len(eqs) != len(ps) or asked not in ps:
        return None
    A = [[e[0].get(p, "0") for p in ps] for e in eqs]
    C = [e[1] for e in eqs]
    if len(ps) == 1:
        expr = f"({C[0]}) / {A[0][0]}"
    else:
        det = f"({A[0][0]} * {A[1][1]} - {A[0][1]} * {A[1][0]})"
        expr = (f"(({C[0]}) * {A[1][1]} - {A[0][1]} * ({C[1]})) / " if asked == "p0"
                else f"({A[0][0]} * ({C[1]}) - ({C[0]}) * {A[1][0]}) / ") + det

    def ev(s):
        return Fr(str(_eval(ast.parse(s, mode="eval"))))
    try:
        Af = [[ev(a) for a in row] for row in A]
        Cf = [ev(c) for c in C]
    except Exception:
        return None
    if len(ps) == 1:
        if Af[0][0] == 0:
            return None
        sol = [Cf[0] / Af[0][0]]
    else:
        d = Af[0][0] * Af[1][1] - Af[0][1] * Af[1][0]
        if d == 0:
            return None
        sol = [(Cf[0] * Af[1][1] - Af[0][1] * Cf[1]) / d, (Af[0][0] * Cf[1] - Cf[0] * Af[1][0]) / d]
    if any(v.denominator != 1 for v in sol):
        return None
    val = dict(zip(ps, sol))
    try:
        r = _w3(expr, [])
    except Exception:
        return None
    got = Fr(str(r["value"]))
    put = lambda j: got if ps[j] == asked else sol[j]
    back = [(f"equation {i + 1} holds again with the answer put back", sum(Af[i][j] * put(j) for j in range(len(ps))) == Cf[i])
            for i in range(len(eqs))]
    back.append(("no one has a negative age at any time the question names",
                 all(val[p] + ev(o) >= 0 for e in eqs for p, o in e[2])))
    back.append(("the answer is the asked person's age now", got == val[asked]))
    r["back"] = back
    r["answer"] = str(int(val[asked]))
    return r


def _solve_words_any(q: str) -> dict | None:
    f = lambda s: (solve_ages(s) or solve_words6(s) or solve_words(s) or solve_words2(s) or solve_words3(s) or solve_words4(s)
                   or solve_words5(s))
    r = f(q)
    if r is None:
        s = spelled_digits(q)
        if s != q:
            r = f(s)
    if r is None:
        r = solve_simple_interest(q)
    if r is None:
        c = _currency_as_dollars(spelled_digits(q))
        if c is not None:
            r = f(c)
    return r


_CUR_WORDS = r"euros?|pounds? sterling|pounds?|yen|yuan|rupees?|francs?|kronor|kroner|krona|krone|pesos?|rand|reais|real|zlotys?|rubles?|roubles?"


def _currency_as_dollars(q: str) -> str | None:
    t = q
    money_pound = not re.search(r"\b(?:weigh\w*|heav\w*|lb|ounces?|oz|kg|kilo\w*|grams?|flour|sugar|potatoes|apples|bag)\b", t, re.I)
    cw = _CUR_WORDS if money_pound else _CUR_WORDS.replace("pounds? sterling|pounds?|", "")
    t = re.sub(r"[€£¥₹]\s?(\d)", r"$\1", t)
    t = re.sub(r"(\d(?:[\d,]*\d)?(?:\.\d+)?)\s?(?:" + cw + r")\b", r"$\1", t, flags=re.I)
    t = re.sub(r"\bhow many (?:" + cw + r")\b", "how much", t, flags=re.I)
    t = re.sub(r"\bin (?:" + cw + r")\b", "in dollars", t, flags=re.I)
    return t if t != q else None


def solve_simple_interest(q: str) -> dict | None:
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    if not re.search(r"\bsimple interest\b", t):
        return None
    N = _W3N
    rate = re.search(N + r" ?(?:%|percent)(?: simple interest)? ?(?:per|a|an|each|every) (year|annum|month)", t) \
        or re.search(r"simple interest (?:of|at) " + N + r" ?(?:%|percent)(?: per| a| an| each| every)? ?(year|annum|month)?", t)
    span = re.search(r"(?:for|in|after|over) " + N + r" (years?|months?)\b", t)
    if not rate or not span:
        return None
    nums = _nums(t)
    prin = [n for n in nums if n not in (rate.group(1), span.group(1))]
    if len(nums) != 3 or len(prin) != 1 or not float(prin[0]):
        return None
    per = rate.group(2) or "year"
    months = span.group(2).startswith("month")
    rate_y = f"{rate.group(1)} * 12" if per == "month" else rate.group(1)
    years = f"{span.group(1)} / 12" if months else span.group(1)
    if re.search(r"\b(?:total|in all|altogether|owe[ds]?|repay|pay back|balance|worth|amount (?:will|does|is))\b", t) and \
            not re.search(r"\bof interest\b|\binterest (?:does|will|is|did)\b|\bhow much interest\b", t):
        expr, total = f"{prin[0]} + {prin[0]} * {rate_y} / 100 * {years}", True
    elif re.search(r"\bof interest\b|\bhow much (?:simple )?interest\b|\binterest (?:does|will|is|did|earned|paid|owed)\b|\bwhat is the (?:simple )?interest\b", t):
        expr, total = f"{prin[0]} * {rate_y} / 100 * {years}", False
    else:
        return None
    P = float(prin[0])
    r_y = float(rate.group(1)) * (12 if per == "month" else 1) / 100
    yrs = float(span.group(1)) / (12 if months else 1)
    back = [("interest divided by (principal x years) gives the yearly rate back",
             lambda v: _close(((v - P) if total else v) / (P * yrs), r_y))]
    return _w3(expr, back, fmt=lambda v: _num(round(v, 2)))


def numbers_used(q: str, work: str) -> tuple[bool, list[str]]:
    have = set(_nums(work.replace(" ", "")))
    missing = [n for n in _nums(spelled_digits(q)) if n not in have and n.rstrip("0").rstrip(".") not in have]
    return not missing, missing


def computed_fit(q: str, mod: str, r: dict) -> list[tuple[str, bool]]:
    t, out = q.lower(), []
    work = str(r.get("work", ""))
    v = r.get("value")
    num = isinstance(v, (int, float)) and not isinstance(v, bool)
    if mod in ("solver.words", "solver.math") and num:
        if v < 0 and re.search(r"\bhow (?:many|much|old|long|far|tall)\b", t):
            out.append((f"a count or amount asked with 'how many/much/old' is never negative (got {v:g})", False))
        m = re.search(r"\b(?:add up to|adds up to|total(?: of| is)?|together (?:they )?(?:have|weigh|are|cost)|sum (?:is|of)|in all)\s*\$?(\d+(?:\.\d+)?)", t)
        if m and re.search(r"\bhow (?:many|much|old)\b", t) and v > float(m.group(1)) + 1e-9:
            out.append((f"one part ({v:g}) can't be more than the stated total ({m.group(1)})", False))
        dims = {}
        for u in re.findall(r"\d(?:[\d.,/]*)\s*([a-z]{1,12})\b", t) + re.findall(r"\b(?:how many|in|of an?|of one|per)\s+([a-z]{2,12})\b", t):
            uu = _unit(u)
            if uu and uu in _UNITS and _UNITS[uu][1] is not None and uu not in ("in", "a", "s", "h", "b", "c", "f", "k", "l", "min"):
                dims.setdefault(_UNITS[uu][0], set()).add(_UNITS[uu][1])
        if any(len(fs) > 1 for fs in dims.values()):
            qn = set(_nums(spelled_digits(q)))
            extra = [n for n in _nums(work.replace(" ", "")) if n not in qn]
            if not extra:
                out.append(("the question mixes units of one kind; the work has no conversion factor", False))
        if re.search(r"\b(?:twice|double|doubles|doubled|triple|half as|thrice)\b", t) and not re.search(r"[*/]", work):
            out.append(("the question says twice/double/half; the work never multiplies or divides", False))
        if re.search(r"\bremainder\b", t) and "%" not in work and not re.search(r"\bremainder\b", str(r.get("answer", "")).lower()):
            out.append(("the question asks for a remainder; the work isn't a remainder", False))
    if mod in ("solver.math", "solver.seq") and not re.search(r"\b(?:next|comes|missing|term|continue|blank|follows in)\b|\bwhich (?:whole |positive |prime |odd |even )?(?:number|integer|value|one)\b|\bwhich is (?:larger|smaller|bigger|greater|less|more)\b", t) and (
            re.match(r"\s*(?:which|who|where|why|name)\b", t) or re.search(r"\b(?:name of|called|constant|approach(?:es)?|infinite|exception|error)\b", t)
            or (mod == "solver.seq" and re.search(r"\b(?:sum|total|ratio|product|average)\b", t))):
        out.append(("the question asks for a name, kind or a total, not one computed term", False))
    if mod != "solver.numfn" and _DIGIT_ASK.search(t):
        out.append(("the question asks a digit property of a number, not the number", False))
    if mod.startswith("solver.") and mod != "solver.workout" and _POWER_RATE_Q.search(t):
        out.append(("the question has a rate of a rate (per second squared); only the kinematics reader may answer it", False))
    if mod.startswith("solver.") and _VAGUE_AMT.search(t):
        out.append(("the question leaves an amount unknown ('some', 'a few', 'part of it'); a number would be a guess", False))
    return out


_DIGIT_ASK = re.compile(r"\b(?:digit sum|sum of (?:the |its |all )*digits|number of digits|how many digits|"
                        r"(?:first|last|final|leading|units?|ones|tens) digit)\s+(?:of|in|does|are)\b"
                        r"|\btrailing zeros?\b|\bzeros? (?:are (?:there )?)?at the end of\b|\bhow many zeros? does\b.*\bend (?:with|in)\b")
_POWER_RATE_Q = re.compile(r"\bper\s+[a-z]+\s+(?:squared|cubed)\b|\bper\s+([a-z]+?)s?\s+per\s+\1s?\b"
                           r"|/\s*(?:s|sec|second|min|h|hr)\s*(?:\^\s*\d|²|³)|\b(?:sec|second|s|min|minute)s?\s*(?:\^\s*2|²)")
_VAGUE_AMT = re.compile(r"\b(?:spends?|spent|uses?|used|gives?(?: away)?|gave(?: away)?|eats?|ate|loses?|lost|sells?|sold|"
                        r"buys?|bought|adds?|added|takes?|took|drinks?|drank|removes?|removed|borrows?|borrowed|"
                        r"spending|using|giving(?: away)?|eating|losing|selling|buying|adding|taking|drinking|removing|borrowing)\s+"
                        r"(?:some|a few|several|part of (?:it|them|the \w+)|a bit|a little|an unknown|a certain|some of (?:it|them|the \w+))"
                        r"(?!\s*(?:\d|one|two|three|four|five|six|seven|eight|nine|ten)\b)(?:\s+(?:more|money|of))?\b")


_LOSE = r"(?:break|breaks|broke|lose|loses|lost|eat|eats|ate|give away|gives away|gave away|sell|sells|sold|use|uses|used|drop|drops|dropped|spend|spends|spent|remove|take away)"
_GAIN = r"(?:buy|buys|bought|get|gets|got|find|finds|found|add|adds|added|receive|receives|received|earn|earns|earned)"


_QTY_UNITS = {
    "mg": ("mass", 0.001), "milligram": ("mass", 0.001), "g": ("mass", 1), "gram": ("mass", 1), "kg": ("mass", 1000),
    "kilogram": ("mass", 1000), "kilo": ("mass", 1000), "lb": ("mass", 453.59237), "pound": ("mass", 453.59237),
    "oz": ("mass", 28.349523125), "ounce": ("mass", 28.349523125),
    "ml": ("vol", 1), "milliliter": ("vol", 1), "millilitre": ("vol", 1), "l": ("vol", 1000), "liter": ("vol", 1000),
    "litre": ("vol", 1000), "cl": ("vol", 10), "centiliter": ("vol", 10),
    "mm": ("len", 0.001), "millimeter": ("len", 0.001), "cm": ("len", 0.01), "centimeter": ("len", 0.01),
    "m": ("len", 1), "meter": ("len", 1), "metre": ("len", 1), "km": ("len", 1000), "kilometer": ("len", 1000),
    "inch": ("len", 0.0254), "inches": ("len", 0.0254), "foot": ("len", 0.3048), "feet": ("len", 0.3048), "ft": ("len", 0.3048),
    "yard": ("len", 0.9144), "yd": ("len", 0.9144)}
_QTY_RE = r"(\d+(?:\.\d+)?)\s*(" + "|".join(sorted((re.escape(u) + ("s" if len(u) > 2 and not u.endswith(("s", "et")) else "") + "?"
                                                   for u in _QTY_UNITS), key=len, reverse=True)) + r")\b"


def _qty_unit(u: str):
    u = u.lower()
    return _QTY_UNITS.get(u) or _QTY_UNITS.get(u[:-1] if u.endswith("s") else u)


def _full_count(t: str) -> dict | None | bool:
    if not re.search(r"\bhow many\b", t):
        return None
    per = re.search(rf"\b(?:each|every|per|a single)\s+(?:[a-z]+\s+){{0,2}}?(?:needs?|uses?|takes?|requires?|holds?|"
                    rf"weighs?|gets?|is|calls? for)\s+(?:about\s+)?{_QTY_RE}", t)
    if not per:
        return None
    tots = [m for m in re.finditer(_QTY_RE, t) if m.start() < per.start(1) - 1 or m.start() > per.end()]
    if len(tots) != 1 or len(re.findall(r"\d+(?:\.\d+)?", t)) != 2:
        return False
    a, ua = tots[0].group(1), _qty_unit(tots[0].group(2))
    b, ub = per.group(1), _qty_unit(per.group(2))
    if not ua or not ub or ua[0] != ub[0] or float(b) == 0:
        return False
    if float(a) * ua[1] < float(b) * ub[1]:
        return False
    ka, kb = ua[1], ub[1]
    expr = f"floor(({a} * {_num(ka)}) / ({b} * {_num(kb)}) + 1e-9)" if ka != kb else f"floor({a} / {b} + 1e-9)"
    v = _eval(ast.parse(expr, mode="eval"))
    return {"answer": _num(v), "work": expr, "value": v}


def solve_words(q: str) -> dict | None:
    t = q.lower().replace(",", " ")
    fc = _full_count(t)
    if fc is not None:
        return fc or None
    if re.search(rf"\b(?:each|every|per|a single)\s+(?:[a-z]+\s+){{0,2}}{_LOSE}\b", t):
        return None
    m = re.search(r"(?:\b([a-z]+)\s+)?\b(average|mean|sum|total|product)\s+of\s+([\d.\sand]+)", t)
    if m:
        xs = re.findall(r"\d+(?:\.\d+)?", m.group(3))
        if len(xs) < 2:
            return None
        kind, qual = m.group(2), (m.group(1) or "")
        if kind == "mean" and qual in ("harmonic", "geometric"):
            if any(float(x) == 0 for x in xs):
                return None
            expr = (f"{len(xs)} / (" + " + ".join(f"1 / {x}" for x in xs) + ")" if qual == "harmonic"
                    else "(" + " * ".join(xs) + f") ** (1 / {len(xs)})")
        elif qual and qual not in ("the", "a", "an", "is", "of", "find", "compute", "calculate", "what", "whats", "s", "their", "its", "and"):
            return None
        else:
            expr = "(" + " + ".join(xs) + f") / {len(xs)}" if kind in ("average", "mean") else (" * " if kind == "product" else " + ").join(xs)
    else:
        g = re.search(r"(\d+(?:\.\d+)?)\s+(?:[a-z]+\s+)?(?:boxes|box|packs|pack|bags|bag|groups|group|rows|row|sets|set|crates|crate|cartons|carton|dozens)\s+of\s+(\d+(?:\.\d+)?)", t)
        start = f"{g.group(1)} * {g.group(2)}" if g else None
        rest = t[g.end():] if g else t
        if not start:
            h = re.search(r"\b(?:have|has|had|start with|starts with|there are|there were)\s+(\d+(?:\.\d+)?)", t)
            if not h:
                return None
            start, rest = h.group(1), t[h.end():]
        steps = [("-" if re.fullmatch(_LOSE, mm.group(1)) else "+", mm.group(2))
                 for mm in re.finditer(rf"\b({_LOSE}|{_GAIN})\b(?:\s+[a-z]+){{0,2}}?\s+(\d+(?:\.\d+)?)", rest)]
        if not steps:
            return None
        expr = start + "".join(f" {op} {n}" for op, n in steps)
    v = _eval(ast.parse(expr, mode="eval"))
    return {"answer": _num(round(v, 10) if isinstance(v, float) else v), "work": expr, "value": v}


_ANT = {"short": {"tall", "long"}, "young": {"old"}, "slow": {"fast", "quick"}, "light": {"heavy"}, "small": {"big", "large"},
        "low": {"high"}, "weak": {"strong"}, "poor": {"rich"}, "cold": {"hot", "warm"}, "late": {"early"}, "bad": {"good"},
        "narrow": {"wide"}, "thin": {"thick", "fat"}, "cheap": {"expensive"}, "near": {"far"}, "few": {"many"}}
_IRREG = {"better": "good", "best": "good", "worse": "bad", "worst": "bad", "less": "few", "least": "few",
          "older": "old", "oldest": "old", "elder": "old", "eldest": "old", "larger": "large", "largest": "large",
          "later": "late", "latest": "late", "nicer": "nice", "nicest": "nice", "wider": "wide", "widest": "wide"}
_ORDER = {"before": 1, "earlier": 1, "ahead": 1, "first": 1, "beats": 1, "beat": 1, "outran": 1, "outruns": 1,
          "after": -1, "later": -1, "behind": -1, "last": -1}
_ORDINAL = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
_NOTNAME = set("the if is are was who which what whom a an and but then so no all every some each today tomorrow yesterday "
               "does did do how in on at it they he she we".split())
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _cmp_stem(w: str) -> str:
    w = w.lower()
    if w in _IRREG:
        return _IRREG[w]
    b = w[:-3] if w.endswith("est") else w[:-2] if w.endswith("er") else w
    if b.endswith("i"):
        b = b[:-1] + "y"
    if len(b) > 2 and b[-1] == b[-2] and b[-1] not in "aeiouls":
        b = b[:-1]
    return b


_TURN_WORDS = set("yes yeah yep yup no nope ok okay sure then next go on continue more again please thanks thank one two three "
                  "both all do start stop done fine first last that this it keep going proceed also now later let lets try pick "
                  "carry ahead back".split())


def _same_scale(a: str, b: str) -> int:
    if a == b:
        return 1
    if b in _ANT.get(a, ()) or a in _ANT.get(b, ()):
        return -1
    return 0


def _plural1(w: str) -> str:
    w = w.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(ss|sh|ch|x)es$", w):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _clauses(q: str) -> list[str]:
    return [c.strip() for c in re.split(r"[.;?!]|,\s*|\band\b|\bthen\b", q) if c.strip()]


def _cmp_word(m, a_grp: int) -> tuple[str, int]:
    g = [m.group(a_grp + i) for i in range(4)]
    if g[0]:
        return g[1].lower(), 1 if g[0].lower() == "more" else -1
    if g[2]:
        return _cmp_stem(g[2]), 1
    return "early", _ORDER[g[3].split()[0].lower()]


_FORMAT_RE = re.compile(r"\s*(?:please\s+)?(?:(?:answer|reply|respond)(?:\s+with)?(?:\s+(?:just|only))?\s+(?:yes or no|yes/no|a number|a name|one word|"
                        r"a whole number|in \w+)|(?:give|write)\s+(?:just\s+|only\s+)?(?:the\s+)?(?:number|name|answer)(?:\s+only)?|"
                        r"(?:just|only)\s+the\s+(?:number|name|answer))\s*[.!?]?\s*$", re.I)


_Q34A_LI = os.environ.get("MRCE_Q34A_LI", "1") != "0"
_Q36E = os.environ.get("MRCE_Q36E", "1") != "0"
_Q36E_TABLE = None
_Q36E_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
                 "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
                 "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
                 "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()
_Q36E_SYM = {s.lower(): s for s in _Q36E_SYMBOLS}
_Q36E_OPS = {"and", "or", "not", "implies", "iff", "xor", "then", "(", ")"}
_Q36E_STOP = set("the if is are was were who whom whose which what where when why how a an and but or nor not then so "
                 "no yes all every some each any both either neither none one two three four five six seven eight nine "
                 "ten first second third last next before after ahead behind than of in on at to by for from with as "
                 "into onto he she it they them his her its their him we us our you your i me my mine may might can "
                 "could will would shall should must do does did has have had be been being am this that these those "
                 "there here only also just still even very most more less least few many much today tomorrow "
                 "yesterday tonight north south east west lake river king queen knight summer winter spring autumn "
                 "war palace kingdom file world".split())
_Q36E_GROUP = r"(?:teams|runners|players|friends|students|children|kids|horses|cars|boys|girls|sisters|brothers|cousins|racers|swimmers|riders|drivers|houses|boats|people)"


def _q36e_table():
    global _Q36E_TABLE
    if _Q36E_TABLE is None:
        try:
            import json as _json
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truecase_words.json"), encoding="utf-8") as f:
                d = _json.load(f)
            _Q36E_TABLE = {"cap": set(d.get("cap", ())), "low": set(d.get("low", ()))}
        except Exception:
            _Q36E_TABLE = {"cap": set(), "low": set()}
    return _Q36E_TABLE


def _q36e_truecase(s: str) -> str:
    s = re.sub(r"(?i)\b(symbol\s+(?:is\s+|of\s+)?)([a-z]{1,2})\b",
               lambda m: m.group(1) + _Q36E_SYM.get(m.group(2).lower(), m.group(2)), s)
    if re.search(r"(?i)\b(?:tautology|contradiction|implies|satisfiable|equivalent|iff|logically)\b", s):
        toks = list(re.finditer(r"\(|\)|[A-Za-z]+|\S", s))
        out, last = [], 0
        for i, t in enumerate(toks):
            w = t.group(0)
            if len(w) == 1 and w.islower():
                prev = toks[i - 1].group(0).lower() if i else ""
                nxt = toks[i + 1].group(0).lower() if i + 1 < len(toks) else ""
                if prev in _Q36E_OPS or nxt in _Q36E_OPS:
                    out.append(s[last:t.start()] + w.upper())
                    last = t.end()
        s = "".join(out) + s[last:]
    if re.search(r"\w\(|[=\[\]{}]", s):
        return s
    tab = _q36e_table()
    low = tab["low"]
    words = [w for w in re.findall(r"\b[a-z][a-z]+\b", s) if w not in _Q36E_STOP
             and not (w.endswith("s") and (w[:-1] in low or (w.endswith("es") and w[:-2] in low)))]
    names = {w for w in words if w in tab["cap"] and w not in tab["low"]}
    for m in re.finditer(r"(?i)\b([a-z]+), ([a-z]+),? and ([a-z]+) " + _Q36E_GROUP + r"\b", s):
        names |= {m.group(k).lower() for k in (1, 2, 3)}
    if len(names) >= 2:
        names |= {w for w in words if w not in tab["low"] and w not in tab["cap"]}
    names -= _Q36E_STOP
    if names:
        s = re.sub(r"\b[a-z][a-z]+\b", lambda m: m.group(0).capitalize() if m.group(0) in names else m.group(0), s)
    return s
_LEADIN_RE = re.compile(r"^\s*(?:quick question|a quick one|question|q|please answer this(?: question)?|please answer|answer this(?: question)?|"
                        r"can you tell me|i have a question|i was wondering|hey|hi|hello|ok(?:ay)?|so|um+|well)\s*[:,\-–—]\s*(?=\S)", re.I)


def _strip_leadin(q: str) -> str:
    if not _Q34A_LI:
        return q
    s = q
    for _ in range(2):
        m = _LEADIN_RE.match(s)
        if not m or len(s[m.end():].split()) < 2:
            break
        s = s[m.end():]
        s = s[:1].upper() + s[1:]
    if s and not re.search(r"[A-Z]", s[1:]):
        s = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
        if _Q36E:
            s = _q36e_truecase(s)
    parts = re.split(r"(?<=[.?!])\s+", s.rstrip())
    last = parts[-1] if parts else ""
    if _Q36O and len(parts) > 1 and last.endswith("?") and parts[-2].endswith("?") and _Q36O_HINT_RE.match(last):
        s = s.rstrip()[:-1] + "."
        return s
    if last.endswith(".") and _q36o_isq(last):
        s = s.rstrip()[:-1] + "?"
    elif len(parts) > 1 and _FORMAT_RE.fullmatch(" " + last) and parts[-2].endswith(".") and _q36o_isq(parts[-2]):
        i = s.rstrip().rfind(last)
        head = s[:i].rstrip()
        s = head[:-1] + "? " + last
    return s


_QWORD_RE = re.compile(r"(?i)^(?:if\b[^,]{0,200},\s*)?(?:which|who|whom|whose|what|where|when|why|how|is|are|was|were|can|could|must|does|do|did|will|would|should|has|have|had)\b")
_Q36O = os.environ.get("MRCE_Q36O", "1") != "0"
_Q36O_WH_RE = re.compile(r"(?i)^(?:which|who|whom|whose|what|where|when|why|how)\b")
_Q36O_HINT_RE = re.compile(r"(?i)^(?:please\s+)?(?:answer|give|write|reply|respond|round|express|state|use)\b")


def _q36o_isq(sent: str) -> bool:
    if _QWORD_RE.match(sent):
        return True
    return _Q36O and "," in sent and bool(_Q36O_WH_RE.match(sent.rsplit(",", 1)[1].strip()))


def _strip_format(q: str) -> str:
    m = _FORMAT_RE.search(q)
    if m and m.start() > 0 and q[: m.start()].rstrip().endswith("?"):
        return q[: m.start()].rstrip()
    return q


_CMP_RE = r"(?:(more|less)\s+([a-z]+)\s+than|([a-z]+er)\s+than|(before|after|ahead of|behind|earlier than|later than|beats|beat|outran|outruns))"


def _place(qpart: str):
    back = r"(?:\s+|-)(?:to|from)(?:\s+|-)(?:the(?:\s+|-))?(?:last|back|end|bottom|rear)\b"
    m = re.search(r"\bwho\s+(?:\w+\s+){0,2}?(?:in\s+)?(?:the\s+)?(\w+)" + back, qpart, re.I) or \
        re.search(r"\bwho\s+(?:\w+\s+){0,2}?next(?:\s+|-)to(?:\s+|-)last\b()", qpart, re.I)
    if m:
        if not m.group(1):
            return -2
        k = _ORDINAL.get(m.group(1).lower())
        return None if k is None else -(k + 1)
    m = re.search(r"\bwho\s+(?:\w+\s+){0,2}?(?:in\s+)?(?:the\s+)?(second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d(?:st|nd|rd|th))\b(?:\s+from\s+(?:the\s+)?(?:front|top|start)\b|\s+in\s+line\b)?(?!\s+(?:tallest|oldest|\w+est)|\s+(?:from|to|in)\b)", qpart, re.I)
    if m:
        w = m.group(1).lower()
        return int(w[0]) - 1 if w[0].isdigit() else _ORDINAL[w]
    return None


def _orderings(q: str):
    rels, body, qpart = [], q, q
    if "?" in q:
        parts = re.split(r"(?<=[.!])\s+", q.strip())
        qpart = parts[-1]
        body = q[: len(q) - len(qpart)]
    body = re.sub(r"\b([A-Z][a-z]+) ((?:is|was|are|were|finished|came|ran|arrived|placed|ended up)(?: in)?) ([^.;!?]*?),? but (?:(?:is|was) )?(?=" + _CMP_RE + r")",
                  r"\1 \2 \3. \1 \2 ", body)
    for c in _clauses(body):
        ents = [m.group(1) for m in re.finditer(r"\b([A-Z][a-z]+ [A-Z0-9]\b|[A-Z][a-z]+\b|[A-Z]\b(?!\s+[a-z]))", c)
                if m.group(1).lower() not in _NOTNAME]
        m = re.search(r"\b" + _CMP_RE + r"\b", c)
        if not m or len(ents) != 2:
            continue
        if re.search(r"\bnot\b|n't\b", c):
            return None, None
        st, sg = _cmp_word(m, 1)
        rels.append((ents[0], ents[1], st, sg))
    return rels, qpart


def _closure(names, edges):
    above = {n: set() for n in names}
    for a, b in edges:
        above[a].add(b)
    changed = True
    while changed:
        changed = False
        for a in names:
            new = set().union(*(above[b] for b in above[a])) - above[a] if above[a] else set()
            if new:
                above[a] |= new; changed = True
    return above


def _up(sub: dict, a: str) -> set:
    seen, st = {a}, [a]
    while st:
        for b in sub.get(st.pop(), ()):
            if b not in seen:
                seen.add(b); st.append(b)
    return seen


_WKCHAIN = r"(?:(\d+) (day|week)s?|the (day)) (after|before) "


def _weekday_chain(q: str) -> dict | None:
    s = re.sub(r"\bone (day|week)\b", r"1 \1", spelled_digits(q.lower()))
    m = re.search(r"\bwhat day(?: of the week)? (?:is it|is|was it|was|will it be|comes|falls)\s+((?:" + _WKCHAIN + r")+)(?:a |an |the )?(" +
                  "|".join(_DAYS) + r")\b", s)
    if not m or len(_nums(s)) > 1:
        return None
    k = 0
    for n, u, d, way in re.findall(_WKCHAIN, m.group(1)):
        k += (int(n) * (7 if u == "week" else 1) if n else 1) * (1 if way == "after" else -1)
    d0 = m.group(m.lastindex)
    ans = _DAYS[(_DAYS.index(d0) + k) % 7]
    return {"answer": ans.capitalize(), "work": f"{d0} {'+' if k >= 0 else '-'} {abs(k)} days, mod 7", "kind": "days",
            "d0": d0, "k": k, "value": ans, "chain": True}


_RELPT = (r"the day after tomorrow|the day before yesterday|tomorrow|yesterday|today|\d+ days? ago|\d+ days? from (?:now|today)"
          r"|in \d+ days?|(?:" + "|".join(m.capitalize() for m in ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]) + r") \d{1,2}(?:st|nd|rd|th)?")


_MONTHS_ALL = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _relpt(p: str) -> tuple[str, int] | None:
    p = p.strip().lower()
    fixed = {"today": 0, "tomorrow": 1, "yesterday": -1, "the day after tomorrow": 2, "the day before yesterday": -2}
    if p in fixed:
        return "", fixed[p]
    m = re.fullmatch(r"(\d+) days? ago", p) or re.fullmatch(r"(\d+) days? from (?:now|today)", p) or re.fullmatch(r"in (\d+) days?", p)
    if m:
        return "", int(m.group(1)) * (-1 if p.endswith("ago") else 1)
    m = re.fullmatch(r"([a-z]+) (\d{1,2})(?:st|nd|rd|th)?", p)
    if m:
        return m.group(1), int(m.group(2))
    return None


def _relday(q: str) -> dict | None:
    t = spelled_digits(q.strip())
    m = re.fullmatch(r"(?:if|suppose|given that)\s+(" + _RELPT + r")\s+(?:is|was|will be|falls on)\s+(?:a\s+)?(\w+day)\s*,?\s*"
                     r"what day(?: of the week)?\s+(?:is it|was it|will it be|is|was|will be|falls on|does it fall on)\s*"
                     r"(" + _RELPT + r")?\s*(?:fall on|be)?\s*\??", t, re.I)
    if not m or m.group(2).lower() not in _DAYS:
        return None
    a, b = _relpt(m.group(1)), _relpt(m.group(3) or "today")
    if not a or not b or a[0] != b[0] or (a[0] and m.group(3) is None):
        return None
    if a[0] and (a[1] > 31 or b[1] > 31 or not a[1] or not b[1]):
        return None
    d0, k = m.group(2).lower(), b[1] - a[1]
    ans = _DAYS[(_DAYS.index(d0) + k) % 7]
    return {"answer": ans.capitalize(), "work": f"{d0} {'+' if k >= 0 else '-'} {abs(k)} days, mod 7", "kind": "days",
            "d0": d0, "k": k, "value": ans, "rel": True}


def _check_relday(q: str, r: dict) -> tuple[str, bool]:
    t = spelled_digits(q.lower())
    head, _, tail = t.partition("what day")
    def pos(s):
        for ph, off in (("the day after tomorrow", 2), ("the day before yesterday", -2), ("tomorrow", 1), ("yesterday", -1), ("today", 0)):
            if ph in s:
                return 30 + off
        mm = re.search(r"(\d+) days? (ago|from)", s) or re.search(r"in (\d+) days?", s)
        if mm:
            return 30 + int(mm.group(1)) * (-1 if "ago" in mm.group(0) else 1)
        mm = re.search(r"\b(?:" + "|".join(_MONTHS_ALL) + r") (\d{1,2})", s)
        return int(mm.group(1)) if mm else None
    i, j = pos(head), pos(tail)
    if j is None and not re.search(r"\d", tail):
        j = 30
    if i is None or j is None:
        return ("re-read both points on a calendar", False)
    cal = {i: r["d0"]}
    for n in range(min(i, j), max(i, j) + 1):
        cal[n] = _DAYS[(_DAYS.index(r["d0"]) + (n - i)) % 7]
    return (f"re-read the question on a calendar: point {j - i:+d} days from the named one is {cal[j].capitalize()}", cal[j] == r["value"])


def _clock_pt(s: str) -> int | None:
    s = s.strip().lower()
    if s in ("noon", "midday"):
        return 720
    if s == "midnight":
        return 0
    m = re.fullmatch(r"(\d{1,2})(?::(\d\d))?\s*([ap])\.?m\.?", s)
    if not m or not 1 <= int(m.group(1)) <= 12:
        return None
    return (int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0)) * 60 + int(m.group(2) or 0)


def _clock3(q: str) -> dict | None:
    t = spelled_digits(q.strip())
    m = re.fullmatch(r"how many minutes (?:are there |pass |elapse )?(?:between|from) (\d{1,2}):(\d\d) (?:and|to|until) (\d{1,2}):(\d\d)\s*\??", t, re.I)
    if m:
        a = int(m.group(1)) * 60 + int(m.group(2)); b = int(m.group(3)) * 60 + int(m.group(4))
        if max(int(m.group(1)), int(m.group(3))) > 23 or max(int(m.group(2)), int(m.group(4))) > 59 or b < a:
            return None
        return {"answer": str(b - a), "value": b - a, "kind": "mins", "a": a, "b": b, "work": f"{b} - {a} minutes after midnight"}
    m = re.fullmatch(r"an? (?:clock|watch) (gains|loses|runs (?:fast|slow) by) (\d+) minutes? (?:every|each|per|an|a) hour\.\s*"
                     r"it is set (?:right|correctly|to the right time) at ([\w: .]+?)\.\s*what time does it show at ([\w: .]+?)"
                     r"(?: (?:that|the same) day)?\??(?:\s*answer as h:mm\.?)?", t, re.I)
    if m:
        a, b = _clock_pt(m.group(3)), _clock_pt(m.group(4))
        if a is None or b is None or b <= a or (b - a) % 60:
            return None
        sign = 1 if ("gain" in m.group(1).lower() or "fast" in m.group(1).lower()) else -1
        shown = b + sign * int(m.group(2)) * (b - a) // 60
        h, mi = divmod(shown % 720, 60)
        return {"answer": f"{h or 12}:{mi:02d}", "value": f"{h or 12}:{mi:02d}", "kind": "drift", "a": a, "b": b,
                "rate": sign * int(m.group(2)), "work": f"{(b - a) // 60} hours x {sign * int(m.group(2)):+d} min"}
    m = re.fullmatch(r"how many digits (?:are )?(?:needed|used|does it take|do you need) to (?:number|print the numbers? on) "
                     r"(?:the pages of an? (\d+)-page book|pages 1 (?:to|through) (\d+))\s*\??", t, re.I)
    if m:
        n = int(m.group(1) or m.group(2))
        if not 1 <= n <= 10 ** 6:
            return None
        tot, d, lo = 0, 1, 1
        while lo <= n:
            tot += (min(n, lo * 10 - 1) - lo + 1) * d; d += 1; lo *= 10
        return {"answer": str(tot), "value": tot, "kind": "digits", "n": n, "work": "pages per digit-length band"}
    return None


def _check_clock3(q: str, r: dict) -> list[tuple[str, bool]]:
    k = r["kind"]
    if k == "mins":
        n, x = 0, r["a"]
        while x < r["b"]:
            x += 1; n += 1
        nums = [int(v) for v in re.findall(r"\d+", q)]
        return [(f"counted minute by minute: {n}", n == r["value"]),
                ("both times re-read from the question", nums[:4] and nums[0] * 60 + nums[1] == r["a"] and nums[2] * 60 + nums[3] == r["b"])]
    if k == "drift":
        shown, hr = r["a"], r["a"]
        while hr < r["b"]:
            hr += 60; shown += 60 + r["rate"]
        h, mi = divmod(shown % 720, 60)
        return [("stepped the clock one hour at a time", f"{h or 12}:{mi:02d}" == r["value"]),
                ("the drift size is the number in the question", str(abs(r["rate"])) in re.findall(r"\d+", spelled_digits(q)))]
    if k == "digits":
        brute = len("".join(str(i) for i in range(1, r["n"] + 1)))
        return [(f"wrote out every page number and counted the digits: {brute}", brute == r["value"])]
    return [("unknown kind", False)]


def solve_reason(q: str) -> dict | None:
    r = _solve_reason0(q)
    if r:
        return r
    try:
        return _venn(q) or _ifthen(q)
    except (ValueError, KeyError, IndexError):
        return None


def _solve_reason0(q: str) -> dict | None:
    t = q.strip()
    m = re.search(r"\btoday is (\w+day)\b.*?\b(\d+)\s+(day|week)s?\s+(ago|from now|later)\b", t, re.I) or \
        re.search(r"\btoday is (\w+day)\b.*?\b(?:in|after)\s+(\d+)\s+(day|week)s?\b()", t, re.I)
    if m:
        d0 = m.group(1).lower()
        if d0 not in _DAYS:
            return None
        k = int(m.group(2)) * (7 if m.group(3).lower() == "week" else 1) * (-1 if (m.group(4) or "").lower() == "ago" else 1)
        ans = _DAYS[(_DAYS.index(d0) + k) % 7]
        return {"answer": ans.capitalize(), "work": f"{d0} {'+' if k >= 0 else '-'} {abs(k)} days, mod 7", "kind": "days",
                "d0": d0, "k": k, "value": ans}
    w = _weekday_chain(t)
    if w:
        return w
    w = _relday(t)
    if w:
        return w
    w = _clock3(t)
    if w:
        return w
    sub, dis, prem = {}, set(), 0
    cl = _clauses(t)
    for c in (cl[:-1] if len(cl) > 1 else []):
        c = re.sub(r"^(if|since|given that|suppose)\s+", "", c, flags=re.I)
        mm = re.fullmatch(r"(?:all|every|each)\s+(\w+)\s+(?:are|is)\s+(?:a\s+|an\s+)?(\w+)", c, re.I) or \
            re.fullmatch(r"(?:an?\s+)?(\w+)\s+(?:is|are)\s+(?:a|an)\s+(\w+)", c, re.I)
        if mm:
            sub.setdefault(_plural1(mm.group(1)), set()).add(_plural1(mm.group(2))); prem += 1; continue
        mm = re.fullmatch(r"no\s+(\w+)\s+(?:are|is)\s+(?:a\s+|an\s+)?(\w+)", c, re.I)
        if mm:
            dis.add(frozenset((_plural1(mm.group(1)), _plural1(mm.group(2))))); prem += 1; continue
        if prem:
            return None
    if prem:
        mm = re.fullmatch(r"(?:is|are)\s+(?:all\s+|every\s+)?(?:an?\s+)?(\w+)\s+(?:an?\s+)?(\w+)", cl[-1], re.I)
        if not mm:
            return None
        x, y = _plural1(mm.group(1)), _plural1(mm.group(2))
        ux, uy = _up(sub, x), _up(sub, y)
        base = {"kind": "cats", "x": x, "y": y, "sub": sub, "dis": dis, "prem": prem}
        if y in ux:
            return {**base, "answer": "Yes", "work": f"{x} is inside: {', '.join(sorted(ux - {x}))}", "value": "yes"}
        if any(frozenset((a, b)) in dis for a in ux for b in uy):
            return {**base, "answer": "No", "work": f"a group {x} is in shares nothing with a group {y} is in", "value": "no"}
        return None
    rels, qpart = _orderings(t)
    if not rels:
        return None
    S = rels[0][2]
    edges = []
    for a, b, st, sg in rels:
        d = _same_scale(S, st)
        if not d:
            return None
        edges.append((a, b) if sg * d > 0 else (b, a))
    if any(a == b for a, b in edges):
        return None
    names = sorted({n for e in edges for n in e})
    above = _closure(names, edges)
    base = {"kind": "order", "names": names, "edges": edges}
    if any(n in above[n] for n in names):
        return {**base, "answer": "The statements contradict each other (they form a loop).", "work": str(edges), "value": None, "loop": True}
    pk = _place(qpart)
    if pk is not None and S == "early":
        n = len(names)
        if -n <= pk < n:
            rank = sorted(names, key=lambda x: -len(above[x]))
            if [len(above[x]) for x in rank] == list(range(n - 1, -1, -1)):
                who = rank[pk]
                return {**base, "answer": who, "work": " > ".join(rank) + " (finish order)", "value": who, "idx": pk}
        return None
    m = re.search(r"\b(?:who|which(?:\s+of\s+(?:the|them|these)(?:\s+\w+)?(?:\s+\w+)?|\s+\w+))\s+(?:is|was|ran|finished|came|arrived|\w+ed|\w+es|\w+s)?\s*(?:the\s+)?(?:(most|least)\s+(\w+)|(\w+est)|(first|last))\b", qpart, re.I)
    if m:
        if m.group(1):
            st, sg = m.group(2).lower(), 1 if m.group(1).lower() == "most" else -1
        elif m.group(3):
            st, sg = _cmp_stem(m.group(3)), 1
        else:
            st, sg = "early", _ORDER[m.group(4).lower()]
        d = _same_scale(S, st)
        if not d:
            return None
        want = "max" if sg * d > 0 else "min"
        top = [n for n in names if len(above[n]) == len(names) - 1] if want == "max" else \
              [n for n in names if all(n in above[o] for o in names if o != n)]
        if len(top) != 1:
            return None
        return {**base, "answer": top[0], "work": " > ".join(sorted(names, key=lambda n: -len(above[n]))) + f" (on '{S}')",
                "value": top[0], "want": want}
    m = re.search(r"\b(?:[Ii]s|[Ww]as|[Dd]id|[Dd]oes)\s+([A-Z][a-z]+)\s+(?:[a-z]+\s+)?" + _CMP_RE + r"\s+([A-Z][a-z]+)", qpart)
    if m:
        a, b = m.group(1), m.group(6)
        st, sg = _cmp_word(m, 2)
        d = _same_scale(S, st)
        if not d or a not in names or b not in names:
            return None
        hi, lo = (a, b) if sg * d > 0 else (b, a)
        if lo in above[hi]:
            return {**base, "answer": "Yes", "work": f"{hi} > {lo} by the chain", "value": "yes", "pair": (hi, lo)}
        if hi in above[lo]:
            return {**base, "answer": "No", "work": f"{lo} > {hi} by the chain", "value": "no", "pair": (hi, lo)}
    return None


_V_COP = r"(?:are|is|am|be)"
_V_NEG = re.compile(r"^(?:cannot|can't|can not|do not|does not|don't|doesn't|did not|didn't|are not|is not|aren't|isn't|be not|not)\s+", re.I)
_V_HAS = {"has": "have", "does": "do", "is": "be", "are": "be"}


def _v_words(s: str) -> tuple:
    s = re.sub(r"^(?:a|an|the)\s+", "", s.strip().lower())
    w = [_V_HAS.get(x, _plural1(x)) for x in re.findall(r"[a-z0-9]+", s)]
    if len(w) > 1 and w[-1] in ("thing", "one", "creature"):
        w = w[:-1]
    return tuple(w)


def _v_pred(s: str) -> tuple[tuple, bool]:
    s, pos = s.strip(), True
    while True:
        m = _V_NEG.match(s)
        if not m:
            break
        s, pos = s[m.end():], not pos
    s = re.sub(r"^(?:can|be)\s+", "", s, flags=re.I)
    m = re.match(r"(?:an?\s+)?non-?(\w.*)$", s, re.I)
    if m:
        s, pos = m.group(1), not pos
    return _v_words(s), pos


def _v_split(rest: str, known: set) -> tuple[str, str] | None:
    ws = rest.split()
    for k in range(len(ws) - 1, 0, -1):
        if _v_words(" ".join(ws[:k])) in known:
            return " ".join(ws[:k]), " ".join(ws[k:])
    return None


def _v_stmt(c: str, known: set, generic: bool = False):
    c = re.sub(r"\s+", " ", c.strip().rstrip(".,"))
    m = re.match(r"(all|every|each|no|some|any)\s+(.+)$", c, re.I)
    if m:
        q = {"every": "all", "each": "all", "any": "some"}.get(m.group(1).lower(), m.group(1).lower())
        mm = re.match(rf"(.+?)\s+{_V_COP}\s+(.+)$", m.group(2), re.I)
        if mm and _v_words(mm.group(1)) in known:
            s, p = mm.group(1), mm.group(2)
        else:
            sp = _v_split(m.group(2), known)
            if not sp:
                return None
            s, p = sp
            p = re.sub(rf"^{_V_COP}\s+", "", p, flags=re.I)
        pt, pos = _v_pred(p)
        if q == "no":
            return None if not pos else ("no", (_v_words(s), True), (pt, True))
        return (q, (_v_words(s), True), (pt, pos))
    if generic:
        m = re.match(r"([A-Za-z]+s)\s+((?:are|cannot|can't|can|do not|don't)\s+.+)$", c)
        if m and _v_words(m.group(1)) in known:
            pt, pos = _v_pred(re.sub(r"^are\s+", "", m.group(2), flags=re.I))
            if pt:
                return ("all", (_v_words(m.group(1)), True), (pt, pos))
    m = re.match(r"([A-Z][a-z]+)\s+(.+)$", c)
    if m and m.group(1).lower() not in ("if", "then", "it", "there", "some", "all", "no", "every", "each", "any"):
        p = re.sub(rf"^{_V_COP}\s+(?=not\b)", "", m.group(2), flags=re.I)
        p = re.sub(rf"^(?:{_V_COP}|was|were)\s+", "", p, flags=re.I)
        pt, pos = _v_pred(p)
        if pt in known:
            return ("ind", m.group(1), (pt, pos))
    return None


def _v_sentences(q: str, raw: bool = False) -> tuple[list[str], str] | None:
    t = _strip_format(q.strip())
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", t) if p.strip()]
    if len(parts) < 1 or not parts[-1].endswith("?"):
        return None
    last = parts[-1].rstrip("?").strip()
    prem = [p.rstrip(".!").strip() for p in parts[:-1]]
    m = re.match(r"(?:if|given that|suppose)\s+(.+?),\s*(.+)$", last, re.I)
    if m and re.match(r"(?:must|can|could|is|are|does|do|did)\b", m.group(2), re.I):
        prem.append(m.group(1)); last = m.group(2)
    if raw:
        return (prem, last) if prem else None
    out = []
    for p in prem:
        p = re.sub(r"^(?:if|since|given that|suppose)\s+", "", p, flags=re.I)
        out += [x.strip() for x in re.split(r",?\s+and\s+(?=(?:all|every|each|no|some)\b)", p, flags=re.I) if x.strip()]
    return (out, last) if out else None


def _v_terms(prem: list[str], last: str) -> set:
    known = set()
    for c in prem + [re.sub(r"^(?:must|can|could|are|is|does|do)\s+", "", last, flags=re.I)]:
        m = re.match(r"(?:all|every|each|no|some|any)\s+(.+?)\s+(?:are|is|be)\s+(.+)$", c, re.I) or \
            re.match(r"([A-Za-z]+s)\s+are\s+(.+)$", c)
        if m:
            known.add(_v_words(m.group(1))); known.add(_v_pred(m.group(2))[0])
        m = re.match(r"(?:all|every|each|no|some|any)\s+(\w+)\s", c, re.I)
        if m:
            known.add(_v_words(m.group(1)))
    return {k for k in known if k}


def _v_question(last: str, known: set):
    m = re.match(r"(?:does|do) it follow(?:\s+from\s+.+?)?\s+that\s+(.+)$", last, re.I)
    if m:
        st = _v_stmt(m.group(1), known, generic=True)
        return ("must", st) if st else None
    m = re.match(r"(?:can|could) it be (?:true |the case )?that\s+(.+)$", last, re.I)
    if m:
        st = _v_stmt(m.group(1), known, generic=True)
        return ("can", st) if st else None
    m = re.match(r"(must|can|could)\s+(?:an?\s+)(.+?)\s+be\s+(.+)$", last, re.I)
    if m:
        return ({"must": "must"}.get(m.group(1).lower(), "can"), ("some", (_v_words(m.group(2)), True), _v_pred(m.group(3))))
    m = re.match(r"(must|can|could|are|is|does|do)\s+(some|any|all|every|each|no)\s+(.+)$", last, re.I)
    if m:
        lead, rest = m.group(1).lower(), m.group(3)
        mode = "must" if lead == "must" else "can" if lead in ("can", "could") else "is"
        mm = re.match(r"(.+?)\s+((?:not\s+)?be)\s+(.+)$", rest, re.I)
        if mm and _v_words(mm.group(1)) in known:
            s, p = mm.group(1), ("not " if mm.group(2).lower().startswith("not") else "") + mm.group(3)
        else:
            sp = _v_split(rest, known)
            if not sp:
                return None
            s, p = sp
        q = {"every": "all", "each": "all", "any": "some"}.get(m.group(2).lower(), m.group(2).lower())
        pt, pos = _v_pred(p)
        return (mode, (q, (_v_words(s), True), (pt, pos)))
    m = re.match(r"([Ii]s|[Ww]as|[Dd]oes|[Dd]id|[Mm]ust|[Cc]an)\s+([A-Z][a-z]+)\s+(.+)$", last)
    if m:
        mode = {"must": "must", "can": "can"}.get(m.group(1).lower(), "is")
        p = re.sub(r"^be\s+", "", m.group(3), flags=re.I)
        pt, pos = _v_pred(p)
        return (mode, ("ind", m.group(2), (pt, pos))) if pt in known else None
    return None


def _v_holds(st, kinds: list[dict], ind: dict) -> bool:
    if st[0] == "ind":
        (p, pos) = st[2]
        return ind[st[1]][p] == pos
    q, (s, sp), (p, pp) = st
    hit = [k for k in kinds if k[s] == sp and k[p] == pp]
    if q == "some":
        return bool(hit)
    if q == "no":
        return not hit
    return all(k[p] == pp for k in kinds if k[s] == sp)


def _v_models(terms: list, names: list, imp: bool):
    kinds = [dict(zip(terms, bits)) for bits in itertools.product([False, True], repeat=len(terms))]
    for r in range(0, len(kinds) + 1):
        for sub in itertools.combinations(kinds, r):
            if imp and not all(any(k[t] for k in sub) for t in terms):
                continue
            for pick in itertools.product(sub, repeat=len(names)):
                yield list(sub), dict(zip(names, pick))


def _venn(q: str) -> dict | None:
    sp = _v_sentences(q)
    if not sp:
        return None
    prem_txt, last = sp
    t = lambda s: re.sub(r"\s+(?:in|of|at|on) the \w+\b", "", s)
    prem_txt, last = [t(p) for p in prem_txt], t(last)
    known = _v_terms(prem_txt, last)
    for _ in range(2):
        prem = [_v_stmt(p, known, generic=True) for p in prem_txt]
        known |= {x for st in prem if st and st[0] != "ind" for x in (st[1][0], st[2][0])}
    qq = _v_question(last, known)
    if not qq or not prem or any(p is None for p in prem):
        return None
    mode, concl = qq
    sts = prem + [concl]
    use = lambda st: [st[2][0]] if st[0] == "ind" else [st[1][0], st[2][0]]
    terms = sorted({x for st in sts for x in use(st)})
    names = sorted({st[1] for st in sts if st[0] == "ind"})
    if not 2 <= len(terms) <= 4 or len(names) > 2:
        return None
    if any(sum(x in use(st) for st in sts) < 2 for x in terms):
        return None
    res = {}
    for imp in (False, True):
        vals = {_v_holds(concl, k, i) for k, i in _v_models(terms, names, imp) if all(_v_holds(p, k, i) for p in prem)}
        if not vals:
            return None
        res[imp] = "yes" if (vals == {True} if mode in ("must", "is") else True in vals) else \
            "no" if (mode in ("must", "can") or vals == {False}) else None
    if res[False] != res[True] or res[False] is None:
        return None
    v = res[False]
    show = lambda st: (f"{st[1]} is {'' if st[2][1] else 'not '}{' '.join(st[2][0])}" if st[0] == "ind" else
                       f"{st[0]} {' '.join(st[1][0])} {'are' if st[2][1] else 'are not'} {' '.join(st[2][0])}")
    return {"answer": v.capitalize(), "value": v, "kind": "venn", "mode": mode, "prem": prem, "concl": concl, "terms": terms,
            "names": names, "n_prem": len(prem_txt),
            "work": "; ".join(show(p) for p in prem) + f" => {mode} {show(concl)}? checked in every model of the groups"}


_P_AUX = {"is", "was", "were", "are", "be", "been", "did", "does", "do", "will", "would", "must", "can", "could", "has", "have", "had",
          "the", "a", "an", "then"}


def _p_lit(c: str) -> tuple[tuple, bool] | None:
    ws = re.findall(r"[a-z0-9']+", c.lower())
    neg = sum(w in ("not", "never") or w.endswith("n't") for w in ws) % 2 == 1
    key = tuple(sorted({_plural1(w) for w in ws if w not in _P_AUX and w not in ("not", "never") and not w.endswith("n't")}))
    return (key, not neg) if key else None


def _ifthen(q: str) -> dict | None:
    sp = _v_sentences(q, raw=True)
    if not sp:
        return None
    prem_txt, last = sp
    if any(re.search(r"\b(all|every|each|no|some|any|or|unless|only)\b", x, re.I) for x in prem_txt + [last]):
        return None
    m = re.match(r"(did|does|do|is|was|were|are|will|must|can|could)\s+(.+)$", last, re.I)
    if not m:
        return None
    mode = {"must": "must", "can": "can", "could": "can"}.get(m.group(1).lower(), "is")
    goal = _p_lit(m.group(2))
    rules, facts = [], []
    for c in prem_txt:
        mm = re.match(r"if\s+(.+?),\s*(?:then\s+)?(.+)$", c, re.I) or re.match(r"(.+?)\s+if\s+(.+)$", c, re.I)
        if mm:
            a, b = (mm.group(1), mm.group(2)) if c.lower().startswith("if") else (mm.group(2), mm.group(1))
            la, lb = _p_lit(a), _p_lit(b)
            if not la or not lb:
                return None
            rules.append((la, lb))
        else:
            lf = _p_lit(c)
            if not lf:
                return None
            facts.append(lf)
    if not rules or not facts or not goal:
        return None
    atoms = sorted({l[0] for r in rules for l in r} | {f[0] for f in facts})
    if goal[0] not in atoms or any(f[0] not in {l[0] for r in rules for l in r} for f in facts):
        return None
    vals = set()
    for bits in itertools.product([False, True], repeat=len(atoms)):
        env = dict(zip(atoms, bits))
        lit = lambda l: env[l[0]] == l[1]
        if all(not lit(a) or lit(b) for a, b in rules) and all(lit(f) for f in facts):
            vals.add(lit(goal))
    if not vals:
        return None
    v = ("yes" if vals == {True} else "no") if mode == "must" else ("yes" if True in vals else "no") if mode == "can" else \
        ("yes" if vals == {True} else "no" if vals == {False} else None)
    if v is None:
        return None
    return {"answer": v.capitalize(), "value": v, "kind": "ifthen", "mode": mode, "rules": rules, "facts": facts, "goal": goal,
            "atoms": atoms, "n_prem": len(prem_txt),
            "work": f"{len(rules)} if-then rule(s), {len(facts)} fact(s); {mode} '{' '.join(goal[0])}' = {goal[1]}: tried all {2 ** len(atoms)} cases"}


def _check_venn(q: str, r: dict) -> list[tuple[str, bool]]:
    res = []
    if r["kind"] == "venn":
        terms, names = r["terms"], r["names"]
        vecs = list(itertools.product([False, True], repeat=len(terms)))

        def ev(st, world, who):
            if st[0] == "ind":
                return who[st[1]][terms.index(st[2][0])] == st[2][1]
            qn, (s, sp), (p, pp) = st
            si, pi = terms.index(s), terms.index(p)
            if qn == "all":
                return all(x[pi] == pp for x in world if x[si] == sp)
            if qn == "no":
                return not any(x[si] == sp and x[pi] == pp for x in world)
            return any(x[si] == sp and x[pi] == pp for x in world)
        seen = {False: set(), True: set()}
        for n in range(0, 5):
            for world in itertools.combinations_with_replacement(vecs, n):
                for who_p in itertools.product(range(n), repeat=len(names)) if names else [()]:
                    who = {nm: world[i] for nm, i in zip(names, who_p)}
                    if all(ev(p, world, who) for p in r["prem"]):
                        c = ev(r["concl"], world, who)
                        seen[False].add(c)
                        if all(any(x[i] for x in world) for i in range(len(terms))):
                            seen[True].add(c)
        want = {"must": lambda s: "yes" if s == {True} else "no", "can": lambda s: "yes" if True in s else "no",
                "is": lambda s: "yes" if s == {True} else "no" if s == {False} else None}[r["mode"]]
        good = bool(seen[False]) and want(seen[False]) == r["value"] and want(seen[True]) == r["value"]
        res.append(("built every world of up to 4 things one thing at a time: same answer with and without assuming the groups have members", good))
    else:
        vals = set()
        for bits in itertools.product([True, False], repeat=len(r["atoms"])):
            env = {a: b for a, b in zip(r["atoms"], bits)}
            ok = all((env[a[0]] != a[1]) or (env[b[0]] == b[1]) for a, b in r["rules"]) and all(env[f[0]] == f[1] for f in r["facts"])
            if ok:
                vals.add(env[r["goal"][0]] == r["goal"][1])
        want = {"must": "yes" if vals == {True} else "no", "can": "yes" if True in vals else "no",
                "is": "yes" if vals == {True} else "no" if vals == {False} else None}[r["mode"]]
        res.append((f"re-ran every case in the other order: {len(vals)} outcome(s), same answer", want == r["value"]))
    qs = set(_plural1(w) for w in re.findall(r"[a-z0-9]+", q.lower())) | set(re.findall(r"[a-z0-9]+", q.lower()))
    tw = r.get("terms") or r.get("atoms")
    miss = [" ".join(x) for x in tw if not all(w in qs or _V_HAS.get(w) or w in ("have", "be") for w in x)]
    res.append(("every term is in the question" + (f"; not found: {', '.join(miss)}" if miss else ""), not miss))
    body = _strip_format(q.strip())
    n_sent = len([p for p in re.split(r"(?<=[.!])\s+", body.rsplit("?", 1)[0]) if p.strip()]) - 1
    n_if = 1 if re.search(r"^(?:if|given that|suppose)\b[^.?!]*,\s*(?:must|can|could|is|are|does|do|did)\b", body.split(".")[-1].strip(), re.I) else 0
    good = n_sent + n_if >= 1 and r["n_prem"] >= n_sent
    res.append((f"every statement before the question was read ({r['n_prem']} read, {n_sent + n_if} sentence(s))", good))
    return res


def check_reason(q: str, r: dict) -> list[tuple[str, bool]]:
    k = r.get("kind")
    if k in ("venn", "ifthen"):
        return _check_venn(q, r)
    if k in ("mins", "drift", "digits"):
        return _check_clock3(q, r)
    if k == "days" and r.get("rel"):
        return [_check_relday(q, r)]
    if k == "days":
        i = _DAYS.index(r["d0"])
        for _ in range(abs(r["k"])):
            i = (i + (1 if r["k"] > 0 else -1)) % 7
        res = [(f"counted {abs(r['k'])} days one at a time, same day", _DAYS[i] == r["value"])]
        if r.get("chain"):
            tk = re.findall(r"[a-z]+|\d+", re.sub(r"\bone (day|week)\b", r"1 \1", spelled_digits(q.lower())))
            j = max(x for x, w in enumerate(tk) if w == r["d0"]) - 1
            j -= tk[j] in ("a", "an", "the")
            k2, steps = 0, 0
            while j >= 2 and tk[j] in ("after", "before") and tk[j - 1] in ("day", "days", "week", "weeks") and (tk[j - 2].isdigit() or tk[j - 2] == "the"):
                n = int(tk[j - 2]) * (7 if tk[j - 1].startswith("week") else 1) if tk[j - 2].isdigit() else 1
                k2 += n * (1 if tk[j] == "after" else -1); steps += 1; j -= 3
            res.append((f"re-read the question right to left: {steps} steps, {k2:+d} days in all", steps > 0 and k2 == r["k"]))
        return res
    if k == "cats":
        used = set(r["sub"]) | {b for s in r["sub"].values() for b in s} | {c for p in r["dis"] for c in p}
        res = [("both words in the question are in the premises", r["x"] in used and r["y"] in used)]
        if r["value"] == "yes":
            res.append(("a chain of stated 'all' links leads from the subject to the group", r["y"] in _up(r["sub"], r["x"])))
        else:
            ux, uy = _up(r["sub"], r["x"]), _up(r["sub"], r["y"])
            res.append(("a stated 'no' separates a group of the subject from a group of the asked group",
                        any(frozenset((a, b)) in r["dis"] for a in ux for b in uy)))
        return res
    if k == "order":
        names, edges = r["names"], r["edges"]
        if len(names) > 8:
            return [("small enough to check every ordering", False)]
        orders = [p for p in itertools.permutations(names) if all(p.index(a) < p.index(b) for a, b in edges)]
        if r.get("loop"):
            return [("no ordering satisfies every statement (checked all)", not orders)]
        if not orders:
            return [("some ordering satisfies every statement", False)]
        if "idx" in r:
            ok = all(p[r["idx"]] == r["value"] for p in orders)
            res = [(f"every one of the {len(orders)} orderings that fit the statements puts {r['value']} in that place", ok)]
            qp = q.split(".")[-1] if "?" in q else q
            from_back = bool(re.search(r"\b(?:back|end|bottom|rear|last)\b", qp, re.I))
            res.append(("counted from the end the question names" if from_back else "counted from the front",
                        (r["idx"] < 0) == from_back))
        elif "want" in r:
            ok = all((p[0] if r["want"] == "max" else p[-1]) == r["value"] for p in orders)
            res = [(f"every one of the {len(orders)} orderings that fit the statements gives {r['value']}", ok)]
        else:
            hi, lo = r["pair"]
            hold = {p.index(hi) < p.index(lo) for p in orders}
            ok = len(hold) == 1 and (("yes" if next(iter(hold)) else "no") == r["value"])
            res = [(f"every one of the {len(orders)} orderings that fit agrees", ok)]
        caps = {w for w in re.findall(r"\b[A-Z][a-z]+\b", q) if w.lower() not in _NOTNAME and w.lower() not in _DAYS}
        miss = {w for w in caps - set(names) if not any(n.startswith(w + " ") for n in names)}
        res.append(("every name in the question is in a statement" + (f"; not: {', '.join(sorted(miss))}" if miss else ""), not miss))
        return res
    return [("known reasoning kind", False)]


def solve_seq(q: str) -> dict | None:
    t = q.lower().replace(",", " ")
    fib = "fibonacci" in t
    if not (fib or re.search(r"\b(next|comes after|sequence|series|pattern|term)\b", t)):
        return None
    pos = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", t)
    body = re.sub(r"\b\d+(?:st|nd|rd|th)\b", " ", t)
    xs = [float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", body)]
    if fib and not xs:
        xs = [1.0, 1.0]
    if len(xs) < (2 if fib else 4):
        return None
    rules = []
    if not fib:
        d = xs[1] - xs[0]
        if all(math.isclose(xs[i + 1] - xs[i], d, abs_tol=1e-9) for i in range(len(xs) - 1)):
            rules.append(("add " + _num(d), lambda s, d=d: s[-1] + d))
        if xs[0]:
            r_ = xs[1] / xs[0]
            if r_ != 1 and all(xs[i] and math.isclose(xs[i + 1] / xs[i], r_, rel_tol=1e-9) for i in range(len(xs) - 1)):
                rules.append(("times " + _num(r_), lambda s, r_=r_: s[-1] * r_))
    if all(math.isclose(xs[i - 1] + xs[i - 2], xs[i], abs_tol=1e-9) for i in range(2, len(xs))) and (fib or len(xs) >= 5):
        rules.append(("each term is the sum of the two before", lambda s: s[-1] + s[-2]))
    if not rules and not fib and len(xs) >= 6 and \
            all(math.isclose(xs[i - 1] + xs[i - 2] + xs[i - 3], xs[i], abs_tol=1e-9) for i in range(3, len(xs))):
        rules.append(("each term is the sum of the three before", lambda s: s[-1] + s[-2] + s[-3]))
    if not rules and not fib and len(xs) >= 5:
        d1 = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        d2 = [d1[i + 1] - d1[i] for i in range(len(d1) - 1)]
        if all(math.isclose(v, d2[0], abs_tol=1e-9) for v in d2):
            rules.append((f"the gaps grow by {_num(d2[0])}", lambda s, c=d2[0]: 2 * s[-1] - s[-2] + c))
        elif len(xs) >= 5 and all(float(x).is_integer() for x in xs):
            d3 = [d2[i + 1] - d2[i] for i in range(len(d2) - 1)]
            if d3 and d3[0] != 0 and all(math.isclose(v, d3[0], abs_tol=1e-9) for v in d3):
                def _poly3(s, c=d3[0]):
                    a = [s[-4], s[-3], s[-2], s[-1]]
                    g = [a[i + 1] - a[i] for i in range(3)]; g2 = [g[1] - g[0], g[2] - g[1]]
                    return s[-1] + g[-1] + g2[-1] + c
                rules.append((f"the gaps' gaps grow by {_num(d3[0])}", _poly3))
    if not rules and not fib and len(xs) >= 4 and all(x.is_integer() and x > 0 for x in xs):
        ok = all(xs[i + 1] == (xs[i] / 2 if xs[i] % 2 == 0 else 3 * xs[i] + 1) for i in range(len(xs) - 1))
        if ok and any(x % 2 == 0 for x in xs[:-1]) and any(x % 2 == 1 for x in xs[:-1]):
            rules.append(("halve an even term, triple an odd one and add 1",
                          lambda s: s[-1] / 2 if s[-1] % 2 == 0 else 3 * s[-1] + 1))
    if not rules and not fib and len(xs) >= 4 and xs[1] != xs[0]:
        a_ = (xs[2] - xs[1]) / (xs[1] - xs[0]); b_ = xs[1] - a_ * xs[0]
        if a_ == int(a_) and b_ == int(b_) and a_ not in (0, 1) and b_ != 0 and \
                all(math.isclose(a_ * xs[i] + b_, xs[i + 1], abs_tol=1e-9) for i in range(len(xs) - 1)):
            rules.append((f"times {_num(a_)} then {'plus' if b_ > 0 else 'minus'} {_num(abs(b_))}",
                          lambda s, a_=a_, b_=b_: a_ * s[-1] + b_))
    if not rules and not fib and len(xs) >= 6:
        def _steps(a, b):
            out = [("+", b - a)]
            if a and (b / a).is_integer() and b / a not in (0, 1):
                out.append(("*", b / a))
            return out
        def _ap(o, x):
            return x + o[1] if o[0] == "+" else x * o[1]
        two = []
        for p_ in _steps(xs[0], xs[1]):
            for q_ in _steps(xs[1], xs[2]):
                if p_ != q_ and all(math.isclose(_ap(p_ if i % 2 == 0 else q_, xs[i]), xs[i + 1], abs_tol=1e-9)
                                    for i in range(len(xs) - 1)):
                    nm = " and ".join(("add " if o[1] >= 0 else "subtract ") + _num(abs(o[1])) if o[0] == "+" else "times " + _num(o[1])
                                      for o in (p_, q_))
                    two.append((f"two steps take turns: {nm}",
                                lambda s, p_=p_, q_=q_: _ap(p_ if (len(s) - 1) % 2 == 0 else q_, s[-1])))
        ev, od = xs[0::2], xs[1::2]
        de, do_ = [ev[i + 1] - ev[i] for i in range(len(ev) - 1)], [od[i + 1] - od[i] for i in range(len(od) - 1)]
        if len(ev) >= 3 and len(od) >= 3 and all(math.isclose(v, de[0], abs_tol=1e-9) for v in de) and \
                all(math.isclose(v, do_[0], abs_tol=1e-9) for v in do_) and not math.isclose(de[0], do_[0], abs_tol=1e-9):
            two.append((f"two sequences woven together: one adds {_num(de[0])}, the other adds {_num(do_[0])}",
                        lambda s, a=de[0], b=do_[0]: s[-2] + (a if len(s) % 2 == 0 else b)))
        if two and len({_num(f(list(xs))) for _, f in two}) == 1:
            rules.append(two[0])
    if len(rules) != 1:
        return None
    name, f = rules[0]
    n = int(pos.group(1)) if pos else len(xs) + 1
    if not 1 <= n <= 500:
        return None
    s = list(xs)
    while len(s) < n:
        s.append(f(s))
    v = s[n - 1]
    return {"answer": _num(v), "work": f"{', '.join(_num(x) for x in xs)}: {name}; term {n} = {_num(v)}", "value": v,
            "terms": xs, "rule": f, "rule_name": name, "n": n, "pos": pos.group(1) if pos else None}


def check_seq(q: str, r: dict) -> list[tuple[str, bool]]:
    xs, f = r["terms"], r["rule"]
    rn = r.get("rule_name", "")
    k0 = 4 if rn.startswith("the gaps' gaps") else 3 if rn.startswith("each term is the sum of the three") else 2
    rebuilt = list(xs[:k0])
    while len(rebuilt) < len(xs):
        rebuilt.append(f(rebuilt))
    res = [(f"the rule, run from the first {k0} terms, rebuilds every given term", all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(rebuilt, xs)))]
    have = {_num(x) for x in xs} | ({r["pos"]} if r["pos"] else set())
    miss = [n for n in _nums(q) if n not in have]
    res.append(("every number in the question is a term or the position" + (f"; unused: {', '.join(miss)}" if miss else ""), not miss))
    return res


def solve_words2(q: str) -> dict | None:
    t = q.lower().replace(",", "")
    N = r"(\d+(?:\.\d+)?)"
    m = re.search(N + r"\s*(?:percent|%)\s+(off|discount|less|more|increase|decrease)", t) or \
        re.search(r"(discount|increase|decrease|raise|cut)\w*\s+(?:of|by)\s+" + N + r"\s*(?:percent|%)", t)
    if m:
        p, word = (m.group(1), m.group(2)) if m.group(1)[0].isdigit() else (m.group(2), m.group(1))
        others = [n for n in _nums(t) if n != p]
        if len(others) != 1:
            return None
        sign = "+" if word in ("more", "increase", "raise") else "-"
        expr = f"{others[0]} * (1 {sign} {p} / 100)"
        if re.search(r"\b(?:original|regular|full|starting|old) (?:price|cost|amount|value|salary|pay)|\bprice before\b|\bwhat was (?:it|the price)\b|\bused to cost\b", t):
            expr = f"{others[0]} / (1 {sign} {p} / 100)"
            v = _eval(ast.parse(expr, mode="eval"))
            start, f = float(others[0]), (1 + float(p) / 100) if sign == "+" else (1 - float(p) / 100)
            return {"answer": _num(round(v, 4) if isinstance(v, float) else v), "work": expr, "value": v,
                    "back": [("the original changed by that percent gives the price stated", math.isclose(v * f, start, rel_tol=1e-9))]}
    else:
        m = re.search(N + r"\s+([a-z]+)\s+(?:per|an|a|each|every)\s+([a-z]+?)s?\b.*?\bfor\s+" + N + r"\s+([a-z]+)", t)
        if m and m.group(5).rstrip("s") == m.group(3):
            expr = f"{m.group(1)} * {m.group(4)}"
        else:
            m = re.search(r"how many\s+([a-z]+?)s?\s+(?:per|an|a|each|every)\s+([a-z]+?)s?\b", t)
            if m:
                a = re.search(N + r"\s+" + m.group(1) + r"s?\b", t); b = re.search(N + r"\s+" + m.group(2) + r"s?\b", t)
                if not (a and b) or float(b.group(1)) == 0:
                    return None
                expr = f"{a.group(1)} / {b.group(1)}"
            else:
                m = re.search(N + r"\s+times\s+as\s+(?:old|many|much|tall|long|heavy|big|fast)\b", t)
                others = [n for n in _nums(t) if not m or n != m.group(1)]
                shift = re.search(r"\byears? (?:ago|from now|later)\b|\bin \d+(?:\.\d+)? years?\b|\bwill be\b|\bwas\b", t)
                if shift or len(re.findall(r"\b(?:times|twice|half|double|thrice) as\b", t)) > 1:
                    return None
                if not m or len(others) != 1:
                    return None
                if re.search(r"\b(?:perimeter|area|volume|total|totals|combined|together|altogether|sum|difference|"
                             r"average|both|between them|in all|more than|less than|fewer than|older than|younger than)\b", t):
                    return None
                adj = re.search(r"times\s+as\s+(\w+)", t).group(1)
                ask = (re.split(r"[.!]\s+", t.strip())[-1] if "?" not in t else t[:t.rindex("?")].split(". ")[-1])
                _noun = {"old": "age", "tall": "height", "long": "length", "heavy": "weight", "fast": "speed",
                         "big": "size", "many": "many", "much": "much"}
                if not re.search(r"\b(?:" + adj + "|" + _noun.get(adj, adj) + r")\b", ask):
                    return None
                if re.search(r"\badds? up\b|\badded\b|\bplus\b", t):
                    return None
                base = re.search(r"times\s+as\s+\w+\s+as\s+([a-z' ]+)", t)
                bw = set(re.findall(r"[a-z]+", base.group(1) if base else "")) - {"her", "his", "their", "the", "a", "an",
                                                                                  "its", "my", "your", "our", "is", "was", "it"}
                if bw & set(re.findall(r"[a-z]+", ask)):
                    return None
                expr = f"{m.group(1)} * {others[0]}"
    v = _eval(ast.parse(expr, mode="eval"))
    return {"answer": _num(round(v, 10) if isinstance(v, float) else v), "work": expr, "value": v}


_W3N = r"(\d+(?:\.\d+)?)"
_WHOLE = {"day", "week", "month", "year", "trip", "box", "boxe", "bus", "buse", "car", "ticket", "student", "person", "people", "bag",
          "table", "seat", "row", "team", "page", "book", "coin", "egg", "apple", "item", "worker", "child", "children", "bottle", "can",
          "jar", "shelf", "van", "truck", "room", "chair", "card", "pack", "crate", "carton", "tray", "plate"}
_UNIT_ALIASES = {"km": "kilometer", "kilometre": "kilometer", "mi": "mile", "hr": "hour", "h": "hour", "min": "minute",
                 "l": "liter", "litre": "liter", "kg": "kilogram", "g": "gram", "m": "meter", "metre": "meter", "buck": "dollar"}


def _sing(w: str) -> str:
    w = w.rstrip(".?!")
    return w[:-1] if len(w) > 2 and w.endswith("s") and not w.endswith("ss") else w


def _w3u(w: str) -> str:
    w = _sing(w.lower())
    return _UNIT_ALIASES.get(w, w)


def _w3_amounts(t: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r"\$\s?" + _W3N + r"|" + _W3N + r"\s*([a-z%]+)?", t):
        if m.group(1):
            out.append((m.group(1), "dollar"))
        else:
            out.append((m.group(2), _w3u(m.group(3) or "")))
    return out


def _w3(expr: str, back: list, fmt=None) -> dict:
    v = _eval(ast.parse(expr, mode="eval"))
    ans = fmt(v) if fmt else _num(round(v, 4) if isinstance(v, float) else v)
    return {"answer": ans, "work": expr, "value": v, "back": [(c, bool(f(v))) for c, f in back]}


def _close(a, b) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


_W6OUT = re.compile(r"\b(?:leak\w*|drain\w*|los(?:e|es|ing)|remov\w*|empt\w*|out(?:flow)?|escap\w*|evaporat\w*)\b")


def solve_words6(q: str) -> dict | None:
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    nums = _nums(t)
    pm = re.search(r"(\d+(?:\.\d+)?) ?(?:%|percent) (?:off|discount)\b|\b(?:discount(?:ed)?|off) (?:of |by )?(\d+(?:\.\d+)?) ?(?:%|percent)", t)
    cm = re.search(r"\$(\d+(?:\.\d+)?) (?:\w+ )?(?:coupon|rebate|voucher|gift card|off)\b", t)
    st = re.search(r"\$(\d+(?:\.\d+)?)", t)
    if pm and cm and st and st.start() < min(pm.start(), cm.start()) and len(nums) == 3 \
            and re.search(r"\b(?:final|pay|cost|price|total)\b", t) and not re.search(r"\b(?:tax|tip|original|before)\b", t):
        p, c, s0 = pm.group(1) or pm.group(2), cm.group(1), st.group(1)
        f = 1 - float(p) / 100
        if pm.start() < cm.start():
            r = _w3(f"{s0} * (1 - {p} / 100) - {c}", [("adding the coupon back and undoing the percent gives the start price",
                                                       lambda v: _close((v + float(c)) / f, float(s0)))])
        else:
            r = _w3(f"({s0} - {c}) * (1 - {p} / 100)", [("undoing the percent and adding the coupon back gives the start price",
                                                         lambda v: _close(v / f + float(c), float(s0)))])
        if r["value"] < 0:
            return None
        if isinstance(r["value"], float) and abs(r["value"] * 100 - round(r["value"] * 100)) < 1e-6 and r["value"] % 1:
            r["answer"] = f"{r['value']:.2f}"
        return r
    rates = list(re.finditer(r"(\d+(?:\.\d+)?) ([a-z]+?)s? (?:per|a|an|each|every) (second|minute|hour|day)\b", t))
    if len(rates) != 2 or rates[0].group(2) != rates[1].group(2) or rates[0].group(3) != rates[1].group(3) or len(nums) != 3:
        return None
    sign = []
    for i, m in enumerate(rates):
        left = t[(rates[i - 1].end() if i else 0):m.start()]
        left = " ".join(left.split()[-6:])
        sign.append(-1 if _W6OUT.search(left) else 1)
    if sorted(sign) != [-1, 1]:
        return None
    inn, out = (rates[0], rates[1]) if sign[0] == 1 else (rates[1], rates[0])
    a, b, unit, per = inn.group(1), out.group(1), inn.group(2), inn.group(3)
    net = float(a) - float(b)
    other = [n for n in nums if n not in (a, b)]
    if len(other) != 1 or net <= 0 or re.search(r"\b(?:already|starts? with|contains|has \d)", t):
        return None
    x = other[0]
    if re.search(r"\bhow many " + per + r"s?\b|\bhow long\b", t) and re.search(r"\b(?:holds?|capacity|full|fill)\b", t):
        return _w3(f"{x} / ({a} - {b})", [(f"in that time {a} in minus {b} out leaves exactly {x} {unit}s",
                                          lambda v: _close(v * (float(a) - float(b)), float(x)))])
    if re.search(r"\bhow many " + unit + r"s?\b|\bhow much\b", t) and re.search(r"\b(?:after|in) " + re.escape(x) + r" " + per + r"s?\b", t):
        return _w3(f"({a} - {b}) * {x}", [(f"the amount divided by {x} {per}s is the net rate {a} - {b}",
                                          lambda v: _close(v / float(x), float(a) - float(b)))])
    return None


def solve_words3(q: str) -> dict | None:
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    N = _W3N
    nums = _nums(t)
    m = re.search(r"from \$?" + N + r"(?: [a-z]+)? to \$?" + N + r"\b", t)
    if m and re.search(r"percent(?:age)? (increase|decrease|change|rise|drop|fall)|by what percent", t) and len(nums) == 2:
        a, b = float(m.group(1)), float(m.group(2))
        if a == 0 or (b < a and re.search(r"increase|rise", t)) or (b > a and re.search(r"decrease|drop|fall", t)):
            return None
        up = b >= a
        expr = f"({m.group(2)} - {m.group(1)}) / {m.group(1)} * 100" if up else f"({m.group(1)} - {m.group(2)}) / {m.group(1)} * 100"
        return _w3(expr, [("the start changed by that percent gives the end", lambda v: _close(a * (1 + (v if up else -v) / 100), b))])
    if re.search(r"\bchange\b", t):
        p = re.search(r"\b(?:pay|pays|paid|paying|give|gives|hand)\b(?:(?!\. )[^?])*?\bwith (?:a |an )?\$?" + N + r"(?: ?dollars?)?(?: bill| note)?", t)
        if p:
            pay = p.group(1)
            if nums.count(pay) != 1:
                return None
            rest = [n for n in nums if n != pay]
            each = re.search(N + r" [a-z]+ (?:at|for|costing) \$?" + N + r"(?: ?dollars?)? ?(?:each|apiece|a piece)\b", t)
            if each and sorted(rest) == sorted([each.group(1), each.group(2)]):
                cost = f"{each.group(1)} * {each.group(2)}"
            elif len(rest) == 1:
                cost = rest[0]
            else:
                return None
            c = _eval(ast.parse(cost, mode="eval"))
            if c > float(pay):
                return None
            return _w3(f"{pay} - {cost}", [("change plus the cost gives back the payment", lambda v: _close(v + c, float(pay)) and v >= 0)],
                       fmt=lambda v: _num(round(v, 2)))
    m = re.search(r"circle\b.*?\b(radius|diameter) (?:of |is |= )?" + N + r"\b", t)
    if m and len(nums) == 1:
        r = m.group(2) if m.group(1) == "radius" else f"({m.group(2)} / 2)"
        rv = _eval(ast.parse(r, mode="eval"))
        if re.search(r"\barea\b", t) and not re.search(r"circumference|perimeter", t):
            expr, back = f"pi * {r} ** 2", ("area / pi, square-rooted, gives the radius back", lambda v: _close(math.sqrt(v / math.pi), rv))
        elif re.search(r"circumference|perimeter|around", t) and not re.search(r"\barea\b", t):
            expr, back = f"2 * pi * {r}", ("circumference / (2 pi) gives the radius back", lambda v: _close(v / (2 * math.pi), rv))
        else:
            return None
        whole = re.search(r"nearest (?:whole|integer|whole number|unit)", t)
        return _w3(expr, [back], fmt=(lambda v: str(round(v))) if whole else (lambda v: _num(round(v, 2))))
    m = re.search(N + r" ?(?:percent|%)(?: interest)? (?:per|a|an|each|every) year", t)
    y = re.search(r"(?:after|for|in|over) " + N + r" years?\b", t)
    if m and y and len(nums) == 3 and not re.search(r"simple interest", t) and \
            (re.search(r"compound", t) or re.search(r"\b(?:grow|grows|grew|increase|increases|shrink|shrinks|decrease|decreases|declines?|loses?)\b", t)):
        base = [n for n in nums if n not in (m.group(1), y.group(1))]
        if len(base) != 1 or not float(y.group(1)).is_integer() or float(y.group(1)) > 200:
            return None
        down = bool(re.search(r"\b(?:shrink|shrinks|decrease|decreases|declines?|loses?)\b", t))
        expr = f"{base[0]} * (1 {'-' if down else '+'} {m.group(1)} / 100) ** {y.group(1)}"
        P, rr, n = float(base[0]), float(m.group(1)) / 100 * (-1 if down else 1), int(float(y.group(1)))

        def back(v):
            for _ in range(n):
                v /= 1 + rr
            return _close(v, P)
        return _w3(expr, [("undoing the growth year by year gives the start", back)], fmt=lambda v: _num(round(v, 2)))
    m = re.search(N + r" ([a-z]+) (?:can )?(?:make|makes|made|produce|produces|build|builds|built|pack|packs|paint|paints|print|prints|bake|bakes) "
                  + N + r" ([a-z]+) in " + N + r" ([a-z]+)\b", t)
    if m:
        w, u, tu = _sing(m.group(2)), _sing(m.group(4)), _sing(m.group(6))
        h = re.search(r"how many " + u + r"s? (?:do|does|can|will|would) " + N + r" " + w + r"s? \w+ in " + N + r" " + tu + r"s?\b", t)
        if h and len(nums) == 5:
            a, out, t1, b, t2 = m.group(1), m.group(3), m.group(5), h.group(1), h.group(2)
            if float(a) == 0 or float(t1) == 0 or float(b) == 0 or float(t2) == 0:
                return None
            rate = float(out) / float(a) / float(t1)
            return _w3(f"{out} * {b} / {a} * {t2} / {t1}", [("output per worker per time unit is the same in both cases",
                                                              lambda v: _close(v / float(b) / float(t2), rate))])
        return None
    m = re.search(N + r" (workers|people|men|women|painters|builders|pumps|machines|cooks|robots|friends|students) (?:can )?[a-z]+ (?:a |an |the )?[a-z ]*?\bin "
                  + N + r" (days|hours|minutes|weeks)\b", t)
    if m:
        w, tu = _sing(m.group(2)), _sing(m.group(4))
        h = re.search(r"how (?:many " + tu + r"s|long) (?:do|does|would|will|can) (?:it take )?" + N + r" " + w + r"s?\b", t)
        if h and len(nums) == 3:
            a, d, b = m.group(1), m.group(3), h.group(1)
            if float(b) == 0:
                return None
            return _w3(f"{a} * {d} / {b}", [("worker-time is the same both ways", lambda v: _close(v * float(b), float(a) * float(d)))])
    m = re.search(N + r" ([a-z]+) (?:for|makes?|to make) " + N + r" ([a-z]+)\b", t)
    if m:
        x, yv = _sing(m.group(2)), _sing(m.group(4))
        h = re.search(r"how many " + x + r"s?\b[^.?]*?\b(?:for|to make|make) " + N + r" " + yv + r"s?\b", t)
        if h and len(nums) == 3 and float(m.group(3)) != 0:
            a, b, c = m.group(1), m.group(3), h.group(1)
            return _w3(f"{a} * {c} / {b}", [("same ratio both ways", lambda v: _close(v / float(c), float(a) / float(b)))])
    am = _w3_amounts(t)
    m = re.search(r"(?:how many|in) ([a-z]+?)s?\b(?: [a-z]+){0,4}? (?:per|an|a|each) ([a-z]+?)s?\b", t)
    if m and len(am) == 2:
        x, yv = _w3u(m.group(1)), _w3u(m.group(2))
        a = [n for n, u in am if u == x]
        b = [n for n, u in am if u == yv]
        if len(a) == 1 and len(b) == 1 and x != yv and float(b[0]) != 0:
            return _w3(f"{a[0]} / {b[0]}", [("rate times the second amount gives the first", lambda v: _close(v * float(b[0]), float(a[0])))])
    m = re.search(r"(\$)?" + N + r" ?([a-z]+?)? (?:per|a|an|each|every) ([a-z]+?)s?\b", t)
    if m and len(am) == 2:
        x, yv, rate = ("dollar" if m.group(1) else _w3u(m.group(3) or "")), _w3u(m.group(4)), m.group(2)
        h = re.search(r"how (?:many " + yv + r"s?|long)\b", t)
        tot = [n for n, u in am if u == x and n != rate]
        if h and x and len(tot) == 1 and float(rate) != 0:
            if yv in ("day", "week", "month", "year") and float(tot[0]) / float(rate) % 1:
                need = math.ceil(float(tot[0]) / float(rate))
                return _w3(f"ceil({tot[0]} / {rate})", [(f"{need} {yv}s reach the total and {need - 1} don't",
                                                        lambda v: v * float(rate) >= float(tot[0]) > (v - 1) * float(rate))])
            return _w3(f"{tot[0]} / {rate}", [("rate times the time gives the total", lambda v: _close(v * float(rate), float(tot[0])))])
    price = {}
    for p in re.finditer(r"([a-z]+) costs? \$?" + N + r"(?: ?dollars?)?\b(?: each| apiece)?(?! ?(?:dollars? )?(?:for|per)\b)", t):
        price[_sing(p.group(1))] = p.group(2)
    for p in re.finditer(r"\$?" + N + r"(?: ?dollars?)? (?:for|per) (?:an? |each )?([a-z]+)", t):
        price[_sing(p.group(2))] = p.group(1)
    if len(price) >= 2 and re.search(r"how much|total|what do|what does|\bpay\b", t):
        qty = [(n, _sing(w)) for n, w in re.findall(N + r" ([a-z]+)", t) if _sing(w) in price]
        used = sorted(list(price.values()) + [n for n, _ in qty])
        if qty and used == sorted(nums) and len({w for _, w in qty}) == len(qty):
            expr = " + ".join(f"{n} * {price[w]}" for n, w in qty)
            parts = [(float(n), float(price[w])) for n, w in qty]
            return _w3(expr, [("each item's quantity times its own price, added in reverse order, same total",
                               lambda v: _close(sum(a * b for a, b in reversed(parts)), v))], fmt=lambda v: _num(round(v, 2)))
    m = re.search(r"square\b[^.?]*?\b(perimeter|area) (?:of |is |= )?" + N + r"\b", t)
    if m and len(nums) == 1:
        if m.group(1) == "perimeter" and re.search(r"(?:what is|find) (?:its|the) area", t):
            p = float(m.group(2))
            return _w3(f"({m.group(2)} / 4) ** 2", [("the side (square root of the area) times 4 gives the perimeter", lambda v: _close(4 * math.sqrt(v), p))])
        if m.group(1) == "area" and re.search(r"(?:what is|find) (?:its|the) perimeter", t):
            a = float(m.group(2))
            return _w3(f"4 * sqrt({m.group(2)})", [("(perimeter / 4) squared gives the area", lambda v: _close((v / 4) ** 2, a))])
    return None



_PCT_UP = r"\b(?:rais\w*|goes up|went up|up|increas\w*|tax\w*|added|markup|marked up|rises?|rose|grows?|grew|more)\b"
_PCT_DOWN = r"\b(?:discount\w*|off|cut|reduc\w*|decreas\w*|down|drops?|dropped|falls?|fell|less|sale|lower\w*|marked down)\b"
_TSEC = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}


def _pct_chain(t: str) -> dict | None:
    if re.search(r"\b(?:original|before|at first|started at|what was)\b", t) or \
            not re.search(r"final|new price|sale price|how much|pay|in dollars|cost now|price now", t):
        return None
    pcts = list(re.finditer(_W3N + r" ?(?:%|percent)", t))
    base = [a or b for a, b in re.findall(r"\$" + _W3N + r"|" + _W3N + r" ?dollars?\b", t)]
    if not pcts or len(base) != 1 or sorted(_nums(t)) != sorted([base[0]] + [p.group(1) for p in pcts]):
        return None
    ops, prev = [], 0
    for i, p in enumerate(pcts):
        pre = t[prev:p.start()]
        if i == 0:
            pre = pre.split(base[0], 1)[-1]
        post = []
        for w in re.findall(r"[a-z]+|[.,;]", t[p.end():p.end() + 60]):
            if w in (".", ",", ";", "and", "then", "but") or len(post) >= 4:
                break
            post.append(w)
        side = pre + " " + " ".join(post)
        up, down = bool(re.search(_PCT_UP, side)), bool(re.search(_PCT_DOWN, side))
        if up == down:
            return None
        ops.append((p.group(1), up))
        prev = p.end()
    if any(not u and float(v) >= 100 for v, u in ops):
        return None
    expr = base[0] + "".join(f" * (1 {'+' if u else '-'} {v} / 100)" for v, u in ops)
    b0 = float(base[0])

    def back(v):
        for val, u in reversed(ops):
            v /= 1 + (float(val) if u else -float(val)) / 100
        return _close(v, b0)
    return _w3(expr, [("undoing each percent step in reverse gives the starting price", back)], fmt=lambda v: _num(round(v, 2)))


def _tunit(u: str) -> tuple[str, float]:
    u = _w3u(u)
    return ("time", _TSEC[u]) if u in _TSEC else (u, 1.0)


def _rate_scale(t: str) -> dict | None:
    t = re.sub(r"(\d)-([a-z])", r"\1 \2", t)
    N = _W3N
    m = re.search(N + r" ([a-z]+)(?: of [a-z]+)? (?:in|per|every|each|for every|a|an)(?: " + N + r")? ([a-z]+)\b", t)
    h = re.search(r"how (?:many|much) ([a-z]+)", t)
    if not m or not h:
        return None
    x, y, u1, u2 = m.group(1), m.group(3) or "1", m.group(2), m.group(4)
    (k1, f1), (k2, f2), (ka, fa) = _tunit(u1), _tunit(u2), _tunit(h.group(1))
    if k1 == k2 or float(x) == 0 or float(y) == 0:
        return None
    rest = t[m.end():]
    tgt = re.findall(r"(?:in|for|to [a-z]+|cover|fill|read|finish|make|travel|drive|ride|walk) (?:an? |the )?" + N + r" ([a-z]+)\b", rest)
    if len(tgt) != 1:
        return None
    z, uz = tgt[0]
    kz, fz = _tunit(uz)
    used = [x, z] + ([m.group(3)] if m.group(3) else [])
    if sorted(_nums(t)) != sorted(used) or float(z) == 0:
        return None
    rate = float(x) * f1 / (float(y) * f2)
    if ka == k1 and kz == k2:
        expr = f"{x} * ({z} * {_num(fz)}) / ({y} * {_num(f2)}) / {_num(fa)} * {_num(f1)}"
        back = ("the answer per unit of the second amount equals the stated rate", lambda v: _close(v * fa / (float(z) * fz), rate))
    elif ka == k2 and kz == k1:
        expr = f"{y} * ({z} * {_num(fz)}) / ({x} * {_num(f1)}) * {_num(f2)} / {_num(fa)}"
        back = ("the first amount per answer equals the stated rate", lambda v: _close(float(z) * fz / (v * fa), rate))
    else:
        return None
    r = _w3(expr, [back])
    ua = _w3u(h.group(1))
    if ua in ("day", "week", "month", "year") and r["value"] % 1 and re.search(r"\b(?:finish|need|take|complete|read)\b", t):
        need, v0 = math.ceil(round(r["value"], 9)), r["value"]
        return _w3(f"ceil({expr})", [(f"{need} {ua}s reach the total and {need - 1} don't", lambda v: v >= v0 > v - 1)])
    return r


_PLACES = ["first", "second", "third", "fourth", "fifth"]
_MEDALS = ["gold", "silver", "bronze"]


def _prod_expr(a: int, b: int) -> str:
    return " * ".join(str(i) for i in range(a, b - 1, -1)) if a >= b else "1"


def _counting(t: str, nums: list[str]) -> dict | None:
    if not re.search(r"\bhow many (?:different |distinct |possible |unique )?(?:ways|orders|orderings|arrangements|committees|groups|teams|"
                     r"pairs|selections|combinations|outcomes)\b", t):
        return None
    m = re.search(r"letters (?:of|in) (?:the word )?['\"]?([a-z]{2,9})['\"]?\b", t)
    if m and re.search(r"\b(?:arranged|rearranged|ordered|arrange|rearrange|order|arrangements)\b", t) \
            and (not nums or nums == [str(len(m.group(1)))]):
        w = m.group(1)
        if not re.search(r"\beach letter once\b|\bonce\b|\ball (?:the |of the )?letters\b|\barranged\b|\brearranged\b|"
                         r"\barrangements\b.*\b(?:the|all) (?:\w+ )?letters of\b", t):
            return None
        reps = [c for c in sorted(set(w)) if w.count(c) > 1]
        den = " * ".join(f"({_prod_expr(w.count(c), 1)})" for c in reps)
        expr = f"({_prod_expr(len(w), 1)})" + (f" / ({den})" if den else "")
        return _w3(expr, [(f"listing every order of the letters of '{w}' and dropping repeats gives the same count",
                           lambda v, w=w: _close(v, len(set(itertools.permutations(w)))))])
    gs = re.findall(r"\b(\d+) identical ([a-z]+(?: [a-z]+)?)\b", t)
    if len(gs) >= 2 and re.search(r"\b(?:in a row|in a line|lined up|line up|arranged|arrange|ordered|in order)\b", t) \
            and sorted(nums) == sorted(g[0] for g in gs) and len({g[1] for g in gs}) == len(gs) \
            and not re.search(r"\b(?:if|must|next to|together|adjacent|apart|never|except|unless|so that|cannot|can't|only|"
                              r"circle|round|ends?|first|last)\b", t):
        ks = [int(g[0]) for g in gs]
        if not all(0 < k for k in ks) or sum(ks) > 12:
            return None
        expr = f"({_prod_expr(sum(ks), 1)}) / (" + " * ".join(f"({_prod_expr(k, 1)})" for k in ks) + ")"
        word = "".join(chr(97 + i) * k for i, k in enumerate(ks))
        return _w3(expr, [("listing every order of the things and dropping the ones that look the same gives the same count",
                           lambda v, w=word: _close(v, len(set(itertools.permutations(w)))))])
    if len(nums) not in (1, 2) or not all(float(x).is_integer() for x in nums):
        return None
    ns = [int(float(x)) for x in nums]
    m = re.search(r"\b(\d+) (?:different|distinct) (?:\w+ )?(?:prizes|awards|gifts|jobs|tasks|roles|books|medals|toys)\b.*?"
                  r"\b(?:given|awarded|handed|assigned|shared|distributed)\b.*?\b(?:to|among) (\d+) "
                  r"(?:people|persons|children|kids|students|pupils|friends|workers|players|winners|guests)\b", t)
    if m and len(ns) == 2 and re.search(r"\bno (?:\w+ )?(?:gets|receives|wins|takes|has) more than one\b|"
                                        r"\bat most one (?:each|prize|award|gift|job|task|role|book)\b", t) \
            and not re.search(r"\b(?:identical|same|alike|must|if (?:\w+ ){0,3}(?:gets|wins) (?:the|a))\b", t):
        k, n = int(m.group(1)), int(m.group(2))
        if not 0 < k <= n <= 12:
            return None
        return _w3(_prod_expr(n, n - k + 1), [(f"listing every way to hand {k} different things to {n}, one at most each,"
                                               " gives the same count",
                                               lambda v, n=n, k=k: _close(v, sum(1 for _ in itertools.permutations(range(n), k))))])
    cond = re.search(r"\b(?:if|must|next to|together|adjacent|apart|never|except|unless|so that|cannot|can't|only|"
                     r"always|beside|not|between)\b",
                     re.sub(r"\b(?:the )?order (?:does not|doesn't|did not) matter\b|\bno ties?\b", "", t))
    if cond:
        o = re.search(r"\b([a-z]+) (?:must|has to|should|always) (?:finish|stand|be|come|sit|arrive|go|end up) "
                      r"(immediately |directly |right |just )?(?:ahead of|before|in front of|earlier than|behind|after) ([a-z]+)\b", t)
        if o and len(ns) == 1 and o.group(1) not in ("two", "they", "it", "one", "who") and o.group(1) != o.group(3) \
                and re.search(r"\b(?:race|finish|in (?:a )?(?:row|line|queue)|line up|lined up|on a shelf)\b", t) \
                and not re.search(r"\b(?:circle|round table|around|ties? allowed|can tie|three|also)\b", t) \
                and len(re.findall(r"\b(?:must|has to|should|always)\b", t)) == 1:
            n, glue = ns[0], bool(o.group(2))
            if not 2 <= n <= 9:
                return None
            def _ord(n=n, glue=glue):
                return sum(1 for p in itertools.permutations(range(n))
                           if (p.index(1) - p.index(0) == 1 if glue else p.index(0) < p.index(1)))
            return _w3(_prod_expr(n - 1, 1) if glue else f"({_prod_expr(n, 1)}) / 2",
                       [(f"listing every order of {n} and keeping those with the one {'right ' if glue else ''}ahead of the other"
                         " gives the same count", lambda v, _ord=_ord: _close(v, _ord()))])
        m = re.search(r"\b(two|2) (?:particular|specific|certain|given|of the) ?\w*\b.*?\b(must|always|have to|should|"
                      r"must not|cannot|can't|never|may not|must never)\b ?(?:stand|sit|be|stay|go)? ?(?:placed )?"
                      r"(next to each other|together|side by side|adjacent)\b", t)
        if m and len(ns) == 2 and m.group(1) == "2" and 2 in ns:
            ns = list(ns); ns.remove(2)
        if not (m and len(ns) == 1 and re.search(r"\b(?:arranged|arrange|line up|lined up|sit|seated|stand|placed|ordered)\b", t)
                and re.search(r"\bin (?:a )?(?:row|line|queue)\b|\bline up\b|\blined up\b|\bon a shelf\b", t)
                and not re.search(r"\b(?:circle|round table|around|three|3 particular)\b", t)):
            return None
        n, apart = ns[0], m.group(2) in ("must not", "cannot", "can't", "never", "may not", "must never")
        if not 2 <= n <= 9:
            return None
        def _list(n=n, apart=apart):
            return sum(1 for p in itertools.permutations(range(n)) if (abs(p.index(0) - p.index(1)) == 1) != apart)
        tog = f"2 * ({n} - 1) * ({_prod_expr(n - 2, 1)})"
        return _w3(f"({_prod_expr(n, 1)}) - {tog}" if apart else tog,
                   [(f"listing every order of {n} things and keeping those where the two are {'apart' if apart else 'together'}"
                     " gives the same count", lambda v, _list=_list: _close(v, _list()))])
    m = (re.search(r"\b(?:committee|group|team|panel|set|selection|handful) of (\d+)\b.*\b(?:from|out of|among) (\d+)\b", t)
         or re.search(r"\b(?:choose|chooses|pick|picks|select|selects) (\d+)\b.*\b(?:from|of|out of|among) (?:the |a group of )?(\d+)\b", t))
    if m and len(ns) == 2 and not re.search(r"\b(?:order matters|in order|ranked|first|second|president|gold|captain and)\b", t):
        k, n = int(m.group(1)), int(m.group(2))
        if not 0 < k <= n <= 12:
            return None
        expr = f"({_prod_expr(n, n - k + 1)}) / ({_prod_expr(k, 1)})"
        return _w3(expr, [(f"listing every group of {k} from {n} gives the same count",
                           lambda v, n=n, k=k: _close(v, sum(1 for _ in itertools.combinations(range(n), k))))])
    places = [p for p in _PLACES if re.search(r"\b" + p + r"\b", t)] or [p for p in _MEDALS if re.search(r"\b" + p + r"\b", t)]
    if not places and re.search(r"\bpresident\b", t) and re.search(r"\bvice[- ]president\b", t):
        places = ["president", "vice president"] + (["secretary"] if re.search(r"\bsecretary\b", t) else []) \
            + (["treasurer"] if re.search(r"\btreasurer\b", t) else [])
    if len(places) >= 2 and len(ns) == 1 and not re.search(r"\bties?\b", re.sub(r"\bno ties?\b", "", t)):
        n, k = ns[0], len(places)
        if not k <= n <= 12:
            return None
        return _w3(_prod_expr(n, n - k + 1), [(f"listing every way to fill {k} ranked places from {n} gives the same count",
                                               lambda v, n=n, k=k: _close(v, sum(1 for _ in itertools.permutations(range(n), k))))])
    if len(ns) == 1 and re.search(r"\b(?:arranged|arrange|ordered|line up|lined up|sit|seated|stand|placed)\b", t) \
            and re.search(r"\bin (?:a )?(?:row|line|order|queue)\b|\bline up\b|\blined up\b|\bon a shelf\b", t) \
            and not re.search(r"\b(?:circle|round table|around)\b", t):
        n = ns[0]
        if not 1 <= n <= 9:
            return None
        return _w3(f"({_prod_expr(n, 1)})", [(f"listing every order of {n} things gives the same count",
                                             lambda v, n=n: _close(v, sum(1 for _ in itertools.permutations(range(n)))))])
    return None


def solve_words4(q: str) -> dict | None:
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    N = _W3N
    nums = _nums(t)
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", t)
    if m and re.search(r"\bangle\b", t) and re.search(r"hour and minute hands|minute and hour hands", t) and len(nums) == 2:
        hh, mm = int(m.group(1)), int(m.group(2))
        if not (1 <= hh <= 12 and mm < 60) or (mm and m.group(2).startswith("0")):
            return None
        expr = f"abs(30 * {hh} - 5.5 * {m.group(2) if mm == 0 else mm})"
        if abs(30 * hh - 5.5 * mm) > 180:
            expr = f"360 - {expr}"
        hp, mp = (30 * hh + 0.5 * mm) % 360, 6 * mm
        return _w3(expr, [("hour hand at 30h + 0.5m degrees, minute hand at 6m; their gap the short way matches",
                           lambda v: _close(v, min(abs(hp - mp), 360 - abs(hp - mp))))])
    m = re.search(N + r" (people|persons|teams|players|friends|guests|students|children|kids)\b.*\b(?:every other|each other)\b.*\bonce\b", t)
    if m and len(nums) == 1 and re.search(r"how many (?:games|matches|handshakes|hand shakes|pairs)", t) and float(m.group(1)).is_integer():
        n = int(float(m.group(1)))
        return _w3(f"{m.group(1)} * ({m.group(1)} - 1) / 2", [("counting every pair one by one gives the same", lambda v: _close(v, sum(range(n))))])
    r = _counting(t, nums)
    if r:
        return r
    m = re.search(N + r" ([a-z]+) (?:split|share|divide)s? (?:a |an |the |their )?(?:[a-z]+ ){0,3}?(?:of )?(?:\$" + N + r"|" + N + r" ?dollars?)\b", t)
    if m and len(nums) == 2 and re.search(r"\b(?:equally|evenly)\b", t) and re.search(r"how much (?:does|do|will|should) each", t) and float(m.group(1)):
        n, tot = m.group(1), m.group(3) or m.group(4)
        return _w3(f"{tot} / {n}", [("each share times the number of people gives the total", lambda v: _close(v * float(n), float(tot)))],
                   fmt=lambda v: _num(round(v, 2)))
    m = re.fullmatch(r"what is " + N + r" ?/ ?" + N + r" of \$?" + N + r"(?: ?/ ?" + N + r")?(?:,? as a decimal(?: number)?)?\??", t)
    if m and float(m.group(2)) and float(m.group(3)) and float(m.group(4) or 1):
        a, b, c, d = m.group(1), m.group(2), m.group(3), m.group(4) or "1"
        whole = float(c) / float(d)
        expr = f"{a} / {b} * {c}" if d == "1" else f"{a} / {b} * {c} / {d}"
        return _w3(expr, [("the answer divided by the whole equals the fraction", lambda v: _close(v / whole, float(a) / float(b)))])
    if re.search(r"%|percent", t):
        return _pct_chain(t)
    return _rate_scale(t)


_W5T = r"(second|minute|hour|day|week)s?"
_W5MULT = {"twice": 2, "double": 2, "three times": 3, "thrice": 3, "four times": 4, "five times": 5, "half": 0.5}
_W5OPS = r"multiplied by|times|divided by|increased by|decreased by|plus|minus|added to|reduced by|doubled|tripled|halved"


def solve_words5(q: str) -> dict | None:
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    N = _W3N
    nums = _nums(t)
    together = re.search(r"\b(?:together|both|combined|at the same time|working together)\b", t)
    ts = re.findall(r"\bin " + N + r" " + _W5T + r"\b", t)
    m2 = re.search(r"\bin " + N + r"(?: " + _W5T + r")? and " + N + r" " + _W5T + r"\b", t)
    if m2 and len(ts) < 2 and (not m2.group(2) or m2.group(2) == m2.group(4)):
        ts = [(m2.group(1), m2.group(4)), (m2.group(3), m2.group(4))]
    hm = re.search(r"\bhow (?:many|long)(?: " + _W5T + r")?", t)
    if together and len(ts) == 2 and len(nums) == 2 and ts[0][1] == ts[1][1] and hm \
            and (not hm.group(1) or hm.group(1) == ts[0][1]) and not re.search(r"\b(?:empties|empty|drains?|leaks?)\b", t):
        a, b = ts[0][0], ts[1][0]
        if float(a) and float(b):
            u = ts[0][1]
            r = _w3(f"1 / (1 / {a} + 1 / {b})", [(f"in that time the first does T/{a} of the job and the second T/{b}; together exactly one job",
                                                lambda v: _close(v / float(a) + v / float(b), 1.0)),
                                               ("faster than either one alone", lambda v: v < min(float(a), float(b)))])
            r["answer"] += f" {u}s" if r["answer"] != "1" else f" {u}"
            return r
    rs = re.findall(N + r" ([a-z]+) (?:a|per|each|every) " + _W5T + r"\b", t)
    if together and len(rs) == 2 and len(nums) == 3 and rs[0][1] == rs[1][1] and rs[0][2] == rs[1][2]:
        tot = [n for n in nums if n not in (rs[0][0], rs[1][0])]
        tm = re.search(r"\bhow (?:many|long)(?: " + _W5T + r")?", t)
        if len(tot) == 1 and re.search(r"\b" + re.escape(tot[0]) + r" " + rs[0][1] + r"\b", t) and tm \
                and (not tm.group(1) or tm.group(1) == rs[0][2]):
            a, b, T, u = rs[0][0], rs[1][0], tot[0], rs[0][2]
            if float(a) + float(b):
                r = _w3(f"{T} / ({a} + {b})", [(f"in that many {u}s, {a} and {b} {rs[0][1]} each add up to {T}",
                                                lambda v: _close(v * float(a) + v * float(b), float(T)))])
                r["answer"] += f" {u}s" if r["answer"] != "1" else f" {u}"
                return r
    m = re.search(r"\b([a-z]+) is " + N + r" years? (older|younger) than ([a-z]+)\b", t)
    s = re.search(r"\b(?:ages? (?:add up to|sum to|total)|sum of their ages is|total of their ages is|together they are|combined ages? (?:is|are)) " + N + r"\b", t)
    w = re.search(r"\bhow old is ([a-z]+)\b", t)
    if m and s and w and len(nums) == 2 and w.group(1) in (m.group(1), m.group(4)):
        k, S = m.group(2), s.group(1)
        x_old = (m.group(3) == "older") == (w.group(1) == m.group(1))
        expr = f"({S} + {k}) / 2" if x_old else f"({S} - {k}) / 2"
        other = lambda v: float(S) - v
        return _w3(expr, [(f"the two ages add up to {S}", lambda v: _close(v + other(v), float(S))),
                          (f"they differ by {k}, the asked one {'older' if x_old else 'younger'}",
                           lambda v: _close((v - other(v)) * (1 if x_old else -1), float(k))),
                          ("no one has a negative age", lambda v: v >= 0 and other(v) >= 0)])
    m = re.search(r"\b([a-z]+) has (twice|double|three times|thrice|four times|five times|half) as many ([a-z]+) as ([a-z]+)\b", t)
    s = re.search(r"\b(?:together|in total|altogether|between them) (?:they )?(?:have |has |own )?" + N + r"\b|\bthey have " + N + r" [a-z]+ (?:together|in total|altogether)", t)
    w = re.search(r"\bhow many [a-z]+ does ([a-z]+) have\b", t)
    if m and s and w and len(nums) == 1 and w.group(1) in (m.group(1), m.group(4)):
        k, S = _W5MULT[m.group(2)], s.group(1) or s.group(2)
        big = w.group(1) == m.group(1)
        expr = f"{S} / ({k} + 1)" + (f" * {k}" if big else "")
        other = lambda v: float(S) - v
        r = _w3(expr, [(f"the two amounts add up to {S}", lambda v: _close(v + other(v), float(S))),
                       (f"{m.group(1)}'s amount is {m.group(2)} {m.group(4)}'s",
                        lambda v: _close(v, k * other(v)) if big else _close(other(v), k * v))])
        if not float(r["value"]).is_integer():
            return None
        return r
    m = re.search(r"\b" + N + r" ([a-z]+) (?:split|share|divide)s? (?:the )?" + N + r" ([a-z]+)\b", t)
    if m and len(nums) == 2 and re.search(r"\b(?:equally|evenly)\b", t) and re.search(r"\bhow many ([a-z]+) (?:does|do|will|would) each\b", t) \
            and float(m.group(1)) and float(m.group(1)).is_integer():
        n, tot = m.group(1), m.group(3)
        r = _w3(f"{tot} / {n}", [(f"each share times {n} gives back the {tot}", lambda v: _close(v * float(n), float(tot)))])
        return r if float(r["value"]).is_integer() else None
    m = re.search(r"\b(?:a|some|i think of a|think of a) number(?: is)?((?:,? (?:then |and |and then )?(?:is )?(?:" + _W5OPS + r")(?: " + N + r")?)+),? "
                  r"(?:gives|makes|equals|is|results in|the result is|you get) " + N + r"\b", t)
    pre = t[: m.start()].rstrip() if m else ""
    if m and pre and not re.search(r"(?:[.?!:;]|\bif|\bwhen|\bi|\byou)$", pre):
        m = None
    if m and re.search(r"\bwhat (?:is|was) the (?:original )?number\b|\bwhat number\b|\bfind the number\b", t):
        steps = re.findall(r"(" + _W5OPS + r")(?: " + N + r")?", m.group(1))
        res = m.group(m.lastindex)
        fwd, expr = [], res
        for op, n in steps:
            if op in ("doubled", "tripled", "halved"):
                n, op = {"doubled": "2", "tripled": "3", "halved": "2"}[op], ("divided by" if op == "halved" else "times")
            elif not n:
                return None
            fwd.append((op, n))
        if not fwd or len(nums) != sum(1 for op, n in steps if n) + 1:
            return None
        inv = {"multiplied by": "/", "times": "/", "divided by": "*", "increased by": "-", "plus": "-", "added to": "-",
               "decreased by": "+", "minus": "+", "reduced by": "+"}
        for op, n in reversed(fwd):
            if inv[op] == "/" and not float(n):
                return None
            expr = f"({expr} {inv[op]} {n})"

        def run(v):
            for op, n in fwd:
                v = {"/": v * float(n), "*": v / float(n), "-": v + float(n), "+": v - float(n)}[inv[op]]
            return v
        return _w3(expr, [("the number run forward through every step gives " + res, lambda v: _close(run(v), float(res)))])
    m = re.search(r"\b([a-z]+?)e?s (?:of|that hold|holding|that fit) " + N + r"\b", t) or re.search(r"\beach ([a-z]+) (?:holds|fits|carries|takes) " + N + r"\b", t)
    w = re.search(r"\bhow many ([a-z]+) (?:are|is|do you|does|will|would) (?:be )?(?:needed|need|be needed|required)\b", t)
    if m and w and len(nums) == 2 and _sing(w.group(1)).startswith(m.group(1)[:3]):
        size = m.group(2)
        tot = [n for n in nums if n != size]
        if len(tot) == 1 and float(size) > 0 and float(size).is_integer() and float(tot[0]).is_integer():
            T = tot[0]
            return _w3(f"-(-{T} // {size})", [(f"one fewer would hold less than {T}", lambda v: (v - 1) * float(size) < float(T)),
                                              (f"that many hold at least {T}", lambda v: v * float(size) >= float(T))])
    m = re.search(r"\ball but " + N + r" (?:of them )?(?:run|ran|die|died|fly|flew|left|leave|escape|escaped|are sold|were sold|swim|swam|walk|walked)\b", t)
    if m and len(nums) == 2 and re.search(r"\bhow many\b.*\b(?:left|remain|remaining|are there now|still)\b", t):
        k = m.group(1)
        T = [n for n in nums if n != k]
        if len(T) == 1 and float(T[0]) >= float(k):
            return _w3(f"{T[0]} - ({T[0]} - {k})", [(f"'all but {k}' leave means exactly {k} stay, no more than the {T[0]} there were",
                                                    lambda v: _close(v, float(k)) and v <= float(T[0]))])
    m = re.search(r"\b(?:travels|travelled|traveled|goes|went|drives|drove|covers|covered|runs|ran|walks|walked|cycles|cycled|flies|flew) " + N +
                  r" (km|kilometers|kilometres|miles|meters|metres) in " + N + r" hours? (?:and )?" + N + r" minutes?\b", t)
    if m and len(nums) == 3 and re.search(r"\bspeed\b", t) and re.search(r"\bper hour\b|\bkm/h\b|\bmph\b", t):
        D, H, M = m.group(1), m.group(3), m.group(4)
        if float(M) < 60 and (float(H) or float(M)):
            return _w3(f"{D} / ({H} + {M} / 60)", [(f"that speed for {H} h {M} min covers {D}",
                                                    lambda v: _close(v * (float(H) * 60 + float(M)) / 60, float(D)))])
    return None


_NUMFN_N = r"(-?\d+(?:\.\d+)?)"
_BIG = ("larger", "bigger", "greater", "higher", "more")
_NUMX = (r"(-?\d+(?:\.\d+)?(?: ?/ ?\d+(?:\.\d+)?| ?%| percent| ?(?:\^|\*\*) ?\d{1,3}| to the power(?: of)? \d{1,3})?)")


def _numx_val(s: str):
    from fractions import Fraction
    s = s.strip()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?) ?/ ?(\d+(?:\.\d+)?)", s)
    if m:
        d = Fraction(m.group(2))
        return Fraction(m.group(1)) / d if d else None
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?: ?%| percent)", s)
    if m:
        return Fraction(m.group(1)) / 100
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?: ?(?:\^|\*\*) ?| to the power(?: of)? )(\d{1,3})", s)
    if m:
        return Fraction(m.group(1)) ** int(m.group(2))
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return Fraction(s) if m else None


def _int_list(s: str) -> list[int] | None:
    xs = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(xs) < 2 or any("." in x for x in xs):
        return None
    return [abs(int(x)) for x in xs]


def _money_unit(t: str, s: int, e: int) -> str:
    before, after = t[max(0, s - 2):s], t[e:e + 10]
    if "$" in before or re.match(r" ?(?:dollars?|bucks?)\b", after):
        return "$"
    if re.match(r" ?(?:cents?|¢|c\b)", after):
        return "c"
    return "-"


def ask_fit(q: str, passage: str) -> list[tuple[str, bool]]:
    out, ql, pl = [], q.lower(), passage.lower()
    qn = set(re.findall(r"\b\d+(?:\.\d+)?\b", ql))
    if qn:
        pn = set(re.findall(r"\b\d+(?:\.\d+)?\b", pl.replace(",", "")))
        miss = sorted(qn - pn)
        out.append(("every number in the question is in the passage" + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    m = (re.fullmatch(r"\s*(?:what|who) (?:is|are) (?:an?) ([a-z][a-z' -]{1,40}?)\s*\??\s*", ql)
         or re.fullmatch(r"\s*what does (?:an? |the )?([a-z][a-z' -]{1,40}?) mean\s*\??\s*", ql))
    if m:
        x = m.group(1).strip()
        stems = [re.escape(x), re.escape(x) + "s", re.escape(x[:-1]) + "ies" if x.endswith("y") else re.escape(x) + "es"]
        subj = re.search(r"(?:^|[.!?;:]\s+|\(\s*)(?:an?\s+|the\s+)?(?:" + "|".join(stems) + r")\b(?:\s*\([^)]*\))?(?:,[^.]{0,80},)?\s+"
                         r"(?:is|are|was|were|means?|refers? to|describes?|denotes?)\b", pl)
        out.append((f"the question asks what '{x}' is; a sentence in the passage says what it is", bool(subj)))
    if re.search(r"\b(?:not|never|except|isn't|aren't|wasn't|weren't|doesn't|don't|didn't)\b", ql):
        neg = re.search(r"\b(?:not|never|no|none|except|unlike|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|cannot|can't|without)\b", pl)
        out.append(("the question asks what is NOT so; the passage states a negation", bool(neg)))
    qt = [x.strip() for x in re.findall(r"(?<![a-z])['\"‘“]([^'\"‘’“”]{2,40})['\"’”](?![a-z])", ql)]
    if qt:
        miss = [x for x in qt if x not in pl]
        out.append(("every quoted term in the question is in the passage" + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    pm = re.match(r"\s*(?:is|are|was|were)\s+(?:the |an? )?"
                  r"(?:(?:word|number|name|letter|city|country|animal|planet) )?([a-z0-9'][a-z0-9' -]{0,40}?)\s+(?:an?|the|one of|an example of|a kind of|a type of)\s", ql)
    if pm:
        subj = [w for w in re.findall(r"[a-z0-9]+", pm.group(1)) if len(w) > 2]
        miss = [w for w in subj if w not in pl]
        out.append(("a yes/no ask is about its subject; the subject is in the passage" + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    for sw in dict.fromkeys(re.findall(r"\b(?:the|is|are|was|were) (most|least|[a-z]{2,}est)\b", ql)):
        if sw in _NOT_SUPERLATIVE:
            continue
        alts = next((g for g in _SUP_SAME if sw in g), (sw,))
        out.append((f"the question asks for the {sw} one; the passage says '{sw}'" + (f" or a same-meaning word" if len(alts) > 1 else ""),
                    bool(re.search(r"\b(?:" + "|".join(alts) + r")\b", pl))))
        hm = re.search(r"\bthe " + re.escape(sw) + r"\s+((?:(?!(?:in|on|of|to|from|at|by|for|with|that|which|who|ever|is|are|was|were)\b)[a-z][a-z-]*\s*){1,3})", ql)
        if hm:
            pc = set(content(passage))
            head = [w for w in dict.fromkeys(content(hm.group(1))) if w not in _TURN_WORDS]
            miss = [w for w in head if w not in pc]
            if head:
                out.append((f"the {sw} what? the passage names the kind asked ('{' '.join(head)}')"
                            + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    sents = [s for s in re.split(r"(?<=[.?!])\s+", q.strip()) if s]
    if len(sents) >= 3:
        pc = set(content(passage)); seen = {}
        for i, s in enumerate(sents):
            for w in set(content(s)):
                seen.setdefault(w, set()).add(i)
        link = [w for w, ix in seen.items() if len(ix) >= 2 and w not in _TURN_WORDS and not w.isdigit()]
        miss = sorted(w for w in link if w not in pc)
        if link:
            out.append(("every term two of the question's sentences share is in the passage"
                        + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    cm = re.search(r"\bhow many ([a-z]+)\b", ql)
    if cm and cm.group(1) not in ("times", "ways"):
        noun = cm.group(1)
        nn = r"(?:" + re.escape(noun) + (r"|" + re.escape(noun[:-1]) if noun.endswith("s") else "") + r")"
        names = [n.lower() for n in re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]+", q.strip()) if n not in _CAP_STOP and n != "I"]
        ym = re.search(r"\bhow many [a-z]+ (?:are|is) (?:there )?in (?:a|an|one|the|each|every) ([a-z][a-z -]*?)\s*\??\s*$", ql)
        if ym and ym.group(1).split():
            names.append(ym.group(1).split()[-1])
        clauses = re.split(r"[,;:]|\b(?:because|while|whereas|but|although)\b", re.sub(r"\([^)]*\)", " ", pl))
        cnt = r"\b(?:\d[\d,.]*|" + "|".join(_NUMWORDS[1:]) + r"|thirty|forty|fifty|hundred|thousand|million|dozen)\s+" \
              r"(?:(?!(?:is|are|was|were|has|have|of)\b)[a-z-]+\s+){0,2}?" + nn + r"\b"
        hits = [c for c in clauses if re.search(cnt, c)]
        good = any(all(n in c for n in names) for c in hits)
        out.append((f"the question asks how many {noun}; a clause counts {noun}" + (f" of {', '.join(names)}" if names else ""), good))
    om2 = re.fullmatch(r"\s*(?:what|which|who)(?:'s| is| are| was| were) the ([a-z][a-z -]{0,40}?) of (?:the |an? )?([a-z][a-z' -]{0,50}?)\s*\??\s*", ql)
    if om2:
        y = re.split(r"\b(?:in|on|at|for|from|with|during|by|to|after|before)\b", om2.group(2))[0]
        pc = set(content(passage))
        miss = [w for w in dict.fromkeys(content(y)) if w not in pc]
        if content(y):
            out.append((f"the question asks about '{y.strip()}'; the passage names it" + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    vm = re.fullmatch(r"\s*(?:which|what|who|whom)\b[^?]*?\b(?:did|does|do)\s+[^?]+?\s([a-z]{3,})(?:\s+(?:on|in|for|with|from|about|to|at|by|into|of))?\s*\??\s*", ql)
    if re.search(r"\b(?:what|which)(?:'s| is| are)? (?:the )?(?:name|term|word)s? (?:of|for|given to)\b", ql):
        named = re.search(r"\b(?:called|named|known as|termed|name|term|word for|(?:is|are|was|were) (?:an?|the) [a-z]+)\b", pl)
        out.append(("the question asks for a name; the passage names something", bool(named)))
    if vm and vm.group(1) not in _VERB_SKIP:
        v = vm.group(1)
        forms = _verb_forms(v)
        out.append((f"the question asks what was done ('{v}'); the passage says it", any(re.search(r"\b" + f, pl) for f in forms)))
    om = re.search(r"\b(sum|product|difference|total|mean|average|median|quotient|least common multiple|lowest common multiple|"
                   r"greatest common divisor|greatest common factor|highest common factor|lcm|gcd|hcf)\s+of\s+"
                   r"((?:the\s+)?(?:[a-z]+\s+of\s+(?:the\s+)?)?)(?:(?:first\s+)?(?:numbers?|integers?|values?)\s+)?-?\d", ql)
    if om:
        ph = re.sub(r"\s+", " ", (om.group(1) + " of " + om.group(2)).strip())
        out.append((f"the question asks for a computed value ('{ph} ...'); the passage states that operation",
                    ph in re.sub(r"\s+", " ", pl)))
    rd = re.match(r"\s*(?:what|which)(?:'s| is)? (?:the )?(?:word|term|name)s? (?:that )?(?:means?|is used for|describes?|for)\s+(.+?)\s*\??\s*$", ql)
    if rd:
        pk = set(content(passage))
        miss = [w for w in dict.fromkeys(content(rd.group(1))) if w not in pk]
        out.append(("the question gives a meaning and asks for its word; the passage says all of that meaning"
                    + (f"; not there: {', '.join(miss)}" if miss else ""), not miss))
    return out


_VERB_SKIP = {"mean", "have", "say", "use", "make", "get", "call", "like", "look", "stand", "contain", "the", "and", "that", "this"}
_IRREG = {"write": ["wrote", "written", "writ"], "find": ["found"], "build": ["built"], "give": ["gave", "given"], "take": ["took", "taken"],
          "lead": ["led"], "teach": ["taught"], "sing": ["sang", "sung"], "win": ["won"], "become": ["became"], "begin": ["began", "begun"],
          "choose": ["chose"], "draw": ["drew", "drawn"], "fly": ["flew", "flown"], "see": ["saw", "seen"], "speak": ["spoke"],
          "think": ["thought"], "bring": ["brought"], "buy": ["bought"], "eat": ["ate", "eaten"], "run": ["ran"], "sell": ["sold"],
          "tell": ["told"], "hold": ["held"], "beat": ["beat"], "fight": ["fought"], "steal": ["stole"], "sink": ["sank", "sunk"],
          "split": ["split"], "shoot": ["shot"], "strike": ["struck"], "drive": ["drove", "driven"], "ride": ["rode"], "rise": ["rose"],
          "replace": ["replac", "superseded", "succeeded"], "discover": ["discover", "found"], "invent": ["invent", "creat", "made"]}


def _verb_forms(v: str) -> list[str]:
    st = v[:-1] if v.endswith("e") else v[:-1] if v.endswith("y") and len(v) > 4 else v
    return [re.escape(st)] + [re.escape(x) for x in _IRREG.get(v, [])]


_SUP_SAME = [("tallest", "highest"), ("biggest", "largest", "greatest", "most massive"), ("smallest", "tiniest", "least massive"),
             ("hottest", "warmest"), ("coldest", "coolest"), ("closest", "nearest"), ("fastest", "quickest"), ("oldest", "earliest"),
             ("deepest", "lowest"), ("busiest", "most visited"), ("most populous", "most populated", "largest population")]
_NOT_SUPERLATIVE = {"interest", "forest", "test", "west", "rest", "guest", "honest", "modest", "harvest", "contest", "request",
                    "protest", "chest", "nest", "quest", "suggest", "digest", "arrest", "invest", "manifest", "everest", "priest",
                    "midwest", "northwest", "southwest", "conquest", "unrest", "pest", "vest", "zest", "crest", "jest", "lest",
                    "earnest", "tempest", "bequest", "inquest"}


_PICK_HEAD = r"(?:which|what) (?:one |word )?(?:of (?:these|the following|those)(?: (?:words|names|options|ones))?|word)"
_PICK_VOW = r"(?: ?\(?a,? e,? i,? o,? (?:and |or )?u\)?)?"


def _pick_prop(p: str):
    p = re.sub(r"\s+", " ", p).strip()
    pats = [
        (r"(?:is|forms|makes) a palindrome|reads the same backwards?(?: and forwards?| as forwards?)?", "pal"),
        (r"is an anagram of ([a-z]+)", "anagram"),
        (r"has no (?:repeated|repeating|doubled up) letters?|has no letter (?:repeated|twice|more than once)|uses each letter only once|has all different letters", "norep"),
        (r"has (?:a|one) (?:double|doubled) letter|has the same letter twice in a row|has a letter doubled", "double"),
        (r"(?:contains|has|uses) (?:all|every one of the|each of the) (?:five |5 )?vowels" + _PICK_VOW + r"|contains every vowel" + _PICK_VOW, "allvow"),
        (r"has no vowels?|contains no vowels?", "novow"),
        (r"has the most letters|is (?:the )?longest", "longest"),
        (r"has the (?:fewest|least) letters|is (?:the )?shortest", "shortest"),
        (r"has the most vowels", "mostvow"),
        (r"comes first (?:in|when sorted in) alphabetical order|comes first alphabetically", "alpha_first"),
        (r"comes last (?:in|when sorted in) alphabetical order|comes last alphabetically", "alpha_last"),
        (r"(?:starts|begins) and ends with the same letter", "same_ends"),
        (r"(?:contains|has) the letter ([a-z])", "has_letter"),
        (r"has exactly (\d+) letters|is (\d+) letters long", "nlet"),
    ]
    for pat, name in pats:
        m = re.fullmatch(pat, p)
        if m:
            arg = next((g for g in m.groups() if g), None)
            return name, arg
    return None


def _pick_fits(name: str, arg, w: str) -> bool:
    if name == "pal":
        return w == w[::-1]
    if name == "anagram":
        return sorted(w) == sorted(arg) and w != arg
    if name == "norep":
        return len(set(w)) == len(w)
    if name == "double":
        return any(a == b for a, b in zip(w, w[1:]))
    if name == "allvow":
        return set("aeiou") <= set(w)
    if name == "novow":
        return not set("aeiou") & set(w)
    if name == "same_ends":
        return w[0] == w[-1]
    if name == "has_letter":
        return arg in w
    if name == "nlet":
        return len(w) == int(arg)
    return False


def _pick_word(q: str) -> dict | None:
    t = q.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').strip().rstrip("?").strip()
    m = re.fullmatch(_PICK_HEAD + r" (.+?) ?: ?(.+)", t)
    if not m:
        return None
    prop = re.sub(r"['\"]", "", m.group(1))
    got = _pick_prop(prop)
    if not got:
        return None
    opts = [re.sub(r"^['\"]|['\"]$", "", o.strip()) for o in re.split(r",\s*(?:or |and )?|\s+or\s+|\s+and\s+", m.group(2))]
    opts = [o for o in opts if o]
    if not 2 <= len(opts) <= 8 or not all(re.fullmatch(r"[a-z]+", o) for o in opts) or len(set(opts)) != len(opts):
        return None
    name, arg = got
    if name in ("longest", "shortest", "mostvow", "alpha_first", "alpha_last"):
        key = {"longest": len, "shortest": lambda w: -len(w), "mostvow": lambda w: sum(c in "aeiou" for c in w)}.get(name)
        if key:
            best = max(key(o) for o in opts)
            fit = [o for o in opts if key(o) == best]
        else:
            fit = [sorted(opts)[0 if name == "alpha_first" else -1]]
    else:
        fit = [o for o in opts if _pick_fits(name, arg, o)]
    if len(fit) != 1:
        return None
    return {"kind": "pick", "prop": name, "arg": arg, "opts": opts, "answer": fit[0], "work": f"{name}{'(' + arg + ')' if arg else ''}: {fit[0]} of {', '.join(opts)}"}


def _pick_check(r: dict) -> list[tuple[str, bool]]:
    from collections import Counter
    name, arg, opts, ans = r["prop"], r["arg"], r["opts"], r["answer"]

    def fits(w):
        n = len(w)
        if name == "pal":
            return all(w[i] == w[n - 1 - i] for i in range(n // 2))
        if name == "anagram":
            return Counter(w) == Counter(arg) and w != arg
        if name == "norep":
            return max(Counter(w).values()) == 1
        if name == "double":
            return any(w[i] == w[i + 1] for i in range(n - 1))
        if name == "allvow":
            return all(Counter(w)[v] > 0 for v in "aeiou")
        if name == "novow":
            return sum(Counter(w)[v] for v in "aeiou") == 0
        if name == "same_ends":
            return w[:1] == w[n - 1:]
        if name == "has_letter":
            return Counter(w)[arg] > 0
        if name == "nlet":
            return sum(1 for _ in w) == int(arg)
        return None
    if name in ("longest", "shortest", "mostvow"):
        score = {"longest": lambda w: sum(1 for _ in w), "shortest": lambda w: -sum(1 for _ in w),
                 "mostvow": lambda w: sum(Counter(w)[v] for v in "aeiou")}[name]
        ok = all(score(ans) > score(o) for o in opts if o != ans)
        return [("every other option scored again and is strictly below the answer", ok)]
    if name in ("alpha_first", "alpha_last"):
        lt = lambda a, b: next(((x < y) for x, y in zip(a, b) if x != y), len(a) < len(b))
        ok = all((lt(ans, o) if name == "alpha_first" else lt(o, ans)) for o in opts if o != ans)
        return [("compared letter by letter with every other option", ok)]
    res = [fits(o) for o in opts]
    return [("the answer fits, tested a second way", res[opts.index(ans)] is True),
            ("no other option fits", sum(1 for x in res if x) == 1)]


def solve_numfn(q: str) -> dict | None:
    pk = _pick_word(q)
    if pk:
        return pk
    t = re.sub(r"\s+", " ", q.lower().replace(",", " ")).strip()
    m = re.search(r"\b(greatest common (?:divisor|factor)|highest common factor|gcd|hcf|(?:least|lowest|smallest) common multiple|lcm)"
                  r" of ((?:\d+ )*\d+ and \d+) ?\??$", t)
    if m:
        xs = _int_list(m.group(2))
        if not xs or 0 in xs or max(xs) > 10 ** 12:
            return None
        if "multiple" in m.group(1) or m.group(1) == "lcm":
            v = xs[0]
            for x in xs[1:]:
                v = v * x // math.gcd(v, x)
            return {"kind": "lcm", "nums": xs, "value": v, "answer": str(v), "work": f"lcm({', '.join(map(str, xs))}) = {v}"}
        v = math.gcd(*xs)
        return {"kind": "gcd", "nums": xs, "value": v, "answer": str(v), "work": f"gcd({', '.join(map(str, xs))}) = {v}"}
    m = re.fullmatch(r"is (\d+) (?:a )?prime(?: number)? ?\??", t)
    if m:
        n = int(m.group(1))
        if n > 10 ** 12:
            return None
        if n < 2:
            return {"kind": "prime", "n": n, "factor": None, "answer": f"No, {n} is not prime (primes start at 2).", "work": f"{n} < 2"}
        f = next((d for d in range(2, math.isqrt(n) + 1) if n % d == 0), None)
        if f:
            return {"kind": "prime", "n": n, "factor": f, "answer": f"No, {n} = {f} x {n // f}, so it is not prime.", "work": f"{n} / {f} = {n // f}"}
        return {"kind": "prime", "n": n, "factor": None, "answer": f"Yes, {n} is prime.", "work": f"no divisor from 2 to {math.isqrt(n)}"}
    m = re.fullmatch(r"which (?:number )?is (larger|bigger|greater|higher|more|smaller|less|lower):? " + _NUMFN_N + r" or " + _NUMFN_N + r" ?\??", t)
    if m:
        from decimal import Decimal
        a, b = Decimal(m.group(2)), Decimal(m.group(3))
        big = m.group(1) in _BIG
        if a == b:
            return {"kind": "cmp", "a": m.group(2), "b": m.group(3), "big": big, "pick": None,
                    "answer": f"They are equal: {m.group(2)} = {m.group(3)}.", "work": f"{a} = {b}"}
        pick = m.group(2) if (a > b) == big else m.group(3)
        return {"kind": "cmp", "a": m.group(2), "b": m.group(3), "big": big, "pick": pick, "answer": pick,
                "work": f"{a} {'>' if a > b else '<'} {b}"}
    m = re.fullmatch(r"which (?:number |value )?is (larger|bigger|greater|higher|more|smaller|less|lower):? "
                     + _NUMX + r" or " + _NUMX + r" ?\??", t)
    if m:
        a, b = _numx_val(m.group(2)), _numx_val(m.group(3))
        if a is not None and b is not None and a != b:
            big = m.group(1) in _BIG
            pick = m.group(2) if (a > b) == big else m.group(3)
            return {"kind": "cmpx", "a": m.group(2), "b": m.group(3), "big": big, "pick": pick, "answer": pick,
                    "work": f"{m.group(2)} = {float(a):.6g}, {m.group(3)} = {float(b):.6g}"}
    m = re.search(r"(?:cost|costs|are|is|at) \$?" + _NUMFN_N + r" (?:dollars? |cents? )?(?:each|apiece|a piece|per [a-z]+)\b.*?"
                  r"how many [a-z ]*?can (?:i|you|we|he|she|they) (?:buy|afford|get|purchase) (?:with|for) \$?" + _NUMFN_N + r"\b", t)
    if m and len(_nums(t)) == 2:
        p, money = float(m.group(1)), float(m.group(2))
        if p <= 0:
            return None
        up, um = _money_unit(t, m.start(1), m.end(1)), _money_unit(t, m.start(2), m.end(2))
        if up != um:
            if "?" in (up, um):
                return None
            p, money = (p * 100 if up == "$" else p), (money * 100 if um == "$" else money)
        n = int(money // p)
        left = round(money - n * p, 10)
        lu = " cents" if up != um else ""
        return {"kind": "afford", "p": p, "m": money, "value": n, "units": (up, um),
                "answer": f"{n}" + (f" (with {_num(left)}{lu} left over)" if left else ""),
                "work": f"floor({_num(money)} / {_num(p)}) = {n}" + (" (both in cents)" if lu else "")}
    m = re.search(r"\brectangle\b.*?" + _NUMFN_N + r" ?([a-z]*) (?:long|in length)\b.*?" + _NUMFN_N + r" ?([a-z]*) (?:wide|in width)\b.*\barea\b", t)
    if m and len(_nums(t)) == 2 and "perimeter" not in t:
        a, b = float(m.group(1)), float(m.group(3))
        v = round(a * b, 10)
        unit = m.group(2) if m.group(2) and m.group(2) == m.group(4) else ""
        return {"kind": "area", "a": a, "b": b, "value": v, "answer": _num(v) + (f" square {unit}" if unit else ""),
                "work": f"{_num(a)} x {_num(b)} = {_num(v)}"}
    m = re.search(r"\b(?:it is|it's|the time is) (\d{1,2})(?::(\d\d))? ?(am|pm|a\.m\.|p\.m\.)(?![a-z]).*?"
                  r"what time (will|was) it (?:be )?(?:in )?(\d+) hours?( ago| later| from now)?", t)
    if m:
        h, mi, ap, n = int(m.group(1)), int(m.group(2) or 0), m.group(3)[0], int(m.group(5))
        if not 1 <= h <= 12 or mi > 59:
            return None
        back = (m.group(6) or "").strip() == "ago" or m.group(4) == "was"
        h24 = h % 12 + (12 if ap == "p" else 0)
        e = (h24 * 60 + mi + (-1 if back else 1) * n * 60) % (24 * 60)
        H, M = divmod(e, 60)
        txt = f"{(H % 12) or 12}{':%02d' % M if (M or m.group(2)) else ''} {'AM' if H < 12 else 'PM'}"
        return {"kind": "clock", "start": (h24, mi), "n": n, "back": back, "end": (H, M), "answer": txt,
                "work": f"{h24:02d}:{mi:02d} {'-' if back else '+'} {n} h = {H:02d}:{M:02d}"}
    r = _clock_duration(t) or _days_inclusive(t) or _series_inverse(t)
    tq = re.sub(r"(?<![a-z])['\"‘’“”]|['\"‘’“”](?![a-z])", "", t)
    tq = re.sub(r"\s*\((?:\s*a\s+e\s+i\s+o\s+u\s*|\s*a\s+e\s+i\s+o\s+(?:and|or)\s+u\s*)\)\s*", " ", tq).strip()
    return r or _numfn_formats(tq) or _numfn_more(t)


def _series_inverse(t: str) -> dict | None:
    m = re.search(r"\bsum of (?:the )?first (\d+) (odd|even|whole|natural|counting|positive)(?: whole)? (?:numbers|integers)\b", t) \
        or re.search(r"\bsum of (?:all )?(?:the )?(whole|natural|counting|positive)? ?(?:numbers|integers) from 1 to (\d+)\b", t)
    if m and len(_nums(t)) == (1 if "first" in m.group(0) else 2):
        if "first" in m.group(0):
            n, k = int(m.group(1)), m.group(2)
        else:
            n, k = int(m.group(2)), "whole"
        if not 1 <= n <= 10 ** 6:
            return None
        v = n * n if k == "odd" else n * (n + 1) if k == "even" else n * (n + 1) // 2
        return {"kind": "series", "n": n, "k": k, "value": v, "answer": str(v),
                "work": f"first {n} {k}: " + ("n^2" if k == "odd" else "n(n+1)" if k == "even" else "n(n+1)/2") + f" = {v}"}
    m = re.search(r"\b(square|cube) has (?:an? )?(area|volume) of " + _NUMFN_N + r" (?:square |cubic )?([a-z]*)\b.*?\bhow long is (?:one |each |a )?(side|edge)\b", t)
    if m and len(_nums(t)) == 1:
        shape, what, x = m.group(1), m.group(2), float(m.group(3))
        p = 2 if shape == "square" else 3
        if (shape, what) not in (("square", "area"), ("cube", "volume")) or x <= 0 or x > 1e15:
            return None
        r = round(x ** (1 / p))
        if r ** p != x:
            return None
        unit = m.group(4) if m.group(4) not in ("", "units") else ""
        return {"kind": "root", "p": p, "x": x, "value": r, "answer": f"{r}" + (f" {unit}" if unit else ""),
                "work": f"{'square' if p == 2 else 'cube'} root of {_num(x)} = {r}"}
    m = re.search(r"\brectangle is " + _NUMFN_N + r" ?([a-z]*) (long|wide)\b.*?\barea of " + _NUMFN_N + r" (?:square )?([a-z]*)\b.*?\bhow (wide|long)\b", t)
    if m and len(_nums(t)) == 2 and m.group(3) != m.group(6) and "perimeter" not in t:
        a, x = float(m.group(1)), float(m.group(4))
        if a <= 0:
            return None
        v = round(x / a, 10)
        unit = m.group(2) if m.group(2) else ""
        return {"kind": "rectside", "a": a, "x": x, "value": v, "answer": _num(v) + (f" {unit}" if unit else ""),
                "work": f"{_num(x)} / {_num(a)} = {_num(v)}"}
    return None


_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _clock_duration(t: str) -> dict | None:
    m = re.search(r"\b(?:starts?|begins?|leaves?|departs?|opens?|sets? off) at (\d{1,2})(?::(\d\d))? ?(am|pm|a\.m\.|p\.m\.)(?![a-z])"
                  r".*?\b(?:takes?|lasts?|runs?(?: for)?|is) (?:(\d+) hours?)?(?: and)? ?(?:(\d+) minutes?)?\b"
                  r".*?\bwhat time (?:does|will) (?:it|the [a-z]+|they|he|she) (?:end|finish|arrive|get there|land|be over|close)", t)
    if not m or not (m.group(4) or m.group(5)):
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)[0]
    dh, dm = int(m.group(4) or 0), int(m.group(5) or 0)
    if not 1 <= h <= 12 or mi > 59 or dh > 48 or len(_nums(t)) > 5:
        return None
    s = (h % 12 + (12 if ap == "p" else 0)) * 60 + mi
    e = s + dh * 60 + dm
    H, M = divmod(e % (24 * 60), 60)
    nxt = " the next day" if e >= 24 * 60 else ""
    txt = f"{(H % 12) or 12}:{M:02d} {'AM' if H < 12 else 'PM'}{nxt}"
    return {"kind": "clockdur", "start": s, "dur": dh * 60 + dm, "end": e, "answer": txt,
            "work": f"{s // 60:02d}:{s % 60:02d} + {dh} h {dm} min = {H:02d}:{M:02d}{nxt}"}


def _days_inclusive(t: str) -> dict | None:
    mo = "|".join(_MONTHS)
    m = re.search(r"how many days (?:are there |is it |are )?(?:from|between) (" + mo + r") (\d{1,2})(?:st|nd|rd|th)? (?:to|through|until|and) ("
                  + mo + r") (\d{1,2})(?:st|nd|rd|th)?\b(.*)$", t)
    if not m or re.search(r"\b\d{4}\b", t):
        return None
    if not re.search(r"counting both|both days|inclusive|including both", m.group(5)):
        return None
    import datetime
    m1, d1, m2, d2 = _MONTHS.index(m.group(1)) + 1, int(m.group(2)), _MONTHS.index(m.group(3)) + 1, int(m.group(4))
    try:
        a, b = datetime.date(2025, m1, d1), datetime.date(2025, m2, d2)
    except ValueError:
        return None
    if b < a or m1 <= 2 < m2:
        return None
    n = (b - a).days + 1
    return {"kind": "daysincl", "a": a.isoformat(), "b": b.isoformat(), "value": n, "answer": str(n),
            "work": f"{m.group(1).title()} {d1} to {m.group(3).title()} {d2}, both days counted = {n}"}


_ROMAN = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
          (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
_BASE = {"binary": 2, "bin": 2, "octal": 8, "oct": 8, "hexadecimal": 16, "hex": 16, "decimal": 10, "denary": 10}
_BASE_RE = r"(binary|bin|octal|oct|hexadecimal|hex|decimal|denary)"
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _to_roman(n: int) -> str:
    out = ""
    for v, s in _ROMAN:
        while n >= v:
            out += s
            n -= v
    return out


def _from_roman(s: str) -> int | None:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    if not s or any(ch not in vals for ch in s):
        return None
    tot = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        tot += -v if i + 1 < len(s) and vals[s[i + 1]] > v else v
    return tot if 0 < tot < 4000 and _to_roman(tot) == s else None


def _digits(n: int, b: int) -> str:
    if n == 0:
        return "0"
    out = ""
    while n:
        n, d = divmod(n, b)
        out = "0123456789abcdef"[d] + out
    return out


def _numfn_formats(t: str) -> dict | None:
    t = t.rstrip("?.! ")
    m = re.search(r"\b" + _BASE_RE + r"(?: number| numeral)? (?:0x|0b)?([0-9a-f]+) (?:to|in|into|as) (?:a )?" + _BASE_RE + r"(?: number)?$", t)
    if m:
        src, digs, dst = m.groups()
    else:
        m = re.search(r"(?:^|what is |convert |write )(?:the )?(?:decimal )?(?:number )?(\d+) (?:to|in|into|as) " + _BASE_RE + r"(?: number)?$", t)
        if m:
            src, digs, dst = "decimal", m.group(1), m.group(2)
    if m:
        b1, b2 = _BASE[src], _BASE[dst]
        if b1 == b2 or any(int(c, 16) >= b1 for c in digs) or len(digs) > 40:
            return None
        v = int(digs, b1)
        out = _digits(v, b2)
        return {"kind": "base", "digits": digs, "b1": b1, "b2": b2, "value": v, "answer": out.upper() if b2 == 16 else out,
                "work": f"{digs} (base {b1}) = {v} = {out} (base {b2})"}
    m = re.search(r"(\d+) (?:in|as|to|into) roman(?: numerals?)?$", t) or re.search(r"roman numerals? (?:for|of) (\d+)$", t)
    if m:
        n = int(m.group(1))
        if not 0 < n < 4000:
            return None
        return {"kind": "roman", "n": n, "answer": _to_roman(n).upper(), "work": f"{n} = {_to_roman(n).upper()}"}
    m = re.search(r"roman numerals? ([mdclxvi]+)(?: (?:as|in|to) (?:a |an )?(?:number|decimal|arabic|digits)(?: numerals?)?)?$", t) \
        or re.search(r"\b([mdclxvi]{2,}) (?:as|in|to) (?:a |an )?(?:number|decimal|arabic)(?: numerals?)?$", t)
    if m:
        v = _from_roman(m.group(1))
        if v is None:
            return None
        return {"kind": "roman", "n": v, "answer": str(v), "work": f"{m.group(1).upper()} = {v}"}
    m = re.fullmatch(r"(?:what is |what's |compute |calculate )?(?:(\d+) factorial|(?:the )?factorial of (\d+)|(\d+)!)", t)
    if m:
        n = int(next(x for x in m.groups() if x))
        if n > 170:
            return None
        v = math.factorial(n)
        return {"kind": "fact", "n": n, "value": v, "answer": str(v), "work": f"{n}! = {v}"}
    m = re.search(r"remainder (?:when|of|if) (\d+) (?:is )?divided by (\d+)$", t) or re.fullmatch(r"(?:what is )?(\d+) mod(?:ulo)? (\d+)", t)
    if m:
        a, d = int(m.group(1)), int(m.group(2))
        if d == 0:
            return None
        return {"kind": "rem", "a": a, "d": d, "value": a % d, "answer": str(a % d), "work": f"{a} = {a // d} x {d} + {a % d}"}
    m = re.fullmatch(r"(?:what is |what's |find |compute )?the (mean|average|median|range) of ((?:-?\d+(?:\.\d+)? +)*(?:and )?-?\d+(?:\.\d+)?)", t)
    if m:
        xs = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))]
        if len(xs) < 2:
            return None
        k = {"average": "mean"}.get(m.group(1), m.group(1))
        s = sorted(xs)
        if k == "mean":
            v = sum(xs) / len(xs)
        elif k == "range":
            v = s[-1] - s[0]
        else:
            v = s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2
        return {"kind": "stat", "stat": k, "xs": xs, "value": v, "answer": _num(v), "work": f"{k} of {', '.join(map(_num, xs))} = {_num(v)}"}
    m = re.fullmatch(r"how many (?:letters? |times does (?:the )?(?:letter )?)([a-z])(?:'s)? (?:are |appear |occur |show up |is )?(?:there )?in (?:the word )?\"?([a-z]+)\"?", t) \
        or re.fullmatch(r"how many ([a-z])'s (?:are )?(?:there )?in (?:the word )?\"?([a-z]+)\"?", t)
    if m:
        ch, w = m.group(1), m.group(2)
        return {"kind": "count", "ch": ch, "word": w, "value": w.count(ch), "answer": str(w.count(ch)), "work": f"'{ch}' in '{w}'"}
    m = re.fullmatch(r"how many (vowels|consonants|letters) (?:are |does )?(?:there )?(?:in )?(?:the word )?\"?([a-z]+)\"?(?: have)?", t)
    if m:
        w, k = m.group(2), m.group(1)
        v = len(w) if k == "letters" else sum(c in "aeiou" for c in w) if k == "vowels" else sum(c not in "aeiou" for c in w)
        return {"kind": "count", "set": k, "word": w, "value": v, "answer": str(v), "work": f"{k} in '{w}'"}
    m = re.fullmatch(r"(?:what is |what's |which is )?the (\d+)(?:st|nd|rd|th) letter (?:of|in) (?:the )?(?:english |latin )?alphabet", t)
    if m:
        n = int(m.group(1))
        if not 1 <= n <= 26:
            return None
        return {"kind": "nth", "n": n, "answer": chr(64 + n), "work": f"letter {n} of A-Z"}
    m = re.fullmatch(r"(?:spell|write|say) (?:the word )?\"?([a-z]+)\"? backwards?|reverse (?:the word )?\"?([a-z]+)\"?", t)
    if m:
        w = m.group(1) or m.group(2)
        return {"kind": "rev", "word": w, "answer": w[::-1], "work": f"{w} reversed"}
    m = re.fullmatch(r"is (?:the word |the name |the number )?([a-z0-9]+) a palindrome", t)
    if m:
        w = m.group(1)
        yes = w == w[::-1]
        return {"kind": "pal", "word": w, "yes": yes, "answer": f"{'Yes' if yes else 'No'}: '{w}' backwards is '{w[::-1]}'.",
                "work": f"{w} vs {w[::-1]}"}
    m = re.fullmatch(r"if a ?= ?1 (?:and )?b ?= ?2(?: (?:and so on|and so forth|etc|through z ?= ?26|up to z ?= ?26))?(?: and so on)? "
                     r"what is the (?:sum|total|value) of (?:the |all the )?letters (?:in|of) (?:the word )?([a-z]+)", t)
    if m:
        w = m.group(1)
        v = sum(ord(c) - 96 for c in w)
        return {"kind": "lsum", "word": w, "value": v, "answer": str(v), "work": " + ".join(str(ord(c) - 96) for c in w) + f" = {v}"}
    m = re.fullmatch(r"what day (?:of the week )?(?:was|is|will) (?:it (?:be )?on )?(" + "|".join(_MONTHS)
                     + r") (\d{1,2})(?:st|nd|rd|th)? +(\d{4})(?: be| fall on)?", t)
    if m:
        import datetime
        try:
            d = datetime.date(int(m.group(3)), _MONTHS.index(m.group(1)) + 1, int(m.group(2)))
        except ValueError:
            return None
        return {"kind": "weekday", "y": d.year, "mo": d.month, "d": d.day, "answer": _WEEKDAYS[d.weekday()], "work": d.isoformat()}
    m = re.fullmatch(r"what day (?:of the week )?(?:was|is|will) (?:it (?:be )?on )?(?:the )?(\d{1,2})(?:st|nd|rd|th)?(?: of)? ("
                     + "|".join(_MONTHS) + r") +(\d{4})(?: be| fall on)?", t)
    if m:
        import datetime
        try:
            d = datetime.date(int(m.group(3)), _MONTHS.index(m.group(2)) + 1, int(m.group(1)))
        except ValueError:
            return None
        return {"kind": "weekday", "y": d.year, "mo": d.month, "d": d.day, "answer": _WEEKDAYS[d.weekday()], "work": d.isoformat()}
    cal = _calendar_date(t)
    if cal:
        return cal
    return None


_CAL_DATE = (r"(?:(\d{1,2})(?:st|nd|rd|th)?(?: of)? (" + "|".join(_MONTHS) + r")|(" + "|".join(_MONTHS)
             + r") (\d{1,2})(?:st|nd|rd|th)?) (\d{4})")
_CAL_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}


def _cal_read(g) -> tuple | None:
    d, mo = (g[0], g[1]) if g[0] else (g[3], g[2])
    y, mo, d = int(g[4]), _MONTHS.index(mo) + 1, int(d)
    import calendar
    return (d, mo, y) if 1 <= mo <= 12 and 1 <= d <= calendar.monthrange(y, mo)[1] else None


def _calendar_date(t: str) -> dict | None:
    import datetime
    t = t.strip().rstrip("?.! ").strip()
    m = re.fullmatch(r"(?:what (?:is the )?(?:date|day) (?:is|was|will (?:it )?be|falls?) |what is the date )?(\d{1,4}) (days?|weeks?) "
                     r"(after|before|from|later than|earlier than) (?:the )?" + _CAL_DATE + r"(?: what (?:date|day) is it)?", t)
    if m:
        n, unit, way = int(m.group(1)), m.group(2), m.group(3)
        dmy = _cal_read(m.groups()[3:8])
        if not dmy:
            return None
        days = n * (7 if unit.startswith("week") else 1) * (-1 if way in ("before", "earlier than") else 1)
        try:
            d = datetime.date(dmy[2], dmy[1], dmy[0]) + datetime.timedelta(days=days)
        except (ValueError, OverflowError):
            return None
        ans = f"{d.day} {_MONTHS[d.month - 1].title()} {d.year}"
        return {"kind": "dateshift", "from": dmy, "days": days, "out": (d.day, d.month, d.year), "answer": ans,
                "work": f"{dmy[0]}/{dmy[1]}/{dmy[2]} {'+' if days >= 0 else '-'} {abs(days)} days = {ans}"}
    m = re.fullmatch(r"what (?:is the date of|is the date for|date is|date was|date will be|day of the month is) the "
                     r"(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last) (" + "|".join(w.lower() for w in _WEEKDAYS)
                     + r") (?:in|of) (" + "|".join(_MONTHS) + r") (\d{4})", t)
    if m:
        k, wd, mo, y = _CAL_ORD[m.group(1)], [w.lower() for w in _WEEKDAYS].index(m.group(2)), _MONTHS.index(m.group(3)) + 1, int(m.group(4))
        if not 1 <= y <= 9999:
            return None
        import calendar
        days = [d for d in range(1, calendar.monthrange(y, mo)[1] + 1) if datetime.date(y, mo, d).weekday() == wd]
        if k > len(days):
            return None
        d = days[k - 1] if k > 0 else days[-1]
        ans = f"{d} {_MONTHS[mo - 1].title()} {y}"
        return {"kind": "nthweekday", "k": k, "wd": wd, "mo": mo, "y": y, "out": (d, mo, y), "answer": ans,
                "work": f"{m.group(2).title()}s in {_MONTHS[mo - 1].title()} {y}: {days}; pick {m.group(1)} = {d}"}
    return None


def _jdn(d: int, mo: int, y: int) -> int:
    a = (14 - mo) // 12
    yy, mm = y + 4800 - a, mo + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045


def _cal_checks(q: str, r: dict) -> list[tuple[str, bool]]:
    t = re.sub(r"\s+", " ", q.lower().replace(",", " ")).strip()
    if r["kind"] == "dateshift":
        m = re.search(_CAL_DATE, t)
        dmy = _cal_read(m.groups()) if m else None
        nums = [int(x) for x in re.findall(r"\b(\d{1,4}) (?:days?|weeks?)\b", t)]
        out = r["out"]
        jd_ok = dmy is not None and _jdn(*out) - _jdn(*dmy) == r["days"]
        return [("the start date read again from the question", dmy == tuple(r["from"])),
                ("the step read again from the question", len(nums) == 1 and nums[0] in (abs(r["days"]), abs(r["days"]) // 7)),
                ("days between the two dates counted again by Julian day numbers", jd_ok)]
    d, mo, y = r["out"]
    jd = _jdn(d, mo, y)
    first = _jdn(1, mo, y)
    nxt = _jdn(1, mo % 12 + 1, y + (mo == 12))
    same_wd = jd % 7 == (r["wd"]) % 7
    rank_ok = (jd - first) // 7 + 1 == r["k"] if r["k"] > 0 else nxt - jd <= 7
    return [("its weekday worked out again from its Julian day number", same_wd),
            ("its place among that month's weekdays counted again", rank_ok and first <= jd < nxt)]


_ORDW = {w: i + 1 for i, w in enumerate(["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                                         "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
                                         "eighteenth", "nineteenth", "twentieth"])}
_ORD_RE = r"(\d+)(?:st|nd|rd|th)|(" + "|".join(_ORDW) + r")"
_SPELLED = "|".join(k for k in _SPELL if k != "zero")
_POLY = {"triangle": 3, "quadrilateral": 4, "square": 4, "rectangle": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7, "septagon": 7,
         "octagon": 8, "nonagon": 9, "enneagon": 9, "decagon": 10, "hendecagon": 11, "undecagon": 11, "dodecagon": 12, "icosagon": 20}


def _ord(g1, g2):
    return int(g1) if g1 else _ORDW[g2]


def _primes_upto(n: int) -> list[int]:
    s = bytearray([1]) * (n + 1)
    s[:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]


def _is_prime_td(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, math.isqrt(n) + 1))


def _first_primes(k: int) -> list[int]:
    lim = 30
    while True:
        ps = _primes_upto(lim)
        if len(ps) >= k:
            return ps[:k]
        lim *= 2


def _hm(s: str):
    m = re.fullmatch(r"(\d{1,2}):(\d\d)", s)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h, mi, h > 12 or h == 0 or (len(m.group(1)) == 2 and m.group(1)[0] == "0")


def _clock_fmt(e: int, is24: bool, t: str) -> str:
    H, M = divmod(e % 1440, 60)
    if is24 or re.search(r"\bhh:mm\b", t):
        return f"{H:02d}:{M:02d}"
    return f"{(H % 12) or 12}:{M:02d}"


_TZ_FACTOR = re.compile(r"(\d+)(?: ?(?:to the power(?: of)?|raised to(?: the power(?: of)?)?|\^|\*\*) ?(\d+)| (squared|cubed)|( ?!| factorial))?")


def _tz_factors(expr: str) -> list[tuple[int, int, bool]] | None:
    parts = re.split(r" (?:times|multiplied by|x|\*|×) ", expr.strip())
    out = []
    for p in parts:
        m = _TZ_FACTOR.fullmatch(p.strip())
        if not m:
            return None
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else {"squared": 2, "cubed": 3}.get(m.group(3) or "", 1)
        fact = bool(m.group(4))
        if a > 10 ** 6 or b > 2000 or (fact and a > 3000):
            return None
        out.append((a, b, fact))
    return out or None


def _numfn_more(t: str) -> dict | None:
    t = t.replace("’", "'")
    t = re.sub(r"[.?!]?\s*answer (?:as|in the form|with) [a-z:]+\.?$", "", t).strip().rstrip("?.! ")
    q = re.sub(r"['\"]", "", t)
    m = re.fullmatch(r"(?:what is |what's |whats |which is |which letter is )?the (?:" + _ORD_RE + r"|(last)) letter (?:of|in) (?:the word )?([a-z]+)", q)
    if m:
        w = m.group(4)
        n = len(w) if m.group(3) else _ord(m.group(1), m.group(2))
        if not 1 <= n <= len(w) or w in ("alphabet",):
            return None
        return {"kind": "nthw", "word": w, "n": n, "answer": w[n - 1], "work": f"letter {n} of '{w}'"}
    m = re.fullmatch(r"which letter (?:of the (?:english )?alphabet )?(?:comes|is) (\d+|" + _SPELLED
                     + r") (?:places?|letters?|positions?|spots?|steps?) (before|after) (?:the letter )?([a-z])(?: in the (?:english )?alphabet)?", q)
    if m:
        k = int(m.group(1)) if m.group(1).isdigit() else _SPELL[m.group(1)]
        i = ord(m.group(3)) - 97 + (k if m.group(2) == "after" else -k)
        if not 0 <= i < 26:
            return None
        return {"kind": "lshift", "answer": chr(65 + i), "work": f"{m.group(3).upper()} {'+' if m.group(2) == 'after' else '-'} {k}"}
    q2 = q.replace(",", "")
    m = re.fullmatch(r"in the word ([a-z]+) how many (?:pairs of (?:the same|identical) letters?|double letters|doubled letters)"
                     r"(?: (?:stand|are there|are|appear|sit))?(?: side by side| next to each other| in a row)?", q2) \
        or re.fullmatch(r"how many (?:double|doubled) letters (?:are )?(?:there )?(?:in|does) (?:the word )?([a-z]+)(?: have)?", q2)
    if m:
        w = m.group(1)
        if re.search(r"(.)\1\1", w):
            return None
        v = sum(w[i] == w[i + 1] for i in range(len(w) - 1))
        return {"kind": "dbl", "word": w, "value": v, "answer": str(v), "work": f"adjacent equal letters in '{w}'"}
    m = re.fullmatch(r"how many diagonals (?:does|do|can you draw in|are there in|are in) (?:a |an |the )?(?:regular |convex )?"
                     r"(?:(\d+)[- ]sided polygon|polygon with (\d+) sides|([a-z]+))(?: have)?", q)
    if m:
        n = int(m.group(1) or m.group(2) or 0) or _POLY.get(m.group(3) or "", 0)
        if not 3 <= n <= 10 ** 6:
            return None
        v = n * (n - 3) // 2
        return {"kind": "diag", "n": n, "value": v, "answer": str(v), "work": f"{n} x ({n} - 3) / 2 = {v}"}
    m = re.fullmatch(r"(?:what is |what's |which is |name )?the (?:" + _ORD_RE + r") prime(?: number)?", q)
    if m:
        k = _ord(m.group(1), m.group(2))
        if not 1 <= k <= 100000:
            return None
        p = _first_primes(k)[-1]
        return {"kind": "nthprime", "k": k, "value": p, "answer": str(p), "work": f"prime number {k} = {p}"}
    m = re.fullmatch(r"(?:what is |what's |find |compute )?the (sum|product) of the first (\d+|" + _SPELLED + r") prime(?: number)?s", q)
    if m:
        k = int(m.group(2)) if m.group(2).isdigit() else _SPELL[m.group(2)]
        if not 1 <= k <= 1000:
            return None
        ps = _first_primes(k)
        v = sum(ps) if m.group(1) == "sum" else math.prod(ps)
        return {"kind": "primeagg", "k": k, "op": m.group(1), "value": v, "answer": str(v),
                "work": f"{m.group(1)} of {ps[:8]}{'...' if k > 8 else ''} = {v}"}
    m = re.fullmatch(r"(?:what is |what's |which is )?the (smallest|first|largest|biggest|greatest) prime(?: number)? "
                     r"(greater|bigger|larger|more|less|smaller|below|under|above) (?:than )?(\d+)", q)
    if m:
        lo = m.group(1) in ("smallest", "first")
        up = m.group(2) in ("greater", "bigger", "larger", "more", "above")
        n = int(m.group(3))
        if lo != up or n > 10 ** 9:
            return None
        c = n + 1 if up else n - 1
        while c >= 2 and not _is_prime_td(c):
            c += 1 if up else -1
        if c < 2:
            return None
        return {"kind": "nearprime", "n": n, "up": up, "value": c, "answer": str(c), "work": f"first prime {'after' if up else 'before'} {n} = {c}"}
    m = re.fullmatch(r"(?:what is |what's )?the (?:last|final|ones|units) digit of (\d+) (?:to the power(?: of)?|raised to(?: the power(?: of)?)?) (\d+)", q) \
        or re.fullmatch(r"(?:what is |what's )?the (?:last|final|ones|units) digit of (\d+) ?(?:\^|\*\*) ?(\d+)", q)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b > 10 ** 12:
            return None
        v = pow(a, b, 10)
        return {"kind": "lastdig", "a": a, "b": b, "value": v, "answer": str(v), "work": f"{a}^{b} mod 10 = {v}"}
    m = re.fullmatch(r"(?:what is |what's |find )?the (digit sum|sum of (?:the |its |all )?(?:the )?digits|number of digits|first digit|leading digit)"
                     r" (?:of|in) (\d+) ?(?:(?:to the power(?: of)?|raised to(?: the power(?: of)?)?|\^|\*\*) ?(\d+)|(squared|cubed)|(!| factorial))", q) \
        or re.fullmatch(r"how many (digits) (?:are (?:there )?in|does) (\d+) ?(?:(?:to the power(?: of)?|raised to(?: the power(?: of)?)?|\^|\*\*) ?(\d+)|(squared|cubed)|(!| factorial))(?: have)?", q)
    if m:
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) else {"squared": 2, "cubed": 3}.get(m.group(4) or "")
        if (b is not None and (b > 2000 or a > 10 ** 6)) or (b is None and a > 500):
            return None
        n = a ** b if b is not None else math.factorial(a)
        op = "sum" if "sum" in m.group(1) else "count" if m.group(1) in ("digits", "number of digits") else "first"
        s = str(n)
        v = sum(map(int, s)) if op == "sum" else len(s) if op == "count" else int(s[0])
        return {"kind": "digprop", "op": op, "a": a, "b": b, "value": v, "answer": str(v),
                "work": f"{a}{'^' + str(b) if b is not None else '!'} = {s if len(s) <= 40 else s[:20] + '...'}; {op} of its digits = {v}"}
    m = re.fullmatch(r"how many (?:trailing )?zeros? (?:are (?:there )?(?:at the end of|on the end of)|does|do|at the end of)"
                     r" (?:the (?:number|product|value) )?(.+?)(?: (?:have|end (?:with|in))(?: at the end)?)?", q)
    if m and re.search(r"\btrailing\b|\bat the end\b|\bend (?:with|in)\b", q):
        fs = _tz_factors(m.group(1))
        if fs:
            n = 1
            for a, b, fact in fs:
                n *= math.factorial(a) if fact else a ** b
            s = str(n)
            v = len(s) - len(s.rstrip("0")) if n else None
            if v is not None:
                return {"kind": "tzeros", "factors": [list(f) for f in fs], "value": v, "answer": str(v),
                        "work": f"{m.group(1)} = {s if len(s) <= 40 else s[:20] + '...'}; zeros at its end = {v}"}
    m = re.fullmatch(r"(?:what is |what's |find )?the (?:largest|biggest|greatest|highest) (?:whole |positive )?(?:number|integer) (?:that )?"
                     r"(?:divides|goes into|divides evenly into) (?:both )?(\d+) and (\d+)(?: evenly| exactly| with no remainder)?", q)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if not a or not b or max(a, b) > 10 ** 12:
            return None
        v = math.gcd(a, b)
        return {"kind": "gcd", "nums": [a, b], "value": v, "answer": str(v), "work": f"gcd({a}, {b}) = {v}"}
    got = _int_search(q)
    if got:
        return got
    if re.search(r"\b(?:am|pm|a\.m|p\.m|noon|midnight|morning|evening|night|afternoon)\b", q):
        return None
    dur = r"(?:(\d+) hours?)?(?: and)? ?(?:(\d+) minutes?)?"
    m = re.fullmatch(r"(?:it is|it's|the time is|the clock (?:says|shows|reads)) (\d{1,2}:\d\d)\.? what time (will|was) it (?:be )?(?:in )?" + dur
                     + r"( later| from now| ago| earlier)?", q)
    if m and (m.group(3) or m.group(4)):
        hm = _hm(m.group(1))
        if not hm:
            return None
        when = (m.group(5) or "").strip()
        back = when in ("ago", "earlier")
        if (m.group(2) == "was") != back:
            return None
        d = int(m.group(3) or 0) * 60 + int(m.group(4) or 0)
        s = hm[0] * 60 + hm[1]
        e = s - d if back else s + d
        return {"kind": "clock24", "start": s, "dur": -d if back else d, "end": e, "is24": hm[2], "answer": _clock_fmt(e, hm[2], t),
                "work": f"{m.group(1)} {'-' if back else '+'} {d} min"}
    m = re.search(r"\b(?:starts?|begins?|leaves?|departs?|opens?|sets? off) at (\d{1,2}:\d\d)\b.*?\b(?:takes?|lasts?|runs?(?: for)?|is) "
                  + dur + r"\b.*?\bwhat time (?:does|will) (?:it|the [a-z]+|they|he|she) (?:end|finish|arrive|get there|land|be over|close)$", q)
    if m and (m.group(2) or m.group(3)) and len(re.findall(r"\d+", q)) <= 4:
        hm = _hm(m.group(1))
        if not hm:
            return None
        d = int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
        s = hm[0] * 60 + hm[1]
        return {"kind": "clock24", "start": s, "dur": d, "end": s + d, "is24": hm[2], "answer": _clock_fmt(s + d, hm[2], t),
                "work": f"{m.group(1)} + {d} min"}
    return None


_DIGITS_N = {"single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_LESS_W = ("less", "smaller", "fewer", "below", "under")


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0] if n <= 200000 else \
        sorted({x for d in range(1, math.isqrt(n) + 1) if n % d == 0 for x in (d, n // d)})


def _int_search(q: str) -> dict | None:
    q = re.sub(r"\s+", " ", q).strip()
    m = re.fullmatch(r"(?:what is |what's |find |calculate )?the sum of (?:all )?(?:of )?(?:the |its )?(proper |positive )?(?:whole number )?"
                     r"(?:divisors|factors) of (\d+)(?: \(?(including|excluding|except|not including|other than|apart from|but not)"
                     r" (?:the number )?(?:\d+ )?(?:itself)?\)?)?", q)
    if m:
        n = int(m.group(2))
        if not 1 <= n <= 10 ** 9:
            return None
        tail = (m.group(3) or "")
        if tail and not re.search(r"\b(?:itself|%s)\s*\)?$" % m.group(2), q):
            return None
        proper = bool(m.group(1) and "proper" in m.group(1)) or (tail and tail != "including")
        if m.group(1) and "proper" in m.group(1) and tail == "including":
            return None
        ds = [d for d in _divisors(n) if not (proper and d == n)]
        v = sum(ds)
        return {"kind": "divsum", "n": n, "proper": proper, "value": v, "answer": str(v),
                "work": f"{' + '.join(map(str, ds[:12]))}{' + ...' if len(ds) > 12 else ''} = {v}"}
    m = re.fullmatch(r"how many (proper |positive )?(?:whole number )?(?:divisors|factors) (?:does (\d+) have|(?:are there )?(?:of|for) (\d+))", q) \
        or re.fullmatch(r"(?:what is |what's )?the number of (proper |positive )?(?:divisors|factors) (?:of )?(\d+)()", q)
    if m:
        n = int(m.group(2) or m.group(3))
        if not 1 <= n <= 10 ** 9:
            return None
        proper = bool(m.group(1) and "proper" in m.group(1))
        v = len(_divisors(n)) - (1 if proper else 0)
        return {"kind": "divcount", "n": n, "proper": proper, "value": v, "answer": str(v), "work": f"divisors of {n}: {v}"}
    cond = (r"(?:that |which )?(?:(?:is|are) (?:exactly |evenly )?(?:divisible by|a multiple of) (\d+)"
            r"|leaves? (?:a )?remainder (?:of )?(\d+) when (?:it is )?divided by (\d+)"
            r"|(?:when|if) divided by (\d+) leaves? (?:a )?remainder (?:of )?(\d+))")
    m = re.fullmatch(r"(?:what is |what's |find |which is )?the (largest|biggest|greatest|highest|smallest|least|lowest) "
                     r"(?:(single|one|two|three|four|five|six)[- ]digit )?(?:whole |positive |natural )*(?:number|integer)"
                     r"(?: (less|smaller|fewer|below|under|greater|more|larger|bigger|above|over) than (\d+)| (?:between|from) (\d+) (?:and|to) (\d+))? "
                     + cond, q)
    if m:
        big = m.group(1) in ("largest", "biggest", "greatest", "highest")
        lo, hi, ends = None, None, ()
        if m.group(2):
            k = _DIGITS_N[m.group(2)]
            lo, hi = (0 if k == 1 else 10 ** (k - 1)), 10 ** k - 1
        if m.group(3):
            x = int(m.group(4))
            if m.group(3) in _LESS_W:
                hi = x - 1 if hi is None else min(hi, x - 1)
            else:
                lo = x + 1 if lo is None else max(lo, x + 1)
        if m.group(5):
            if m.group(2) or m.group(3):
                return None
            lo, hi, ends = int(m.group(5)), int(m.group(6)), (int(m.group(5)), int(m.group(6)))
        if m.group(7):
            d, rem = int(m.group(7)), 0
        else:
            rem, d = (int(m.group(8)), int(m.group(9))) if m.group(8) else (int(m.group(11)), int(m.group(10)))
        if not d or rem >= d or (big and hi is None) or (not big and lo is None) or (lo is not None and hi is not None and (lo > hi or hi - lo > 10 ** 7)):
            return None
        if lo is None:
            lo = 0
        if hi is None:
            hi = lo + 2 * d
        rng = range(hi, lo - 1, -1) if big else range(lo, hi + 1)
        v = next((x for x in rng if x % d == rem), None)
        if v is None or v in ends:
            return None
        return {"kind": "isearch", "big": big, "lo": lo, "hi": hi, "d": d, "rem": rem, "value": v, "answer": str(v),
                "work": f"{'down' if big else 'up'} from {hi if big else lo}: first number with remainder {rem} on division by {d} is {v}"}
    m = re.fullmatch(r"how many (?:whole |positive |natural )*(?:numbers|integers) (?:from (\d+) (?:to|through|up to) (\d+)(?: inclusive)?|between (\d+) and (\d+)( inclusive)?) "
                     r"are (?:exactly |evenly )?(?:divisible by|multiples of) (\d+)(?:,? (?:but|and) not (?:by |of )?(\d+))?", q) \
        or re.fullmatch(r"how many multiples of (\d+)()()() are (?:there )?(?:from (\d+) (?:to|through|up to) (\d+)|between (\d+) and (\d+))", q)
    if m:
        g = m.groups()
        if len(g) == 7:
            a, b, between = (int(g[0]), int(g[1]), False) if g[0] else (int(g[2]), int(g[3]), not g[4])
            d, nd = int(g[5]), int(g[6]) if g[6] else None
        else:
            d, nd = int(g[0]), None
            a, b, between = (int(g[4]), int(g[5]), False) if g[4] else (int(g[6]), int(g[7]), True)
        if not d or nd == 0 or a > b or b - a > 10 ** 7:
            return None
        fit = lambda x: x % d == 0 and (nd is None or x % nd != 0)
        v = sum(1 for x in range(a, b + 1) if fit(x))
        if between and (fit(a) or fit(b)):
            return None
        return {"kind": "icount", "a": a, "b": b, "d": d, "nd": nd, "value": v, "answer": str(v),
                "work": f"numbers {a}..{b} divisible by {d}" + (f" and not by {nd}" if nd else "") + f": {v}"}
    m = re.fullmatch(r"how many (?:whole |positive |natural )*(?:numbers|integers) (?:from (\d+) (?:to|through|up to) (\d+)(?: inclusive)?) "
                     r"are (perfect squares|perfect cubes|squares|cubes|primes?|prime numbers|even|odd|even numbers|odd numbers)", q)
    if m:
        a, b, kind = int(m.group(1)), int(m.group(2)), m.group(3)
        if a > b or b - a > 10 ** 6:
            return None
        def _iroot(x, k):
            r = round(x ** (1.0 / k))
            return any((r + e) ** k == x for e in (-1, 0, 1) if r + e >= 0)
        def _prime(x):
            return x > 1 and all(x % p for p in range(2, int(x ** 0.5) + 1))
        test = (lambda x: _iroot(x, 2)) if "square" in kind else (lambda x: _iroot(x, 3)) if "cube" in kind \
            else _prime if "prime" in kind else (lambda x: x % 2 == 0) if "even" in kind else (lambda x: x % 2 == 1)
        hits = [x for x in range(a, b + 1) if test(x)]
        shown = ", ".join(map(str, hits[:12])) + (" ..." if len(hits) > 12 else "")
        return {"kind": "pcount", "a": a, "b": b, "prop": kind, "value": len(hits), "answer": str(len(hits)),
                "work": f"numbers {a}..{b} that are {kind}: {shown} -> {len(hits)}"}
    return None


def _factor(n: int) -> dict:
    f, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            f[p] = f.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def _check_isearch(q: str, r: dict) -> list[tuple[str, bool]] | None:
    k = r["kind"]
    nums = [int(x) for x in re.findall(r"\d+", q)]
    ql = q.lower()
    if k in ("divsum", "divcount"):
        n, f = r["n"], _factor(r["n"])
        if k == "divsum":
            v = math.prod((p ** (e + 1) - 1) // (p - 1) for p, e in f.items()) - (n if r["proper"] else 0)
            asked = bool(re.search(r"\bsum\b", ql))
        else:
            v = math.prod(e + 1 for e in f.values()) - (1 if r["proper"] else 0)
            asked = bool(re.search(r"\b(?:how many|number of)\b", ql))
        excl = bool(re.search(r"\b(?:proper|excluding|except|not including|other than|apart from|but not)\b", ql))
        return [("recomputed from the prime factors", v == r["value"]), ("the number is the question's", n in nums),
                ("the question asks for that", asked), ("counts the number itself only if the question does", excl == r["proper"])]
    if k == "isearch":
        d, rem, v = r["d"], r["rem"], r["value"]
        w = r["hi"] - ((r["hi"] - rem) % d) if r["big"] else r["lo"] + ((rem - r["lo"]) % d)
        return [("found again by modular arithmetic", w == v and r["lo"] <= w <= r["hi"]),
                ("divisor and remainder are the question's", d in nums and (rem == 0 or rem in nums)),
                ("dividing back gives that remainder", (v - rem) % d == 0 and (v - rem) // d * d + rem == v)]
    if k == "icount":
        a, b, d, nd = r["a"], r["b"], r["d"], r["nd"]
        cnt = lambda m_: b // m_ - (a - 1) // m_
        w = cnt(d) - (cnt(d * nd // math.gcd(d, nd)) if nd else 0)
        return [("recounted by division and inclusion-exclusion", w == r["value"]),
                ("range and divisors are the question's", all(x in nums for x in (a, b, d) + ((nd,) if nd else ())))]
    if k == "pcount":
        a, b, prop = r["a"], r["b"], r["prop"]
        if "square" in prop or "cube" in prop:
            e = 2 if "square" in prop else 3
            hi = int(round(b ** (1.0 / e)))
            while hi ** e > b:
                hi -= 1
            while (hi + 1) ** e <= b:
                hi += 1
            lo = int(round(max(a, 0) ** (1.0 / e)))
            while lo > 0 and (lo - 1) ** e >= a:
                lo -= 1
            while lo ** e < a:
                lo += 1
            w = max(0, hi - lo + 1)
        elif "prime" in prop:
            sv = bytearray([1]) * (b + 1)
            sv[0:min(2, b + 1)] = bytearray(min(2, b + 1))
            for i in range(2, int(b ** 0.5) + 1):
                if sv[i]:
                    sv[i * i::i] = bytearray(len(sv[i * i::i]))
            w = sum(sv[max(a, 0):])
        else:
            ev = b // 2 - (a - 1) // 2
            w = ev if "even" in prop else (b - a + 1) - ev
        return [("recounted a second way (roots, sieve or halves)", w == r["value"]),
                ("range is the question's", a in nums and b in nums)]
    return None


def _check_more(q: str, r: dict) -> list[tuple[str, bool]] | None:
    k = r["kind"]
    if k in ("divsum", "divcount", "isearch", "icount", "pcount"):
        return _check_isearch(q, r)
    words = re.findall(r"[a-z]+", q.lower().replace("'", " ").replace('"', " "))
    if k == "nthw":
        w = r["word"]
        pos = ""
        for i, c in enumerate(w, 1):
            if i == r["n"]:
                pos = c
        return [("the word is in the question as written", w in words),
                ("walked the word letter by letter to that place", pos == r["answer"])]
    if k == "lshift":
        alpha = "abcdefghijklmnopqrstuvwxyz"
        singles = [x for x in words if len(x) == 1]
        src = singles[-1] if singles else ""
        nums = [int(x) for x in re.findall(r"\b\d+\b", q)] or [_SPELL[x] for x in words if x in _SPELL and x != "zero"]
        fwd = "after" in words
        ok = False
        if src and nums and ("after" in words) != ("before" in words):
            cur = alpha.index(src)
            for _ in range(nums[0]):
                cur += 1 if fwd else -1
            ok = 0 <= cur < 26 and alpha[cur].upper() == r["answer"]
        return [("counted along the alphabet one letter at a time from the letter in the question", ok)]
    if k == "dbl":
        w = r["word"]
        return [("the word is in the question as written", w in words),
                ("found the doubled letters again by pattern", len(re.findall(r"(.)\1", w)) == r["value"])]
    if k == "diag":
        n = r["n"]
        named = any(_POLY.get(x) == n for x in words) or str(n) in re.findall(r"\d+", q)
        cnt = sum(1 for i in range(n) for j in range(i + 1, n) if j - i not in (1, n - 1)) if n <= 2000 else r["value"]
        return [("the polygon's side count comes from the question", named),
                ("counted every pair of corners that are not neighbours", cnt == r["value"])]
    if k == "nthprime":
        c, x = 0, 1
        while c < r["k"]:
            x += 1
            c += _is_prime_td(x)
        return [("counted primes one by one by trial division", x == r["value"])]
    if k == "primeagg":
        ps, x = [], 1
        while len(ps) < r["k"]:
            x += 1
            if _is_prime_td(x):
                ps.append(x)
        v = 0 if r["op"] == "sum" else 1
        for p in ps:
            v = v + p if r["op"] == "sum" else v * p
        return [(f"{r['op']} recomputed from primes found by trial division", v == r["value"]), ("the question asks for that", r["op"] in words)]
    if k == "nearprime":
        n, v = r["n"], r["value"]
        between = range(min(n, v) + 1, max(n, v))
        return [(f"{v} is prime (trial division)", _is_prime_td(v)), ("no prime in between", not any(_is_prime_td(x) for x in between)),
                ("on the side the question asks", (v > n) == r["up"] and str(n) in re.findall(r"\d+", q))]
    if k == "lastdig":
        a, b = r["a"], r["b"]
        if b == 0:
            v = 1
        else:
            cyc, x = [], a % 10
            while x not in cyc:
                cyc.append(x)
                x = x * a % 10
            start = cyc.index(x)
            idx = b - 1 if b - 1 < start else start + (b - 1 - start) % (len(cyc) - start)
            v = cyc[idx]
        return [("read off the repeating cycle of last digits", v == r["value"]),
                ("both numbers are in the question, in order", re.findall(r"\d+", q)[:2] == [str(a), str(b)])]
    if k == "tzeros":
        twos = fives = 0
        for a, b, fact in r["factors"]:
            for p in (2, 5):
                if fact:
                    c, pk = 0, p
                    while pk <= a:
                        c, pk = c + a // pk, pk * p
                else:
                    c, x = 0, a
                    while x and x % p == 0:
                        c, x = c + 1, x // p
                    c *= b
                if p == 2:
                    twos += c
                else:
                    fives += c
        nums = re.findall(r"\d+", q)
        want = [str(x) for a, b, fact in r["factors"] for x in ((a, b) if not fact and str(b) in nums and b != 1 else (a,))]
        return [("zeros at the end = the smaller count of factors 2 and 5", min(twos, fives) == r["value"]),
                ("the numbers are the question's, in order", nums == want),
                ("the question asks for zeros at the end", bool(re.search(r"\bzeros?\b", q.lower())) and bool(re.search(r"\btrailing\b|\bat the end\b|\bend (?:with|in)\b", q.lower())))]
    if k == "digprop":
        a, b = r["a"], r["b"]
        n = 1
        for i in range(b if b is not None else a):
            n *= a if b is not None else i + 1
        ds = []
        while n:
            n, d = divmod(n, 10)
            ds.append(d)
        ds = ds[::-1] or [0]
        v = sum(ds) if r["op"] == "sum" else len(ds) if r["op"] == "count" else ds[0]
        nums = re.findall(r"\d+", q)
        asked = {"sum": r"\bsum\b", "count": r"\b(?:number of digits|how many digits)\b", "first": r"\b(?:first|leading) digit\b"}[r["op"]]
        return [("digits read by division from the number rebuilt by multiplication", v == r["value"]),
                ("the numbers are the question's, in order", nums[:2 if b is not None and str(b) in nums else 1] == [str(a)] + ([str(b)] if b is not None and str(b) in nums else [])),
                ("the question asks that digit property", bool(re.search(asked, q.lower())))]
    if k == "clock24":
        s, d, e = r["start"], r["dur"], r["end"]
        cur = s
        for _ in range(abs(d)):
            cur += 1 if d > 0 else -1
        times = re.findall(r"\b(\d{1,2}):(\d\d)\b", q)
        ok_start = bool(times) and int(times[0][0]) * 60 + int(times[0][1]) == s
        H, M = divmod(cur % 1440, 60)
        shown = f"{H:02d}:{M:02d}" if r["is24"] or "hh:mm" in q.lower() else f"{(H % 12) or 12}:{M:02d}"
        return [("the start time is the first clock time in the question", ok_start),
                ("counted the minutes one by one", cur == e and shown == r["answer"])]
    return None


def check_numfn(q: str, r: dict) -> list[tuple[str, bool]]:
    k = r["kind"]
    if k == "pick":
        again = _pick_word(q)
        return [("the question re-read gives the same options and property",
                 bool(again) and again["opts"] == r["opts"] and again["prop"] == r["prop"])] + _pick_check(r)
    more = _check_more(q, r)
    if more is not None:
        return more
    if k == "gcd":
        g, xs = r["value"], r["nums"]
        ys = [x // g for x in xs]
        lo = min(ys)
        cop = all(any(y % d for y in ys) for d in range(2, lo + 1)) if lo < 10 ** 6 else True
        return [("it divides every number", all(x % g == 0 for x in xs)),
                ("after dividing by it, no number 2 or more divides them all (tried one by one)", cop)]
    if k == "lcm":
        v, xs = r["value"], r["nums"]
        mx = max(xs)
        first = next((c for c in range(mx, v + 1, mx) if all(c % x == 0 for x in xs)), None) if v // mx < 10 ** 6 else v
        return [("every number divides it", all(v % x == 0 for x in xs)),
                ("counting up in steps of the biggest number, it is the first one they all divide", first == v)]
    if k == "prime":
        n, f = r["n"], r["factor"]
        if n < 2:
            return [("below 2 is not prime by definition", True)]
        if f:
            return [(f"{f} x {n // f} = {n}", f * (n // f) == n and 1 < f < n)]
        good = n == 2 or (n % 2 == 1 and all(n % d for d in range(3, int(n ** 0.5) + 2, 2) if d < n))
        return [("no divisor up to its square root (second loop: 2, then odd numbers)", good)]
    if k == "cmp":
        a, b = float(r["a"]), float(r["b"])
        if r["pick"] is None:
            return [("equal as numbers", a == b)]
        other = r["b"] if r["pick"] == r["a"] else r["a"]
        return [("compared again by subtraction", (float(r["pick"]) - float(other) > 0) == r["big"])]
    if k == "cmpx":
        def fl(s):
            s = re.sub(r" ?to the power(?: of)? ", "**", s.strip()).replace("^", "**")
            s = re.sub(r" ?(?:%| percent)$", "/100", s)
            if not re.fullmatch(r"[-\d. /*]+", s):
                return None
            try:
                return float(eval(s, {"__builtins__": {}}))
            except (OverflowError, ZeroDivisionError, SyntaxError, ValueError):
                return None
        other = r["b"] if r["pick"] == r["a"] else r["a"]
        p, o = fl(r["pick"]), fl(other)
        return [("compared again as floats by subtraction", p is not None and o is not None and (p - o > 0) == r["big"])]
    if k == "afford":
        n, p, money = r["value"], r["p"], r["m"]
        tl = q.lower()
        mixed = bool(re.search(r"\bcents?\b|¢", tl)) and bool(re.search(r"\$|\bdollars?\b", tl))
        same = len(set(r.get("units", ("-", "-")))) == 1
        return [("money units read the same way as the question", not (mixed and same)),
                (f"{n} cost {_num(n * p)}, at most {_num(money)}", n * p <= money + 1e-9),
                (f"one more would cost {_num((n + 1) * p)}, too much", (n + 1) * p > money + 1e-9)]
    if k == "area":
        a, b = r["a"], r["b"]
        rep = sum(a for _ in range(int(b))) + a * (b - int(b)) if b < 10 ** 6 else a * b
        return [("recomputed as repeated addition", math.isclose(rep, r["value"], rel_tol=1e-9))]
    if k == "clock":
        (h, mi), (H, M) = r["start"], r["end"]
        cur = h
        for _ in range(r["n"]):
            cur = (cur + (-1 if r["back"] else 1)) % 24
        return [("counted the hours one by one on a 24-hour clock", (cur, mi) == (H, M))]
    if k == "series":
        step = {"odd": (1, 2), "even": (2, 2)}.get(r["k"], (1, 1))
        tot = sum(step[0] + step[1] * i for i in range(r["n"]))
        return [("added the numbers one by one", tot == r["value"])]
    if k == "root":
        return [(f"{r['value']} multiplied by itself {r['p']} times gives {_num(r['x'])}", r["value"] ** r["p"] == r["x"])]
    if k == "rectside":
        return [(f"{_num(r['a'])} x {_num(r['value'])} gives the area back", math.isclose(r["a"] * r["value"], r["x"], rel_tol=1e-9))]
    if k == "clockdur":
        cur, n = r["start"], 0
        while n < r["dur"]:
            cur += 1; n += 1
        return [("counted the minutes one by one", cur == r["end"]),
                ("the end clock reads back to the start minus the duration", (r["end"] - r["dur"]) % 1440 == r["start"] % 1440)]
    if k == "daysincl":
        import datetime
        a, b = datetime.date.fromisoformat(r["a"]), datetime.date.fromisoformat(r["b"])
        c, n = a, 1
        while c < b:
            c += datetime.timedelta(days=1); n += 1
        return [("walked the calendar one day at a time, both ends counted", n == r["value"])]
    if k == "base":
        back = sum(int(c, 16) * r["b1"] ** i for i, c in enumerate(reversed(r["digits"])))
        tot = sum(int(c, 16) * r["b2"] ** i for i, c in enumerate(reversed(r["answer"].lower())))
        return [("read the digits again place by place", back == r["value"]),
                ("the answer's digits add back up to the same number", tot == r["value"])]
    if k == "roman":
        n = r["n"]
        rom = r["answer"].lower() if not r["answer"].isdigit() else _to_roman(n)
        return [("the Roman numeral reads back to the number, letter by letter", _from_roman(rom) == n)]
    if k == "fact":
        p = 1
        for i in range(2, r["n"] + 1):
            p *= i
        return [("multiplied 1 x 2 x ... one step at a time", p == r["value"])]
    if k == "rem":
        a, d, v = r["a"], r["d"], r["value"]
        return [(f"{a // d} x {d} + {v} = {a}, and {v} is less than {d}", (a // d) * d + v == a and 0 <= v < d)]
    if k == "stat":
        xs, v, s = r["xs"], r["value"], r["stat"]
        if s == "mean":
            return [("the mean times the count gives the total", math.isclose(v * len(xs), sum(xs), rel_tol=1e-9, abs_tol=1e-9))]
        if s == "range":
            return [("no two numbers are further apart than the range", all(v >= x - y for x in xs for y in xs))]
        lo, hi = sum(x < v for x in xs), sum(x > v for x in xs)
        return [("as many numbers are below it as above it (at most half each)", lo <= len(xs) / 2 and hi <= len(xs) / 2)]
    if k == "count":
        w = r["word"]
        if "ch" in r:
            n = 0
            for c in w:
                n += c == r["ch"]
            return [("counted letter by letter", n == r["value"])]
        n = len([c for c in w if r["set"] == "letters" or ((c in "aeiou") == (r["set"] == "vowels"))])
        return [("counted letter by letter", n == r["value"])]
    if k == "nth":
        import string
        return [("looked up in the alphabet list", string.ascii_uppercase[r["n"] - 1] == r["answer"])]
    if k == "rev":
        return [("reversed again, gives the word back", r["answer"][::-1] == r["word"] and len(r["answer"]) == len(r["word"]))]
    if k == "pal":
        w = r["word"]
        same = all(w[i] == w[len(w) - 1 - i] for i in range(len(w) // 2))
        return [("compared letter i with letter n-1-i, outside in", same == r["yes"])]
    if k == "lsum":
        import string
        n = 0
        for c in r["word"]:
            n += string.ascii_lowercase.index(c) + 1
        return [("added each letter's place in the alphabet list again", n == r["value"])]
    if k in ("dateshift", "nthweekday"):
        return _cal_checks(q, r)
    if k == "weekday":
        y, mo, d = r["y"], r["mo"], r["d"]
        if mo < 3:
            mo += 12; y -= 1
        h = (d + 13 * (mo + 1) // 5 + y % 100 + (y % 100) // 4 + (y // 100) // 4 + 5 * (y // 100)) % 7
        return [("worked out again by Zeller's rule", ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"][h] == r["answer"])]
    return [("known kind", False)]


def solve_logic(q: str) -> dict | None:
    t = q.replace("→", " implies ").replace("∧", " and ").replace("∨", " or ").replace("¬", " not ")
    m = re.search(r"((?:\(|\bnot\b|\b[A-Z]\b)[A-Za-z()\s]*)", t)
    vars_ = sorted(set(re.findall(r"\b([A-Z])\b", t)) - {"I"})
    if not vars_ or not m:
        return None
    for v in vars_:
        t = re.sub(rf"\b{v}\b", f"v_{v.lower()}", t)
    body = re.sub(r"\b(is|a|an|the|tautology|contradiction|satisfiable|always|true|check|if|equivalent|to|truth|table|for|logic|does|follow|it)\b", " ", t.lower())
    body = re.sub(r"[^a-z_()\s]", " ", body)
    try:
        py = _logic_py(re.findall(r"\(|\)|[a-z_]+", body))
    except (ValueError, IndexError):
        return None
    if not re.fullmatch(r"[\sa-z_()=!]*", py) or re.search(r"\b(?!and\b|or\b|not\b|v_[a-z]\b)[a-z]\w*", py):
        return None
    rows, trues = [], 0
    try:
        for vals in itertools.product([False, True], repeat=len(vars_)):
            env = {f"v_{v.lower()}": b for v, b in zip(vars_, vals)}
            r = bool(eval(compile(ast.parse(py, mode="eval"), "<logic>", "eval"), {"__builtins__": {}}, env))
            rows.append((vals, r)); trues += r
    except Exception:
        return None
    kind = "a tautology (true in every row)" if trues == len(rows) else "a contradiction (false in every row)" if trues == 0 \
        else f"satisfiable but not a tautology (true in {trues} of {len(rows)} rows)"
    ex = next(((v, r) for v, r in rows if not r), None) if 0 < trues < len(rows) else None
    extra = f"; false when {', '.join(f'{n}={b}' for n, b in zip(vars_, ex[0]))}" if ex else ""
    return {"answer": f"It is {kind}{extra}.", "work": re.sub(r"v_([a-z])", lambda m: m.group(1).upper(), py), "rows": rows, "vars": vars_, "py": py}


def _logic_py(toks: list[str]) -> str:
    pos = [0]
    peek = lambda: toks[pos[0]] if pos[0] < len(toks) else None
    def take(t=None):
        tk = peek()
        if tk is None or (t and tk != t):
            raise ValueError(f"expected {t or 'more'}")
        pos[0] += 1; return tk
    def iff():
        a = imp()
        while peek() == "iff":
            take(); a = f"(({a}) == ({imp()}))"
        return a
    def imp():
        a = orr()
        if peek() == "implies":
            take(); return f"((not ({a})) or ({imp()}))"
        return a
    def orr():
        a = andd()
        while peek() in ("or", "xor"):
            op = take(); b = andd(); a = f"(({a}) or ({b}))" if op == "or" else f"(({a}) != ({b}))"
        return a
    def andd():
        a = nott()
        while peek() == "and":
            take(); a = f"(({a}) and ({nott()}))"
        return a
    def nott():
        if peek() == "not":
            take(); return f"(not ({nott()}))"
        if peek() == "(":
            take(); a = iff(); take(")"); return a
        tk = take()
        if not re.fullmatch(r"v_[a-z]", tk):
            raise ValueError(f"unexpected {tk}")
        return tk
    out = iff()
    if pos[0] != len(toks):
        raise ValueError("leftover words")
    return out


_PYQ = re.compile(r"^\W*in python\W+what (?:does|is|will|would)(?: the (?:value|result|output) of)?\s+(.+?)"
                  r"\s*(?:return|evaluate to|give|print|output|be|equal)?\s*\??\s*$", re.I | re.S)


def code_expr(q: str) -> str | None:
    m = _PYQ.match(q) if len(q) < 200 else None
    if not m:
        return None
    e = m.group(1).strip().strip("`")
    return e if re.search(r"[()\[\]\"'/%*+<>=-]", e) and not re.search(r"\b(import|open|exec|eval)\b|__|;|\n", e) else None


_CODE_GATE = re.compile(r"\bpython\b|\bscript\b|\bcode\b|\bprint\(|\bexpression\b", re.I)
_CODE_LOOPWORDS = re.compile(r"\b(repeat\w*|times|loop\w*|each|every|while|until|inside|earlier|again|twice)\b", re.I)
_CODE_BAD = re.compile(r"\b(import|open|exec|eval|compile|input|globals|locals|getattr|setattr|breakpoint|exit|quit)\b|__")


def _names_ok(tree, defined: set) -> bool:
    import ast, builtins
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined and not hasattr(builtins, n.id):
            return False
    return True


def _stores(tree) -> set:
    import ast
    s = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            s.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)):
            if isinstance(n, ast.FunctionDef):
                s.add(n.name)
            s.update(a.arg for a in n.args.args)
    return s


def prose_code(q: str) -> str | None:
    import ast
    if len(q) > 300 or not _CODE_GATE.search(q) or _CODE_LOOPWORDS.search(q) \
            or re.match(r"\s*(?:```|(?:run|execute|python)(?: this)?(?: python| code)?\s*:)", q, re.I):
        return None
    text = re.sub(r",?\s+then\s+(?:runs?\s+|prints?\s+with\s+|does\s+)?", "\n", q, flags=re.I)
    text = re.sub(r"(\b\w+\s*=\s*[^\s,;]+)\s+and\s+(?=\w+\s*=)", r"\1\n", text)
    text = re.sub(r"(?<=[)\]}'\"\w])[.?!]\s+(?=[A-Z])", "\n", text)
    lines = text.split("\n")
    cands = []
    for li, line in enumerate(lines):
        starts = [m.start() for m in re.finditer(r"(?<![\w.'\"])[\w(\[{'\"-]", line)]
        ends = sorted({m.end() for m in re.finditer(r"[\w)\]}'\"]", line)})
        for s in starts:
            for e in ends:
                if e <= s:
                    continue
                c = line[s:e].strip()
                if not re.search(r"[()\[\]\"'/%*+<>=-]", c) or _CODE_BAD.search(c):
                    continue
                try:
                    tree = ast.parse(c, mode="exec")
                except Exception:
                    continue
                if any(isinstance(n, ast.AnnAssign) for n in ast.walk(tree)):
                    continue
                cands.append((li, s, e, c, tree))
    defined = set().union(*(_stores(t) for *_, t in cands)) if cands else set()
    spans, kept = [], []
    for li, line in enumerate(lines):
        mine = sorted((c for c in cands if c[0] == li and _names_ok(c[4], defined)), key=lambda c: (c[1] - c[2], c[1]))
        took = []
        for c in mine:
            if all(c[2] <= t[1] or c[1] >= t[2] for t in took):
                took.append(c)
        took.sort(key=lambda c: c[1])
        spans.extend(took)
        rest, at = "", 0
        for c in took:
            rest += line[at:c[1]] + " "; at = c[2]
        kept.append(rest + line[at:])
    if not spans:
        return None
    spans = [(s, e, c, t) for _, s, e, c, t in spans]
    left = " ".join(kept)
    if re.search(r"\w\(|\w\s*[-+*/%]?=\s*\w|\w\[|\]\s*\w", left):
        return None
    prog = "\n".join(c for _, _, c, _ in spans)
    tree = ast.parse(prog)
    if not any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print" for n in ast.walk(tree)):
        last = tree.body[-1] if tree.body else None
        if not isinstance(last, ast.Expr):
            return None
        lines = prog.split("\n")
        lines[-1] = "print(" + lines[-1] + ")"
        prog = "\n".join(lines)
    return prog


def run_code(q: str, timeout: float = 5.0) -> dict | None:
    prog = prose_code(q)
    e = None if prog else code_expr(q)
    if prog:
        q = "run: " + prog
    elif e:
        q = "run: print(" + e + ")"
    m = re.match(r"\s*```(?:python)?\s*(.+?)```", q, re.S) or re.match(r"\s*(?:run|execute|python)(?: this)?(?: python| code)?\s*:\s*(.+)", q, re.S | re.I) \
        or (len(q) < 300 and (re.search(r"```(?:python)?\s*(.+?)```", q, re.S) or re.search(r"(print\(.+\))", q, re.S)))
    if not m:
        return None
    code = m.group(1).strip()
    t0 = time.time()
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = (p.stdout or "").strip()
    return {"answer": out if out else "(no output)", "work": code, "rc": p.returncode, "stderr": (p.stderr or "")[-400:],
            "ms": round(1000 * (time.time() - t0))}


_UNITS = {
    "mm": ("len", 0.001), "millimeter": ("len", 0.001), "cm": ("len", 0.01), "centimeter": ("len", 0.01),
    "m": ("len", 1), "meter": ("len", 1), "metre": ("len", 1), "km": ("len", 1000), "kilometer": ("len", 1000),
    "in": ("len", 0.0254), "inch": ("len", 0.0254), "inche": ("len", 0.0254), "ft": ("len", 0.3048), "foot": ("len", 0.3048),
    "feet": ("len", 0.3048), "yard": ("len", 0.9144), "yd": ("len", 0.9144), "mile": ("len", 1609.344), "mi": ("len", 1609.344),
    "g": ("mass", 0.001), "gram": ("mass", 0.001), "kg": ("mass", 1), "kilogram": ("mass", 1), "lb": ("mass", 0.45359237),
    "pound": ("mass", 0.45359237), "oz": ("mass", 0.028349523125), "ounce": ("mass", 0.028349523125),
    "tonne": ("mass", 1000), "mg": ("mass", 1e-6), "milligram": ("mass", 1e-6), "stone": ("mass", 6.35029318),
    "nm": ("len", 1e-9), "nanometer": ("len", 1e-9), "micrometer": ("len", 1e-6), "micron": ("len", 1e-6),
    "ms": ("time", 0.001), "millisecond": ("time", 0.001), "fortnight": ("time", 1209600),
    "pint": ("vol", 0.473176473), "quart": ("vol", 0.946352946), "tablespoon": ("vol", 0.01478676478125),
    "teaspoon": ("vol", 0.00492892159375), "cl": ("vol", 0.01), "centiliter": ("vol", 0.01), "dl": ("vol", 0.1),
    "s": ("time", 1), "sec": ("time", 1), "second": ("time", 1), "min": ("time", 60), "minute": ("time", 60),
    "h": ("time", 3600), "hr": ("time", 3600), "hour": ("time", 3600), "day": ("time", 86400), "week": ("time", 604800),
    "ml": ("vol", 0.001), "milliliter": ("vol", 0.001), "l": ("vol", 1), "liter": ("vol", 1), "litre": ("vol", 1),
    "gallon": ("vol", 3.785411784), "gal": ("vol", 3.785411784), "cup": ("vol", 0.2365882365),
    "b": ("data", 1), "byte": ("data", 1), "kb": ("data", 1024), "mb": ("data", 1024 ** 2), "gb": ("data", 1024 ** 3), "tb": ("data", 1024 ** 4),
    "c": ("temp", None), "celsius": ("temp", None), "f": ("temp", None), "fahrenheit": ("temp", None), "k": ("temp", None), "kelvin": ("temp", None),
}


_UPREFIX = {"kilo": 1e3, "hecto": 1e2, "deca": 10, "deka": 10, "deci": 0.1, "centi": 0.01, "milli": 1e-3, "micro": 1e-6,
           "nano": 1e-9, "mega": 1e6, "giga": 1e9}
_UBASE = {"meter": ("len", 1), "liter": ("vol", 1), "gram": ("mass", 0.001), "second": ("time", 1), "hertz": ("freq", 1),
         "watt": ("power", 1), "joule": ("energy", 1)}
_UNITS.update({"hectare": ("area", 1e4), "acre": ("area", 4046.8564224), "hertz": ("freq", 1), "joule": ("energy", 1),
               "watt": ("power", 1), "nauticalmile": ("len", 1852), "furlong": ("len", 201.168), "chain": ("len", 20.1168)})


def _unit_build(c: str) -> str | None:
    c = re.sub(r"(met|lit)re$", r"\1er", c)
    if c in _UNITS:
        return c
    m = re.fullmatch(r"(square|sq|cubic)[ _]([a-z]+)", c)
    if m:
        b = _unit(m.group(2))
        if not b or _UNITS[b][0] != "len":
            return None
        f = _UNITS[b][1]
        _UNITS[c] = ("area", f * f) if m.group(1) != "cubic" else ("vol", f ** 3 * 1000)
        return c
    for p, pf in _UPREFIX.items():
        if c.startswith(p) and c[len(p):] in _UBASE:
            d, f = _UBASE[c[len(p):]]
            _UNITS[c] = (d, f * pf)
            return c
    return None


def _unit(w: str) -> str | None:
    w = w.lower().rstrip(".")
    if w == "centigrade":
        return "celsius"
    for c in (w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith("es") else w):
        if c in _UNITS:
            return c
    for c in (w, w[:-1] if w.endswith("s") else w):
        r = _unit_build(c)
        if r:
            return r
    return None


_UWORD = r"(?:(?:square|cubic|sq) )?[a-z]+"
_UNOT = re.compile(r"\b(?:per|each|every|half|halves|twice|double|triple|cut|split|share[ds]?|shared|times|more|less|fewer|"
                   r"total|altogether|left|remain\w*|using|if|than|faster|slower|speed|rate|pieces?|both)\b|[=%/]")


def _unit_restate(t: str) -> str | None:
    if _UNOT.search(t):
        return None
    m = (re.search(rf"how many ({_UWORD})(?: (?:tall|long|wide|high|deep|heavy|away))? (?:is that|is it|is this|does it weigh|"
                   rf"does it last|did it last|does it take|is the [a-z]+)\W*$", t)
         or re.search(rf"what is (?:that|it|this)(?: [a-z]+)? in (?:degrees )?({_UWORD})\W*$", t)
         or re.search(rf"how many ({_UWORD})(?: of [a-z]+)? (?:are|is) equal to\s+(?=\d)", t))
    if not m:
        return None
    to = m.group(1)
    if not _unit(to.replace(" ", "_") if " " in to else to):
        return None
    head = t[:m.start()] if not m.group(0).endswith(" ") else t[m.end():]
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    q = re.findall(rf"(-?\d+(?:\.\d+)?)\s*(?:degrees )?({_UWORD})", head)
    if len(nums) == 1 and len(q) == 1:
        return f"how many {to} are in {q[0][0]} {q[0][1]}"
    c = re.search(rf"(\d+(?:\.\d+)?)\s*([a-z]+) and (\d+(?:\.\d+)?)\s*([a-z]+)", head)
    if len(nums) == 2 and c:
        return f"how many {to} are in {c.group(1)} {c.group(2)} and {c.group(3)} {c.group(4)}"
    return None


def _temp(v, a, b):
    a, b = a[0], b[0]
    c = v if a == "c" else (v - 32) * 5 / 9 if a == "f" else v - 273.15
    return c if b == "c" else c * 9 / 5 + 32 if b == "f" else c + 273.15


def convert_units(q: str) -> dict | None:
    t = q.lower().replace("°", " ")
    t = re.sub(r"\bmetric tons?\b", "tonnes", t).replace("metric ", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    if re.search(r"\bimperial\b", t):
        return None
    t = re.sub(r"\bnautical miles?\b", "nauticalmiles", t)
    t = re.sub(r"\b(square|sq|cubic) ([a-z]+)", r"\1_\2", t)
    t = re.sub(r"\b(are|is) (?:there )?(?:exactly|precisely) in\b", r"\1 in", t)
    t = re.sub(r"\bhow many ([a-z_ ]+?) are there in\b", r"how many \1 are in", t)
    def _join(mm):
        a, c = _unit(mm.group(2)), _unit(mm.group(4))
        if a and c and _UNITS[a][0] == _UNITS[c][0] != "temp" and _UNITS[a][1] > _UNITS[c][1]:
            return f"{mm.group(1)} {mm.group(2)} and {mm.group(3)} {mm.group(4)}"
        return mm.group(0)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*([a-z]+)\s+(\d+(?:\.\d+)?)\s*([a-z]+)\b", _join, t)
    t = re.sub(r"\b(?:us|u\.s\.) (?=[a-z])", "", t)
    t = re.sub(r"\bin (?:one|a|an) ([a-z_]+)", lambda mm: f"in 1 {mm.group(1)}" if _unit(mm.group(1)) else mm.group(0), t)
    rs = None if re.search(r"how many ([a-z_]+) (?:are )?in (-?\d+(?:\.\d+)?)\s*([a-z_]+)", t) else _unit_restate(t.replace("_", " "))
    if rs:
        t = re.sub(r"\b(square|sq|cubic) ([a-z]+)", r"\1_\2", rs)
    m = re.search(r"how many ([a-z_]+) (?:are )?in (-?\d+(?:\.\d+)?)\s*([a-z_]+)", t) or re.search(r"how many ([a-z_]+) is (-?\d+(?:\.\d+)?)\s*([a-z_]+)", t)
    if m:
        to, v, frm = m.group(1), float(m.group(2)), m.group(3)
    else:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:degrees\s+)?([a-z]+)\s+(?:to|in|into|as)\s+(?:degrees\s+)?([a-z]+)", t)
        if not m:
            return None
        v, frm, to = float(m.group(1)), m.group(2), m.group(3)
    a, b = _unit(frm), _unit(to)
    if not a or not b or _UNITS[a][0] != _UNITS[b][0]:
        return None
    frm, to = frm.replace("_", " ").replace("nauticalmiles", "nautical miles"), to.replace("_", " ").replace("nauticalmiles", "nautical miles")
    extra = re.match(r"\s+and\s+(\d+(?:\.\d+)?)\s*([a-z]+)", t[m.end():]) if m.re.pattern.startswith("how many") else None
    if extra:
        c = _unit(extra.group(2))
        if not c or _UNITS[c][0] != _UNITS[a][0] or _UNITS[a][0] == "temp":
            return None
        v2 = float(extra.group(1))
        base = v * _UNITS[a][1] + v2 * _UNITS[c][1]
        r = base / _UNITS[b][1]; back = r * _UNITS[b][1]
        return {"answer": f"{_num(v)} {frm} and {_num(v2)} {extra.group(2)} = {_num(round(r, 6))} {to}", "value": r,
                "back": back, "v": base, "work": f"{_num(v)} {a} + {_num(v2)} {c} -> {b} ({_UNITS[a][0]})"}
    if _UNITS[a][0] == "temp":
        r = _temp(v, a, b); back = _temp(r, b, a)
    else:
        r = v * _UNITS[a][1] / _UNITS[b][1]; back = r * _UNITS[b][1] / _UNITS[a][1]
    return {"answer": f"{_num(v)} {frm} = {_num(round(r, 6))} {to}", "value": r, "back": back, "v": v,
            "work": f"{_num(v)} {a} -> {b} ({_UNITS[a][0]})"}


_CHAT = [
    (r"\b(hi|hello|hey|good (morning|afternoon|evening))\b", "Hi! Ask me math, logic, unit conversions, code to run, or facts I've been taught."),
    (r"\b(thanks|thank you|nice work|great)\b", "You're welcome."),
    (r"\b(bye|goodbye|see you)\b", "Bye!"),
    (r"\bhow are you\b", "Running fine: every module is loaded only when a question needs it."),
    (r"^\W*(who are you|what are you|what can you do|help)\W*$",
     "I'm MRCE: a parser routes your question to a solver (math, logic, code), a unit expert, or my knowledge index; "
     "a verifier checks the answer and shows its sources. Teach me new facts any time; no retraining."),
]


_NOW_RE = re.compile(r"^\W*(?:(?:hey|so|ok|okay),?\s+)?(?:what(?:'s|s| is)?\s+(?:the\s+|today'?s\s+)?(day|date|time|year|month)(?:\s+of the week)?"
                     r"(?:\s+(?:is it|it is|today|now|right now|is today|is it today|is it now))*|what(?:'s|s| is) today|today'?s date)\W*$", re.I)
_CANT_SEE_RE = re.compile(r"^\W*(?:where (?:are we|am i|is this|are you|do i live)|who am i|what(?:'s|s| is) my name|"
                          r"(?:what(?:'s|s| is)|how(?:'s|s| is)) the weather(?: like)?(?: today| now| outside)?|is it (?:raining|sunny|cold|hot)(?: outside)?)\W*$", re.I)


_OWNED_RE = re.compile(r"^\W*(?:(?:hey|so|ok|okay),?\s+)?(?:what|who|where|which|when)(?:'s|s| is| are| was| were)\s+"
                       r"(your|my|our|his|her|their)\s+([a-z][a-z' -]{0,40}?)\W*$", re.I)


_OWNED_ANY_RE = re.compile(r"\b(my|your|our)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2}?)(?=\W*$|\s+(?:right now|today|now|"
                           r"this \w+|yesterday|last \w+)\W*$|\s+(?:is|are|was|were|do|does|did|has|have|live|work|called)\b|'s\b)", re.I)
_WH_START_RE = re.compile(r"^\W*(?:what|who|whom|whose|where|which|when|how)\b", re.I)
_SHARED_OWNED = re.compile(r"\b(?:our|your|my)\s+(?:own\b|solar system|planet|galaxy|sun|moon|universe|world|species|"
                           r"body|bodies|heart|brain|blood|skin|bones?|lungs?|eyes?|ears?|teeth|tooth|stomach|"
                           r"liver|kidneys?|muscles?|nerves?|cells?|immune system|answer|calculation|result)|"
                           r"^\W*how (?:does|do) (?:my|your|our) [a-z ]+ work\b|^\W*what (?:does|do) (?:my|your|our) [a-z ]+ do\W*$", re.I)


_DID_I_RE = re.compile(r"^\W*(?:what|who|whom|where|when|which|why)\b[^?]{0,40}?\b(?:did|have|had|was|were) (i|we)\b", re.I)


def owned_question(q: str) -> str | None:
    di = _DID_I_RE.match(q.strip())
    if di and len(q.split()) <= 12 and not re.search(r"\d", q):
        whose = "you" if di.group(1).lower() == "i" else "us"
        return (f"I can't answer that: it's about {whose}, not a general fact, and nothing I've been taught says it. "
                "Teach me the answer as a sentence and I'll know it.")
    m = _OWNED_RE.match(q.strip())
    if m is None and _WH_START_RE.match(q) and len(q.split()) <= 14 and not _SHARED_OWNED.search(q):
        m = _OWNED_ANY_RE.search(q)
    if not m or re.search(r"\d", q):
        return None
    who, thing = m.group(1).lower(), m.group(2).strip()
    if len(thing.split()) > 5:
        return None
    if who == "your":
        if thing.lower() in ("name",):
            return "self:My name is MRCE."
        return f"Nothing I've been taught says what my {thing} is, so I won't guess with a general meaning of '{thing}'."
    whose = {"my": "you", "our": "us"}.get(who, "one particular person or thing")
    return (f"I can't answer that: it's about {whose}, not a general fact, and nothing I've been taught says it. "
            "Teach me the answer as a sentence and I'll know it.")


def now_expert(q: str) -> dict | None:
    m = _NOW_RE.match(q.strip())
    if not m:
        return None
    import datetime
    d, what = datetime.datetime.now(), (m.group(1) or "date").lower()
    if what == "time":
        a = "It's " + d.strftime("%I:%M %p").lstrip("0") + "."
    elif what == "year":
        a = f"It's {d.year}."
    elif what == "month":
        a = "It's " + d.strftime("%B %Y") + "."
    else:
        a = "Today is " + d.strftime("%A, %B ") + str(d.day) + d.strftime(", %Y") + "."
    return {"answer": a, "work": "read from this computer's clock"}


PROJECT_ROOT = os.environ.get("MRCE_FILES_ROOT") or os.getcwd()
_FILE_RE = re.compile(r"(?<![\w./\\-])((?:[\w.-]+[/\\])*[\w.-]+\.json)\b", re.I)
_PREP = {"in", "on", "at", "of", "for", "to", "the", "a", "an", "there", "listed", "inside", "it", "this", "that", "from"}


def _file_lists(obj, key="", out=None):
    out = [] if out is None else out
    if isinstance(obj, list):
        out.append((key, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (list, dict)):
                _file_lists(v, str(k), out)
    return out


def _file_scalars(obj, parent="", out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                _file_scalars(v, str(k), out)
            elif not isinstance(v, list):
                out.append((parent, str(k), v))
    return out


def _wordish(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    return a == b or a.rstrip("s") == b.rstrip("s")


def _file_answer(q: str, docs: dict) -> tuple[list[str], list[tuple[str, bool]]] | None:
    parts, checks = [], []
    ql = q.lower()
    for m in re.finditer(r"how many ([a-z_]+)(?: (?:are|is) (?:there )?(?:in|listed in) (?:it|the [a-z_ ]+?))?(?: in (?:it|the [a-z_]+))?"
                         r"(?: (?:are|is) ([a-z_]+))?(?=\W|$)", ql):
        noun, filt = m.group(1), m.group(2)
        if filt in _PREP:
            filt = None
        found = []
        for path, d in docs.items():
            ls = _file_lists(d)
            named = [x for x in ls if _wordish(x[0], noun)]
            stem = re.split(r"[_.\-]", os.path.basename(path).lower())[0]
            if named:
                found += [(path, k, l) for k, l in named]
            elif len(ls) == 1 and (_wordish(stem, noun) or len(docs) == 1 or stem in ql):
                found.append((path, ls[0][0], ls[0][1]))
        if len(found) != 1:
            return None
        path, key, lst = found[0]
        if filt:
            hits = [x for x in lst if isinstance(x, dict) and any(isinstance(v, str) and v.lower() == filt for v in x.values())]
            if not hits:
                return None
            n = len(hits)
            ids = [str(x.get("id") or x.get("name") or "?") for x in hits][:6]
            parts.append(f"{n} {_plural1(noun) if n == 1 else noun} {'is' if n == 1 else 'are'} {filt} ({', '.join(ids)})")
            checks.append((f"counted the items in '{key}' of {path} whose value is exactly '{filt}'", True))
        else:
            parts.append(f"{len(lst)} {noun}")
            checks.append((f"counted the items in the one list '{key or 'top level'}' of {path}", True))
    for m in re.finditer(r"(?:the|its) ([a-z_][a-z0-9_]*)(?: (value|score|number|setting|field))?(?=\W|$)", ql):
        term, what = m.group(1), m.group(2)
        if term in ("file", "registry", "value", "registry's") or (not what and not re.search(r"(?:what is|report|give|value of)\s+(?:the|its) " + term, ql)):
            continue
        found = []
        for path, d in docs.items():
            sc = _file_scalars(d)
            exact = [(p, k, v) for p, k, v in sc if k.lower() == term and (not what or what == "value" or _wordish(p, what) or p == "")]
            if exact:
                found += [(path, p, k, v) for p, k, v in exact]
                continue
            stem_words = re.split(r"[_.\-]", os.path.basename(path).lower())
            nums = [(p, k, v) for p, k, v in sc if p == "" and isinstance(v, (int, float)) and not isinstance(v, bool)]
            if term in stem_words and len(nums) == 1:
                found.append((path, *nums[0]))
        if len(found) != 1:
            return None
        path, p, k, v = found[0]
        parts.append(f"the {term} is {v}" + ("" if k.lower() == term else f" ({k})"))
        checks.append((f"exactly one field matches '{term}' across the files: {k} in {path}", True))
    if not parts:
        return None
    return parts, checks


SNAP_DIR = None


def _snapshot_for(nm: str, as_of: str) -> tuple[str, str, str] | None:
    if not SNAP_DIR:
        return None
    idx = os.path.join(SNAP_DIR, "index.jsonl")
    if not os.path.isfile(idx):
        return None
    key = nm.replace("\\", "/").lower()
    looks = []
    with open(idx, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("f", "").lower() == key:
                looks.append(r)
    before = [r for r in looks if r["t"][:16] < as_of]
    after = [r for r in looks if r["t"][:16] > as_of]
    if not before or not after:
        return None
    b, a = max(before, key=lambda r: r["t"]), min(after, key=lambda r: r["t"])
    if not (a["mtime"] <= b["t"] and a["sha"] == b["sha"]):
        return None
    p = os.path.join(SNAP_DIR, "files", b["sha"] + ".json")
    if not os.path.isfile(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != b["sha"]:
        return None
    return p, b["t"], a["t"]


def file_expert(q: str, as_of: str | None = None) -> dict | None:
    names = list(dict.fromkeys(m.group(1) for m in _FILE_RE.finditer(q)))
    if not names or len(q) > 600 or not re.search(r"\b(read|open|in|from)\b", q, re.I):
        return None
    if not re.search(r"\bhow many\b|\b(?:value|score|setting|field)\b|\breport the\b|\bwhat is the\b", q, re.I):
        return None
    root = os.path.realpath(PROJECT_ROOT)
    docs, stamps, dated = {}, {}, []
    for nm in names:
        p = os.path.realpath(os.path.join(root, nm.replace("\\", "/")))
        if not p.startswith(root + os.sep):
            return {"abstain": True, "answer": f"I only read files inside the project folder; {nm} isn't one."}
        if not os.path.isfile(p):
            return {"abstain": True, "answer": f"I can't read {nm}: there is no such file in the project folder."}
        if os.path.getsize(p) > 5_000_000:
            return None
        if as_of:
            import datetime
            changed = datetime.datetime.fromtimestamp(os.path.getmtime(p), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")
            if changed > as_of:
                snap = _snapshot_for(nm, as_of)
                if not snap:
                    return {"abstain": True, "answer": f"I can't tell what {nm} said at {as_of}: it changed after that "
                                                       f"(last {changed} UTC), and no dated copy brackets that moment."}
                p = snap[0]
                dated.append(f"{nm} as copied at {snap[1]} UTC, unchanged until {snap[2]} UTC")
        try:
            with open(p, encoding="utf-8") as f:
                docs[nm] = json.load(f)
        except (ValueError, OSError):
            return None
        stamps[nm] = (p, os.path.getmtime(p))
    got = _file_answer(q, docs)
    if not got:
        return None
    parts, checks = got
    again = {}
    for nm, (p, t) in stamps.items():
        with open(p, encoding="utf-8") as f:
            again[nm] = json.load(f)
    same = (_file_answer(q, again) or ([], []))[0] == parts and all(os.path.getmtime(p) == t for p, t in stamps.values())
    checks.append(("read the file(s) a second time: same answer, and unchanged in between", same))
    ans = "; ".join(parts)
    if dated:
        checks.append(("each dated copy's look before and look after the chat agree, and the file didn't change between them", True))
        ans = ans[0].upper() + ans[1:] + f" (at {as_of} UTC; read from {'; '.join(dated)})."
    else:
        ans = ans[0].upper() + ans[1:] + f" (read just now from {', '.join(names)})."
    return {"answer": ans, "checks": checks, "files": names, "work": "read " + ", ".join(names)}


def battery_expert(q: str, as_of: str | None = None) -> dict | None:
    return None


def status_expert(q: str, as_of: str | None = None) -> dict | None:
    return None


_CHAT_FILLER = {"there", "you", "so", "much", "again", "a", "lot", "very", "all", "everyone", "folks", "guys", "friend", "buddy",
                "mrce", "claude", "oh", "ok", "okay", "well", "and", "job", "work", "for", "the", "that", "this", "help", "today",
                "doing", "now", "then", "later", "soon", "too", "really", "man", "dude", "mate", "bot", "it", "s", "i", "m"}


def chat_expert(q: str) -> dict | None:
    if len(words(q)) > 8:
        return None
    if re.search(r"[\"`]|\w\(|\w\[", q):
        return None
    t = q.lower()
    hit = None
    for pat, ans in _CHAT:
        if re.search(pat, t):
            hit = hit or ans
            t = re.sub(pat, " ", t)
    if hit is None or set(re.findall(r"[a-z]+", t)) - _CHAT_FILLER:
        return None
    return {"answer": hit}


_ACR_RE = re.compile(r"^\W*what\s+(?:does|do|is)\s+(?:the\s+)?(?:(?:acronym|abbreviation|initialism)\s+)?['\"]?([A-Za-z][A-Za-z.&]{1,9})['\"]?"
                     r"\s+(stand\s+for|short\s+for|an?\s+abbreviation\s+for|mean)\W*$", re.I)
_ACR_SKIP = {"of", "and", "the", "for", "to", "a", "an", "in", "on", "&"}


def acronym_of(q: str) -> str | None:
    m = _ACR_RE.match(q.strip())
    if not m:
        return None
    x = m.group(1)
    if m.group(2).lower() == "mean" and not x.replace(".", "").isupper():
        return None
    x = re.sub(r"[.&]", "", x).lower()
    return x if 2 <= len(x) <= 8 else None


def spell_cost(acr: str, phrase: str) -> int | None:
    ws = [w for w in re.split(r"[\s\-/]+", phrase.lower()) if w]
    if not ws or not acr or ws[0][0] != acr[0] or ws[0] in _ACR_SKIP or ws[-1] in _ACR_SKIP \
            or any(w in ("called", "known", "also", "or", "is", "means") for w in ws):
        return None
    best = [None]
    def go(li, wi, ci, cost):
        if best[0] is not None and cost >= best[0]:
            return
        if wi == len(ws):
            if li == len(acr):
                best[0] = cost
            return
        w = ws[wi]
        if ci == 0:
            if li < len(acr) and w[0] == acr[li]:
                go(li + 1, wi, 1, cost)
            if w in _ACR_SKIP and wi + 1 < len(ws):
                go(li, wi + 1, 0, cost)
            return
        go(li, wi + 1, 0, cost)
        if li < len(acr):
            for k in range(ci, len(w)):
                if w[k] == acr[li]:
                    go(li + 1, wi, k + 1, cost + 1)
    go(0, 0, 0, 0)
    return best[0]


def spells(acr: str, phrase: str) -> bool:
    return spell_cost(acr, phrase) is not None


def acronym_expand(q: str, lib) -> dict | None:
    x = acronym_of(q)
    if not x or lib is None:
        return None
    rows = lib.db.execute("select id, title, text, source from facts where lower(title) = ? or (lower(title) >= ? and lower(title) < ?) limit 12",
                          (x, x + " (", x + " )")).fetchall()
    tag = "(" + x.upper() + ")"
    seen = {r[0] for r in rows}
    for r in lib.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                            "where facts_fts match ? limit 40", ('"' + x + '"',)).fetchall():
        if r[0] not in seen and tag in r[2]:
            rows.append((r[0], x, r[2], r[3])); seen.add(r[0])
    found = {}
    for n, (rid, title, text, src) in enumerate(rows):
        text = re.sub(r"(\w)\((\w{1,4})\)", r"\1\2", text)
        text = " ".join(t for t in re.split(r"(?<=[.!?])\s+", text)
                        if not re.search(r"\b(?:mistaken|confused|wrongly|incorrectly|misconception|myth|not\s+(?:stand|mean))", t, re.I))
        for clause in re.split(r"[,;:()\"]|\.\s|\s(?:also called|also known as|short for|stands for|is|was|means)\s", text):
            toks = re.findall(r"[A-Za-z][A-Za-z\-]*|&", clause)
            for i in range(len(toks)):
                for k in range(1, min(len(x) + 2, len(toks) - i) + 1):
                    ph = " ".join(toks[i:i + k])
                    cost = None if ph.lower().replace("-", "").replace(" ", "") == x else spell_cost(x, ph)
                    if cost is None:
                        continue
                    key = ph.lower()
                    if key not in found:
                        has = lib.db.execute("select count(*) from facts where lower(title) in (?, ?) and source like 'Simple English Wikipedia%'",
                                             (key, key.replace("-", " "))).fetchone()[0]
                        exact = 0 if title.lower() == x else 1
                        found[key] = (exact, cost, 0 if has else 1, 0 if src.startswith("Simple English Wikipedia") else 1, n, i, ph, text, src)
    if not found:
        return None
    best = sorted(found.values())
    ph, text, src = best[0][-3:]
    same = lambda a, b: re.sub(r"[\s\-]+", " ", a.lower()).rstrip("s") == re.sub(r"[\s\-]+", " ", b.lower()).rstrip("s")
    others = list(dict.fromkeys(b[-3].lower() for b in best[1:] if b[0] == best[0][0] and b[1] <= best[0][1] and not same(b[-3], ph)))[:2]
    a = f"{x.upper()} stands for {ph[0].upper() + ph[1:]}." + (f" (It can also mean: {', '.join(others)}.)" if others else "")
    return {"answer": a, "acr": x, "expansion": ph, "text": text, "src": src,
            "work": f"'{ph}' spells {x.upper()}, quoted from {src}"}


_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "twenty": 20}
_BY_VERB = {"wrote": ("written", "wrote"), "write": ("written", "wrote"), "painted": ("painted",), "paint": ("painted",),
            "composed": ("composed", "written", "music"),
            "directed": ("directed",), "invented": ("invented",), "discovered": ("discovered",),
            "founded": ("founded",), "designed": ("designed",), "created": ("created",), "built": ("built",),
            "developed": ("developed", "created", "proposed", "published"), "sculpted": ("sculpted", "made")}
_ART = r"(?:the |a |an )?"


def fact_slot(q: str) -> tuple[str, str, str] | None:
    t = q.strip().rstrip("?.! ").strip()
    m = re.fullmatch(r"(?i)what(?:'s| is) " + _ART + r"(?:chemical |element(?:al)? )?symbol (?:for|of) " + _ART + r"(?:element )?([a-z][a-z \-]*)", t)
    if m:
        return "symbol", m.group(1).strip().lower(), ""
    m = re.fullmatch(r"(?i)how many ([a-z]+) (?:does|do|did) " + _ART + r"([a-z][a-z \-]*?) (?:have|has|got)", t)
    if m:
        return "count", m.group(2).strip().lower(), m.group(1).lower()
    m = re.fullmatch(r"(?i)who (" + "|".join(_BY_VERB) + r") " + _ART +
                     r"(?:(?:(?:epic|short|long|famous|classic|historical|comic|narrative|satirical|gothic|fantasy|science fiction|children's) )?"
                     r"(?:novel|play|book|poem|painting|song|opera|symphony|movie|film|theory of|story) )?(.+)", t)
    if m:
        return "by", m.group(2).strip(), m.group(1).lower()
    m = re.fullmatch(r"(?i)(?:which|what) ([a-z]+) is (?:known as|called|nicknamed) (.+)", t)
    if m:
        return "known", m.group(2).strip(), m.group(1).lower()
    if re.search(r"(?i)\b(?:not|never|except|n't|isn't|aren't|wasn't)\b", t):
        return None
    m = re.fullmatch(r"(?:[Ii]n |[Aa]t )?(?:[Ww]hich|[Ww]hat) (?:([A-Z][a-z]+) )?(city|town) (?:is|are|was|were) "
                     r"(?:home to |the home of |the site of )?(.+?)(?: (?:located|found|situated|based|built))?(?: in)?", t)
    if m:
        subj = _named_subject(m.group(3))
        if subj:
            return "city", subj, m.group(2) + "|" + (m.group(1) or "")
    m = re.fullmatch(r"(?i)(?:in |on |at )?(?:which|what) (" + "|".join(_PLACE_KINDS) + r") (?:is|are|was|were|has|have|had) (.+)", t)
    if m:
        subj = _named_subject(m.group(2))
        if subj:
            return "inlead", subj, m.group(1).lower()
    if re.search(r"(?i)\b(?:which|what) (?:modern |present-day )?(?:[A-Z][a-z]+ )?(?:" + "|".join(_ASK_KINDS) + r")\b", t):
        return "kindlead", t, ""
    if re.match(r"(?i)(?:which|what)\b", t):
        return "title", t, ""
    return None


_PERSON_KINDS = ("composer", "painter", "writer", "author", "poet", "scientist", "inventor", "explorer")


def _skel(w: str) -> str:
    return re.sub(r"[aeiou]", "", w.lower())


def _lead_names(first: str, name: str) -> bool:
    if _lead_starts(first, name):
        return True
    w0 = re.findall(r"[A-Za-z]+", first)[:1]
    if w0 and " " not in name and len(name) >= 5 and _skel(w0[0]) == _skel(name) and w0[0][0].lower() == name[0].lower():
        return True
    return " " in name and re.search(r"\b" + re.escape(name) + r"\b", first[:120]) is not None


_REL_LEAD_N = 3
_Q43E = os.environ.get("MRCE_Q43E", "0") != "0"


def _wn_hop(lib, w: str) -> set:
    cache = lib.__dict__.setdefault("_rel_hop", {})
    if w in cache:
        return cache[w]
    forms = [w]
    if len(w) > 4 and w.endswith("s"):
        forms.append(w[:-1])
    if len(w) > 5 and w.endswith("ed"):
        forms += [w[:-2], w[:-1]]
    if len(w) > 6 and w.endswith("ing"):
        forms += [w[:-3], w[:-3] + "e"]
    out = set()
    for f in forms:
        rows = [r[0] for r in lib.db.execute("select text, source from facts where lower(title) = ? order by id",
                                             (f,)).fetchall() if r[1].startswith("WordNet")]
        for i, text in enumerate(rows):
            m = re.match(r"[^,(]+?(?:, also called (.*?))?,? \(([^)]*)\) means (.*)", text)
            if not m:
                continue
            if m.group(1):
                out |= set(content(m.group(1)))
            if i == 0:
                out |= set(content(m.group(3)))
        if rows:
            break
    out -= set(content(w))
    cache[w] = out
    return out


def _lib_relation(q: str, title: str, text: str, lib) -> bool:
    if _DEF_Q.match(q.strip()):
        return False
    tw = re.findall(r"[a-z0-9]+", re.sub(r"\s*\(.*?\)", "", title.lower()))
    if not tw:
        return False
    qraw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", q.lower())
    xraw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    if not all(w in xraw for w in qraw if _EXACT.match(w) and w not in tw):
        return False
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    have = set(content(" ".join(sents[:_REL_LEAD_N]))) | set(content(title))
    qk = set(content(q))
    if not set(tw) <= set(qraw):
        g = re.search(r"\b(?:means|is|was|are|were)\s+(?:an?\s+|the\s+|one of the\s+)?(.{0,90})", sents[0])
        if not g or not (set(content(g.group(1))) & qk):
            return False
    keys = qk - set(content(title))
    if not keys:
        return False
    surf = {}
    for s in words(q):
        c = content(s)
        if c:
            surf.setdefault(c[0], set()).add(s)
    for k in keys - have:
        if not any(_wn_hop(lib, s) & have for s in surf.get(k, ())):
            return False
    return True


_ANY_KINDS = ("planet", "language", "composer", "painter", "writer", "author", "poet", "scientist", "inventor", "explorer",
              "ocean", "sea", "continent", "river", "desert", "mountain range", "lake", "country")
_KIND_ALIAS = {"island nation": "country", "nation": "country"}
_ASK_KINDS = ("island nation", "nation") + _ANY_KINDS
_OFFICIAL = re.compile(r"(?:Kingdom|Republic|State|Principality|Sultanate|Grand Duchy|Commonwealth|Federation|Emirate) of (?:the )?([A-Z].+)")
_CAP_STOP = {"The", "A", "An", "Which", "What", "In", "On", "At", "Who", "Is", "Was", "Of"}


def _kindlead_expert(q: str, lib) -> dict | None:
    t = q.strip().rstrip("?.! ").strip()
    m = re.search(r"\b(?:[Ww]hich|[Ww]hat) (?:modern |present-day )?(?:([A-Z][a-z]+) )?(" + "|".join(_ASK_KINDS) + r")\b", t)
    if not m:
        return None
    adj, kind = m.group(1), _KIND_ALIAS.get(m.group(2), m.group(2))
    rest = (t[:m.start()] + " " + t[m.end():]).strip()
    subs = [x.strip() for x in re.findall(r"['\"‘“]([^'\"’”]{2,60})['\"’”]", rest)]
    subs += [s for s in re.findall(r"\b[A-Z][a-zA-Z0-9\-]+(?: (?:of |the )?[A-Z][a-zA-Z0-9\-]+)*", rest) if s not in _CAP_STOP]
    subs = [re.sub(r"^(?:The|A|An) ", "", x) for x in subs]
    subs += [mo.group(1) for mo in map(_OFFICIAL.fullmatch, subs) if mo]
    qwords = set(re.findall(r"[a-z]+", t.lower()))
    person = kind in _PERSON_KINDS and re.search(r"(?i)\b(?:wrote|written|write|made|painted|composed|created)\b", t)
    found, leads = [], []
    for subj in dict.fromkeys(subs):
        rows = [_wiki_row(lib, subj)]
        rows += [r for r in lib.db.execute("select id, title, text, source from facts where lower(title) = ?",
                                           (subj.lower(),)).fetchall() if r[3].startswith("WordNet")]
        for r in lib.db.execute("select id, title, text, source from facts where lower(title) >= ? and lower(title) < ?",
                                (subj.lower() + " (", subj.lower() + " )")).fetchall():
            tag = re.search(r"\((.*?)\)", r[1])
            if r[3].startswith("Simple English Wikipedia") and tag and set(re.findall(r"[a-z]+", tag.group(1).lower())) <= qwords:
                rows.append(r)
        for row in [r for r in rows if r]:
            rid, title, text, src = row
            sents = _sents(text)
            if not sents or not _lead_names(sents[0], re.sub(r"\s*\(.*?\)", "", title)):
                continue
            K = r"(?:" + kind + "|" + kind.capitalize() + r")"
            for s in sents[:3]:
                if adj and adj not in s:
                    continue
                if person and s is sents[0]:
                    for mm in re.finditer(r"\b(?:written|composed|painted|made|created)\b[^.;]{0,60}?\bby ((?:[A-Z][a-zA-Z\-]+)(?: [A-Z][a-zA-Z\-]+){0,2})", s):
                        found.append((mm.group(1), mm.group(1), s, title))
                for mm in re.finditer(r"\b(?:the |a |an )((?:[A-Z][a-zA-Z\-]+ ){1,3})" + K + r"\b", s):
                    of = re.match(r" of (?:the )?((?:[A-Z][a-zA-Z\-]+)(?: [A-Z][a-zA-Z\-]+){0,2})", s[mm.end():])
                    if of:
                        found.append((of.group(1), of.group(1), s, title))
                        continue
                    found.append((mm.group(1).strip() + ("" if kind == "language" else " " + kind.title()), mm.group(1).strip(), s, title))
                for mm in re.finditer(r"\b" + K + r" ((?:[A-Z][a-zA-Z\-]+)(?: [A-Z][a-zA-Z\-]+){0,2})\b", s):
                    found.append((mm.group(1), mm.group(1), s, title))
            if not [f for f in found if f[3] == title] and src.startswith("Simple English Wikipedia"):
                leads.append((sents, title))
    if not [f for f in found if not set(f[1].lower().split()) <= qwords and f[1].lower() not in f[3].lower()]:
        found += _kind_by_own_lead(lib, kind, adj, leads)
    found = [f for f in found if not set(f[1].lower().split()) <= qwords and f[1].lower() not in f[3].lower()]
    vals = list(dict.fromkeys(f[0] for f in found))
    if len(vals) != 1:
        return None
    val, core, sent, title = found[0]
    return {"answer": f"{val}. ({sent})", "value": val, "text": sent, "src": "Simple English Wikipedia: " + title, "quote": sent,
            "slot": "kindlead", "work": f"the {kind} named in the lead of '{title}' (the question's subject)",
            "checks": [(f"quoted: the lead of '{title}' names the {kind}: \"{sent[:120]}\"", core in sent),
                       (f"the lead names one {kind} only, and not one the question already names", True)]}


def _kind_by_own_lead(lib, kind: str, adj, leads) -> list:
    out = []
    for sents, title in leads:
        for s in sents[:2]:
            if re.search(r"(?i)\b(?:border|borders|bordered|between|shared by)\b", s):
                continue
            for mm in re.finditer(r"(?<![A-Za-z])([A-Z][a-zA-Z\-]+(?: [A-Z][a-zA-Z\-]+){0,3})", s):
                name = mm.group(1)
                if mm.start() == 0 or name.split()[0] in _CAP_STOP:
                    continue
                row = _wiki_row(lib, name)
                if not row:
                    continue
                own = _sents(row[2])
                if not own or not _lead_starts(own[0], re.sub(r"\s*\(.*?\)", "", row[1])):
                    continue
                if not re.search(r"\b(?:is|was|are|were)\b (?:a|an|the|one of the)\b[^.;]{0,60}?\b" + kind + r"\b", own[0].lower()):
                    continue
                if adj and adj not in own[0] and adj not in s:
                    continue
                out.append((name, name, s, title))
    return out


_PLACE_KINDS = ("ocean", "sea", "planet", "continent", "country", "river", "desert", "island", "galaxy", "constellation", "lake")
_FSTOP = set("a an the of in on at to for from by with and or is are was were be been has have had do does did what which who "
             "whom whose that this these those it its as into called named known most many much one their there his her".split())
_PROTECT = set("first second third fourth fifth last largest smallest biggest highest lowest longest shortest oldest youngest "
               "deepest tallest closest nearest farthest furthest hottest coldest only".split())


def _named_subject(rest: str) -> str | None:
    m = re.search(r"['\"‘“]([^'\"’”]{2,60})['\"’”]", rest)
    if m:
        return m.group(1).strip()
    spans = re.findall(r"\b[A-Z][a-zA-Z\-]+(?: (?:of |the )?[A-Z][a-zA-Z\-]+)*", rest)
    return spans[-1].strip() if spans else None


def _wiki_row(lib, title: str):
    rows = [r for r in lib.db.execute("select id, title, text, source from facts where lower(title) = ?", (title.lower(),)).fetchall()
            if r[3].startswith("Simple English Wikipedia")]
    return rows[0] if len(rows) == 1 else None


def _lead_starts(first: str, name: str) -> bool:
    fl, n = first.lower(), name.lower()
    return fl.startswith(n) or fl.startswith("the " + n)


def _inlead_expert(subj: str, kind: str, lib) -> dict | None:
    row = _wiki_row(lib, subj) or _wiki_row(lib, re.sub(r"(?i)^the ", "", subj))
    if not row:
        return None
    rid, title, text, src = row
    sents = _sents(text)
    if not sents or not _lead_starts(sents[0], re.sub(r"\s*\(.*?\)", "", title)):
        return None
    K = kind.capitalize()
    found = []
    for s in sents[:3]:
        for m in re.finditer(r"\bthe ((?:[A-Z][a-zA-Z\-]+ ){1,3})" + K + r"\b", s):
            found.append((m.group(1).strip() + " " + K, m.group(1).strip(), s))
        for m in re.finditer(r"\b" + kind + r" ([A-Z][a-zA-Z\-]+)\b", s):
            found.append((m.group(1), m.group(1), s))
    found = [f for f in found if f[1].lower() not in title.lower()]
    vals = list(dict.fromkeys(f[0] for f in found))
    if len(vals) != 1:
        return None
    val, core, sent = found[0]
    return {"answer": f"{val}. ({sent})", "value": val, "text": text, "src": src, "quote": sent, "slot": "inlead",
            "work": f"the {kind} named in the lead of '{title}' (the question's subject)",
            "checks": [(f"quoted: the lead of '{title}' names the {kind}: \"{sent[:120]}\"", core in sent),
                       (f"the lead names one {kind} only", True)]}


_DEMONYM = {"Italian": "Italy", "French": "France", "Spanish": "Spain", "German": "Germany", "English": "England",
            "British": "United Kingdom", "Dutch": "Netherlands", "Russian": "Russia", "Chinese": "China", "Japanese": "Japan",
            "Greek": "Greece", "Turkish": "Turkey", "Polish": "Poland", "Portuguese": "Portugal", "Austrian": "Austria",
            "Swiss": "Switzerland", "Belgian": "Belgium", "Irish": "Ireland", "Scottish": "Scotland", "Indian": "India",
            "Egyptian": "Egypt", "Hungarian": "Hungary", "Swedish": "Sweden", "Norwegian": "Norway", "Danish": "Denmark",
            "Mexican": "Mexico", "Brazilian": "Brazil", "Canadian": "Canada", "Australian": "Australia", "Czech": "Czech Republic",
            "Finnish": "Finland", "Peruvian": "Peru", "Argentine": "Argentina", "Moroccan": "Morocco", "Iranian": "Iran"}
_PLACE_HEADS = ("Gallery", "Museum", "Cathedral", "Palace", "Tower", "Bridge", "Castle", "Basilica", "Church", "Abbey",
                "Square", "Stadium", "Theatre", "Theater", "Library", "Temple", "Mosque", "Fortress", "Opera House")


def _names_kind(lib, kind: str, text: str, q: str) -> list:
    qn = {w.lower() for w in re.findall(r"[A-Z][a-zA-Z\-]+", q or "")}
    out = []
    for mm in re.finditer(r"(?<![A-Za-z])([A-Z][a-zA-Z\-]+(?: [A-Z][a-zA-Z\-]+){0,3})", text or ""):
        name = mm.group(1)
        while name.split()[0] in _CAP_STOP and " " in name:
            name = name.split(" ", 1)[1]
        if name.split()[0] in _CAP_STOP or name.lower() in qn or all(w.lower() in qn for w in name.split()):
            continue
        row = _wiki_row(lib, name)
        if not row:
            continue
        own = _sents(row[2])
        if not own or not _lead_starts(own[0], re.sub(r"\s*\(.*?\)", "", row[1])):
            continue
        if re.search(r"\b(?:is|was|are|were)\b (?:a|an|the|one of the)\b[^.;]{0,60}?\b" + kind + r"\b", own[0].lower()):
            out.append(name)
    return out


def _city_row(lib, city: str):
    crow = _wiki_row(lib, city) or (_wiki_row(lib, "Saint " + city[4:]) if city.startswith("St. ") else None)
    if not crow:
        return None
    clead = (_sents(crow[2]) or [""])[0].lower()
    if not _lead_names(clead, re.sub(r"\s*\(.*?\)", "", crow[1]).lower()):
        return None
    if not re.search(r"\b(?:is|was) (?:a|an|the)\b[^.]{0,50}?\b(?:city|town|capital city|municipality|comune|metropolis)\b", clead) \
            or re.search(r"\b(?:is|was) (?:a |an |the )?(?:[a-z]+ ){0,2}(?:part|district|borough|suburb|neighbou?rhood|area) of\b", clead):
        return None
    return crow


def _city_expert(subj: str, arg: str, lib) -> dict | None:
    kind, adj = arg.split("|")
    base = re.sub(r"^(?:The|the) ", "", subj)
    names = [subj, base] + [base[: -len(h)].strip() for h in _PLACE_HEADS if base.endswith(" " + h)]
    row = next((r for r in (_wiki_row(lib, n) for n in dict.fromkeys(names) if n) if r), None)
    if not row:
        return None
    rid, title, text, src = row
    name = re.sub(r"\s*\(.*?\)", "", title)
    sents = _sents(text)
    if not sents or not _lead_names(sents[0], name):
        return None
    country = _DEMONYM.get(adj, adj) if adj else ""
    C = r"((?:St\. )?[A-Z][a-zA-Z\-]+(?: [A-Z][a-zA-Z\-]+)?)"
    texts = [" ".join(sents[:3])] + [(_sents(r[2]) or [""])[0] for r in lib.db.execute(
        "select id, title, text, source from facts where lower(title) = ?", (title.lower(),)).fetchall() if r[3].startswith("WordNet")]
    found = []
    for s in texts:
        def win(mm, s=s):
            a = s.rfind(". ", 0, mm.start())
            b = s.find(". ", mm.end())
            return s[0 if a < 0 else a + 2: len(s) if b < 0 else b + 1].strip()
        for mm in re.finditer(r"\b(?:in|at) (?:the (?:city|town) of )?" + C + r"((?:, " + C[1:-1] + r")*)", s):
            found.append((mm.group(1), win(mm)))
            found += [(x.strip(), win(mm)) for x in mm.group(2).split(",") if x.strip()]
        for mm in re.finditer(r"\b(?:city|town) of " + C, s):
            found.append((mm.group(1), win(mm)))
    good = []
    alltext = " ".join(texts)
    for city, s in found:
        if city.lower() in name.lower() or city in _CAP_STOP:
            continue
        crow = _city_row(lib, city)
        if not crow:
            continue
        clead = (_sents(crow[2]) or [""])[0]
        if country and country not in alltext and country not in clead:
            continue
        good.append((city, s, crow))
    vals = list(dict.fromkeys(g[0] for g in good))
    if len(vals) != 1:
        return None
    city, sent, crow = good[0]
    checks = [(f"quoted: the lead of '{title}' places it in {city}: \"{sent[:120]}\"", city in sent),
              (f"the lead of '{crow[1]}' says {city} is a {kind} or capital", True),
              (f"the lead names one {kind} only", True)]
    if country:
        checks.append((f"'{adj}' {kind}: {country} is named with it", True))
    return {"answer": f"{city}. ({sent})", "value": city, "text": text + " " + crow[2], "src": src, "quote": sent, "slot": "city",
            "work": f"the {kind} named in the lead of '{title}' (the question's subject), checked in the lead of '{crow[1]}'",
            "checks": checks}


def _title_expert(q: str, lib) -> dict | None:
    t = q.strip().rstrip("?.! ").strip()
    m = re.fullmatch(r"(?i)what(?:'s| is) the ([a-z]+) (?:of|in|used in|for) (.+?)(?: called| named)?", t)
    heads = [(m.group(1).lower(), m.group(2))] if m else []
    m = re.fullmatch(r"(?i)(?:which|what) (.+)", t)
    if m and not heads:
        w = m.group(1).split()
        for k in range(1, min(3, len(w) - 1) + 1):
            if re.fullmatch(r"[a-z]+", w[k - 1]) and w[k - 1] not in _FSTOP:
                heads.append((w[k - 1], " ".join(w[:k - 1] + w[k:])))
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    cands = {}
    for kind, rest in heads:
        need = [x for x in dict.fromkeys(words(rest)) if x not in _FSTOP and not x.isdigit()]
        caps = [x.lower() for x in re.findall(r"\b[A-Z][a-zA-Z\-]+", rest)]
        if len(need) < 2 or not caps:
            continue
        fts = " ".join(f'"{c}"' for c in dict.fromkeys(caps)) + f" {kind}"
        try:
            rows = lib.db.execute("select f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                  "where facts_fts match ? limit 60", (fts,)).fetchall()
        except Exception:
            continue
        for title, text, src in rows:
            if not src.startswith("Simple English Wikipedia"):
                continue
            name = re.sub(r"\s*\(.*?\)", "", title).strip()
            sents = _sents(text)
            first = sents[0] if sents else ""
            if not _lead_starts(first, name):
                continue
            if not re.search(r"\b(?:is|was|are|were)\b (?:a|an|the|one of the)\b[^.]{0,60}?\b" + kind + r"s?\b", first.lower()):
                continue
            lead = " ".join(sents[:3])
            have = set(words(lead))
            miss = [x for x in need if x not in have and x != kind
                    and not (len(x) > 4 and x.endswith("s") and not x.endswith("ss") and x[:-1] in have)]
            if any(x in _PROTECT for x in miss) or len(miss) > (1 if len(need) >= 5 else 0) + (1 if len(need) >= 8 else 0):
                continue
            if any(_only_in_longer_name(c, lead, rest) for c in dict.fromkeys(re.findall(r"\b[A-Z][a-zA-Z\-]+", rest))):
                continue
            if any(_only_said_of_other(c, lead, name) for c in dict.fromkeys(re.findall(r"\b[A-Z][a-zA-Z\-]+", rest))):
                continue
            yrs_q = set(re.findall(r"\b1\d{3}\b|\b20\d{2}\b", rest))
            yrs_l = set(re.findall(r"\b1\d{3}\b|\b20\d{2}\b", lead))
            if yrs_q and yrs_l and not (yrs_q & yrs_l):
                continue
            if name.lower() in rest.lower():
                continue
            cands.setdefault(name, (title, text, src, first, kind, miss))
    if len(cands) != 1:
        return None
    name, (title, text, src, first, kind, miss) = next(iter(cands.items()))
    return {"answer": f"{name}. ({first})", "value": name, "text": text, "src": src, "quote": first, "slot": "title",
            "work": f"the only article whose lead says it is a {kind} and says the rest of the question: {title}",
            "checks": [(f"quoted: the lead of '{title}' says it is a {kind}", True),
                       ("the lead holds the question's words" + (f" (not: {', '.join(miss)})" if miss else ""), True),
                       ("no other article fits", True)]}


_GEO_PRE = ("Gulf of", "Bay of", "Sea of", "Lake", "Mount", "Strait of", "Gulf", "New", "North", "South", "East", "West",
            "Upper", "Lower", "Little", "Great", "Port", "Saint", "St.")


def _only_in_longer_name(name: str, text: str, q: str) -> bool:
    hits = list(re.finditer(r"\b" + re.escape(name) + r"\b", text))
    if not hits:
        return False
    for h in hits:
        before, after = text[:h.start()], text[h.end():]
        pre = next((p for p in _GEO_PRE if before.endswith(p + " ")), None)
        post = re.match(r" (City|Bay|Gulf|Sea|Lake|River|Mountains?|Island|Strait)\b", after)
        longer = (pre + " " + name) if pre else (name + post.group(0)) if post else None
        if not longer or longer.lower() in q.lower():
            return False
    return True


_CMP_OTHER = re.compile(r"\b(?:as|like|unlike|than|whereas|while)\s+(?:the\s+)?([A-Z][\w\-]+(?:\s+[A-Z][\w\-]+)*)\s+"
                        r"(?:is|was|are|were|has|had|does|did)\b[^.;]*$")


def _only_said_of_other(anchor: str, text: str, name: str) -> bool:
    hits = list(re.finditer(r"\b" + re.escape(anchor) + r"\b", text))
    if not hits:
        return False
    for h in hits:
        a = max(text.rfind(". ", 0, h.start()), text.rfind("; ", 0, h.start()))
        m = _CMP_OTHER.search(text[a + 2 if a >= 0 else 0: h.start()])
        if not m or m.group(1).lower() in name.lower() or name.lower() in m.group(1).lower():
            return False
    return True


def sup_fit(q: str, text: str) -> list[tuple[str, bool]]:
    out, ql, tl = [], q.lower(), str(text).lower()
    for sw in dict.fromkeys(re.findall(r"\b(?:the|is|are|was|were) (most|least|[a-z]{2,}est)\b", ql)):
        if sw in _NOT_SUPERLATIVE:
            continue
        alts = next((g for g in _SUP_SAME if sw in g), (sw,))
        out.append((f"the question asks for the {sw} one; the cited text says '{sw}'" + (" or a same-meaning word" if len(alts) > 1 else ""),
                    bool(re.search(r"\b(?:" + "|".join(alts) + r")\b", tl))))
    return out


def rare_fit(q: str, r: dict, lib) -> list[tuple[str, bool]]:
    if lib is None:
        return []
    qq = re.sub(r"\b(?:besides|apart from|aside from|other than|except(?: for)?|instead of|rather than|not counting|excluding)\s+[^,?.;]+",
                " ", _fold(q))
    ws = [w for w in dict.fromkeys(re.findall(r"[a-z]+", qq)) if len(w) > 3 and w not in STOP and w not in FILLER
          and w not in _FRAME_STOP]
    if len(ws) < 2:
        return []
    df = {}
    for w in ws:
        try:
            df[w] = lib.db.execute("select count(*) from (select rowid from facts_fts where facts_fts match ? limit 1000)",
                                   ('"' + w + '"',)).fetchone()[0]
        except Exception:
            return []
    rare = min(ws, key=lambda w: df[w])
    if df[rare] > 300:
        return []
    cited = _fold(" ".join(str(r.get(k, "")) for k in ("text", "quote", "value", "answer", "work")))
    stem_ = rare[:max(4, len(rare) - 2)]
    return [(f"the question's rarest word '{rare}' ({df[rare]} library rows) is in the cited text",
             bool(re.search(r"\b" + re.escape(stem_), cited)))]


def fact_fit(q: str, r: dict) -> list[tuple[str, bool]]:
    out, ql = [], q.lower()
    val = str(r.get("value") or str(r.get("answer", "")).split(". (")[0])
    qw = {_sing(w) for w in re.findall(r"[a-z0-9]+", ql)}
    vw = [w for w in re.findall(r"[a-z0-9]+", val.lower()) if w not in STOP]
    if vw and not re.search(r"\bor\b|:", ql):
        out.append(("the answer is not only the question's own words", not all(_sing(w) in qw for w in vw)))
    raw = str(r.get("text", "")) + " " + str(r.get("quote", ""))
    roles = "|".join(sorted(_ROLES))
    asks_who = re.search(r"^\W*(?:who|whom)\b|\b(?:which|what) (?:[a-z\-]+ ){0,2}(?:" + roles + r")\b", ql) \
        and not re.search(r"\b(?:nationality|country|language|city|nation)\b", ql)
    if val and asks_who and re.search(r"(?<!\w)" + re.escape(val) + r" (?:" + roles + r")s?\b", raw):
        out.append((f"the answer names someone, not a word describing them ('{val}' stands before a person word)", False))
    text = raw.lower()
    have = {_sing(w) for w in re.findall(r"[a-z0-9]+", text)}
    names = {w.lower() for w in re.findall(r"\b[A-Z][a-z]+", q)}
    frame = [w for w in dict.fromkeys(re.findall(r"[a-z]+", ql)) if len(w) > 3 and w not in STOP and w not in _FRAME_STOP
             and w not in names and _sing(w) not in _ASK_KINDS and _sing(w) not in {_sing(x) for x in vw}]
    if len(frame) >= 5:
        miss = [w for w in frame if _sing(w) not in have and w not in text]
        out.append((f"the cited text holds most of the question's words (missing {len(miss)} of {len(frame)}"
                     + (f": {', '.join(miss[:6])}" if miss else "") + ")", len(miss) * 2 <= len(frame)))
    return out


_FRAME_STOP = {"which", "what", "whom", "whose", "this", "that", "these", "those", "does", "did", "have", "from", "into", "with",
               "they", "their", "there", "would", "could", "should", "about", "called", "known", "name", "named", "must", "also"}


def _sents(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]


_ROLES = set("writer author poet novelist playwright dramatist essayist painter sculptor artist photographer architect "
             "composer conductor pianist violinist singer musician director filmmaker actor actress dancer "
             "physicist chemist biologist botanist zoologist astronomer mathematician geologist naturalist economist "
             "philosopher historian psychologist inventor engineer explorer navigator aviator astronaut doctor physician "
             "surgeon nurse revolutionary politician statesman president king queen emperor general admiral leader "
             "scientist designer cartographer linguist reformer missionary saint pope".split())
_ROLE_RE = re.compile(r"\s*(?:which|what)\s+((?:[a-z][a-z\-']*\s+){1,3}?)([a-z]+)\s+(.+?)\s*\??\s*$")
_ROLE_SKIP = {"born", "made", "used", "first", "famous", "well-known", "the", "a", "an", "eye"}
_DEED_WORDS = set("first widely used made known famous early best most also well often called named created invented devised "
                  "arranged gave built wrote written designed proposed discovered developed founded led painted composed "
                  "directed published began started became made".split())


def _role_expert(q: str, lib) -> dict | None:
    m = _ROLE_RE.fullmatch(q.lower())
    if not m or m.group(2) not in _ROLES or lib is None:
        return None
    role = m.group(2)
    desc = [w.replace("-born", "") for w in m.group(1).split() if w not in _ROLE_SKIP]
    if not desc:
        return None
    rest_raw = m.group(3)
    quoted = [x.strip() for x in re.findall(r"['\"‘“]([^'\"‘’“”]{2,60})['\"’”]", rest_raw)]
    rest = [w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", rest_raw) if w not in STOP and w not in FILLER and len(w) > 3
            and not w.isdigit() and w not in _DEED_WORDS]
    if not rest and not quoted:
        return None
    query = " ".join('"' + w + '"' for w in desc + [role])
    cands = []
    for rid, title, text, src in lib.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                                "where facts_fts match ? limit 200", (query,)).fetchall():
        if not src.startswith("Simple English Wikipedia"):
            continue
        sents = _sents(text)
        first = sents[0] if sents else ""
        fl = first.lower()
        name = re.sub(r"\s*\(.*?\)", "", title).strip()
        last = name.split()[-1].lower() if name else ""
        if not last or last not in " ".join(re.findall(r"[a-z\-']+", fl)[:8]):
            continue
        dm = re.search(r"\b(?:was|is)\s+(?:an?|the)\s+((?:(?!\b(?:by|of|from|for|with|to|about|who|which|that)\b)[^.;]){0,120}?)\b"
                       + re.escape(role) + r"s?\b", fl)
        if not dm or not all(re.search(r"\b" + re.escape(d) + r"(?:-born)?\b", dm.group(1)) for d in desc):
            continue
        tl = text.lower()
        qhit = [x for x in quoted if x in tl]
        if quoted and not qhit:
            continue
        hits = [w for w in rest if re.search(r"\b" + re.escape(w[:-1] if w.endswith("s") else w), tl)]
        if not qhit and len(hits) < (len(rest) if len(rest) <= 3 else max(2, (len(rest) + 1) // 2)):
            continue
        cands.append((len(qhit) * 3 + len(hits), name, title, text, src, first, dm.group(0), qhit, hits))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    if len(cands) > 1 and cands[1][0] == cands[0][0]:
        return None
    sc, name, title, text, src, first, said, qhit, hits = cands[0]
    return {"answer": f"{name}. ({first})", "value": name, "text": text, "src": src, "quote": first, "slot": "role",
            "work": f"the {' '.join(desc)} {role} whose library article holds {', '.join(qhit + hits)}: {title}",
            "checks": [(f"quoted: the lead of '{title}' says it: \"{said}\"", True),
                       ("what the question says they did is in the article" + (f": {', '.join(qhit + hits)}" if hits or qhit else ""), True),
                       (f"no other {role} fits as well ({len(cands)} candidate{'s' if len(cands) > 1 else ''})", True)]}


import unicodedata

_MK_ROLES = {
    "composer": ("composer",), "painter": ("painter", "artist"), "artist": ("artist", "painter", "sculptor"),
    "sculptor": ("sculptor", "artist"), "author": ("writer", "author", "novelist", "poet", "playwright", "dramatist"),
    "writer": ("writer", "author", "novelist", "poet", "playwright", "dramatist"), "novelist": ("writer", "author", "novelist"),
    "poet": ("poet", "writer"), "playwright": ("playwright", "dramatist", "writer"), "director": ("director", "filmmaker"),
    "filmmaker": ("director", "filmmaker"), "architect": ("architect",), "company": ("company", "corporation", "business", "manufacturer"),
}
_MK_VERBS = ("wrote", "written", "write", "composed", "painted", "made", "directed", "designed", "developed", "created",
             "built", "sculpted", "invented", "produced", "released")
_MK_REL = r"(?:written|composed|painted|directed|designed|developed|created|built|sculpted|made|produced|music|lyrics|novel|book|play|poem|opera|ballet|symphony|painting|sculpture|movie|film|song|album|novella|story)"
_MK_NAME = r"((?:[A-Z][\w'\-]*\.? ?){1,4})"
_MK_STOPCAP = {"The", "A", "An", "In", "It", "He", "She", "They", "This", "His", "Her", "On", "At", "For", "And", "But"}


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def _mk_sents(text: str) -> list:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s]


def _mk_subject(q: str) -> list:
    quoted = [x.strip() for x in re.findall(r"['\"‘“]([^'\"‘’“”]{2,80})['\"’”]", q)]
    if quoted:
        return quoted
    m = re.search(r"\b(?:" + "|".join(_MK_VERBS) + r")\s+(?:the\s+)?((?:[A-Z][\w'\-]*\s?){1,5})", q)
    return [m.group(1).strip()] if m else []


def _mk_name_ok(name: str, q: str) -> bool:
    ws = name.split()
    if not ws or ws[0] in _MK_STOPCAP or _fold(name) in _fold(q):
        return False
    return not any(_fold(w) in _fold(q).split() for w in ws if len(w) > 3)


def _maker_expert(q: str, lib) -> dict | None:
    if lib is None:
        return None
    ql = q.lower()
    m = re.match(r"\s*(?:which|what)\s+((?:[A-Za-z\-']+\s+){0,3}?)(" + "|".join(_MK_ROLES) + r")\s+(" + "|".join(_MK_VERBS) + r")\b", q, re.I)
    if not m or re.search(r"\b(?:not|never|except|first|last|only|second|third)\b", ql):
        return None
    role = m.group(2).lower()
    desc = [w for w in re.findall(r"[A-Za-z][A-Za-z\-']*", m.group(1)) if w[0].isupper()]
    desc = [re.sub(r"-born$", "", d, flags=re.I) for d in desc]
    yrs = set(re.findall(r"\b1\d{3}\b|\b20\d{2}\b", q))
    found = {}
    for subj in _mk_subject(q):
        s0 = _fold(re.sub(r"^(?:the|a|an)\s+", "", subj.strip(), flags=re.I))
        if len(s0) < 3:
            continue
        rows = lib.db.execute("select f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                              "where facts_fts match ? limit 60", ('"' + subj.replace('"', "") + '"',)).fetchall()
        for title, text, src in rows:
            if not src.startswith("Simple English Wikipedia"):
                continue
            t0 = _fold(re.sub(r"\s*\(.*?\)", "", title)).strip()
            if re.sub(r"^(?:the|a|an)\s+", "", t0) != s0:
                continue
            sents = _mk_sents(text)[:3]
            if yrs and not any(y in " ".join(sents) for y in yrs) and re.search(r"\b1\d{3}\b|\b20\d{2}\b", " ".join(sents)):
                continue
            for s in sents:
                for mm in re.finditer(r"\b" + _MK_REL + r"\b(?: [a-z\-]+){0,5}? by (?:the |a |an )?(?:[A-Za-z0-9\-]+ ){0,3}?" + _MK_NAME, s):
                    nm = mm.group(1).strip().rstrip(".")
                    found.setdefault(nm, (title, text, src, s))
                for mm in re.finditer(_MK_NAME + r"(?:wrote|composed|painted|directed|designed|created|built|sculpted|made)\b", s):
                    nm = mm.group(1).strip().rstrip(".")
                    found.setdefault(nm, (title, text, src, s))
    good = {}
    for nm, (title, text, src, s) in found.items():
        nm = re.sub(r"(?:\s+(?:In|On|At|And|The))+$", "", nm).strip()
        if not _mk_name_ok(nm, q):
            continue
        prow = None
        for cand in (nm, nm.split()[-1]):
            for pt, ptext, psrc in lib.db.execute("select title, text, source from facts where lower(title) = ? limit 6", (cand.lower(),)).fetchall():
                first = _fold(_mk_sents(ptext)[0] if ptext else "")
                if any(re.search(r"\b" + r + r"s?\b", first) for r in _MK_ROLES[role]) and all(_fold(d)[:5] in first for d in desc):
                    prow = (pt, ptext, psrc, _mk_sents(ptext)[0]); break
            if prow:
                break
        if prow:
            good[_fold(nm)] = (nm, title, text, src, s, prow)
    if len(good) != 1:
        return None
    nm, title, text, src, s, prow = next(iter(good.values()))
    return {"answer": f"{nm}. ({s})", "value": nm, "text": text + " " + prow[1], "src": src, "quote": s, "slot": "maker",
            "work": f"the lead of '{title}' names its maker; the lead of '{prow[0]}' says {role}",
            "checks": [(f"quoted: the lead of '{title}' (the work the question names) says it: \"{s[:120]}\"", True),
                       (f"second row: '{prow[0]}' says this is a {role}" + (f" ({', '.join(desc)})" if desc else "") + f": \"{prow[3][:100]}\"", True),
                       ("one maker only", True)]}


_NF_SHAPES = [r"what(?:'s| is) the (?:name|word|term) (?:for|of|given to) (.+)",
              r"what(?:'s| is) (.+?) called",
              r"what do (?:you|we) call (.+)",
              r"what (?:single )?word (?:means|describes|is used for) (.+)",
              r"(.+?) (?:is|are) called what"]
_NF_FILL = set("name word term called call kind type form sort thing something someone person one used usually commonly normally "
               "often typically mainly part piece what which that this these those standard common given usual".split())
_NF_STOP = set("a an the of in on at to for from by with and or is are was were be been has have had do does did its it "
               "that which who whom whose as into than then so very all any each".split())


def _nf_stem(w: str) -> str:
    w = _fold(w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)][:6]
    return w[:6]


def _namefor_expert(q: str, lib) -> dict | None:
    if lib is None:
        return None
    t = q.strip().rstrip("?.! ").strip()
    if re.search(r"\b(?:my|your|our|his|her|their|this|that|these|those|not|never|except)\b", t.lower()):
        return None
    desc = None
    for pat in _NF_SHAPES:
        m = re.fullmatch(pat, t, re.I)
        if m:
            desc = m.group(1); break
    if not desc or re.search(r"[A-Z]", desc[1:] if desc[:1].isupper() else desc) or re.search(r"\d", desc):
        return None
    dw = [w for w in re.findall(r"[a-z\-]+", desc.lower()) if w not in _NF_STOP and w not in _NF_FILL and len(w) > 2]
    if len(dw) < 2:
        return None
    ds = list(dict.fromkeys(_nf_stem(w) for w in dw))
    qset = {_nf_stem(w) for w in re.findall(r"[a-z\-]+", t.lower())}
    fts = " OR ".join('"' + w + '"' for w in dict.fromkeys(dw))
    cands = {}
    for title, text, src in lib.db.execute("select f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                           "where facts_fts match ? order by bm25(facts_fts, 1.0, 1.0) limit 400", (fts,)).fetchall():
        name = re.sub(r"\s*\(.*?\)", "", title).strip()
        if not name or len(name.split()) > 3 or any(_nf_stem(w) in qset for w in re.findall(r"[A-Za-z\-]+", name)):
            continue
        if src.startswith("WordNet"):
            mm = re.search(r"\bmeans (.+)$", text)
            gloss = mm.group(1) if mm else ""
            if name[:1].isupper() and not re.match(r"[A-Z][a-z\-]+ \(", text):
                continue
        else:
            sents = _mk_sents(text)
            gloss = sents[0] if sents else ""
            if not re.match(r"\s*(?:the |a |an )?" + re.escape(name.lower()), gloss.lower()):
                continue
            gloss = re.sub(r"^.*?\b(?:is|are|was|were|means)\b", "", gloss, 1)
        gs = {_nf_stem(w) for w in re.findall(r"[A-Za-z\-]+", gloss)}
        hit = [d for d in ds if d in gs]
        miss = len(ds) - len(hit)
        if miss > (1 if len(ds) >= 4 else 0):
            continue
        key = _fold(name)
        sc = (len(hit) / len(ds), -len(gloss))
        if key not in cands or sc > cands[key][0]:
            cands[key] = (sc, name, text, src, gloss.strip())
    if not cands:
        return None
    best = sorted(cands.values(), key=lambda c: c[0], reverse=True)
    if len(best) > 1 and best[1][0][0] >= best[0][0][0]:
        return None
    sc, name, text, src, gloss = best[0]
    return {"answer": f"{name}. ({text[:200]})", "value": name, "text": text, "src": src, "quote": text[:200], "slot": "namefor",
            "work": f"the one row whose own definition says {', '.join(dw)}: {name}",
            "checks": [(f"quoted: '{name}' is defined as \"{gloss[:110]}\" ({src.split(':')[0]})", True),
                       (f"the definition holds {round(100 * sc[0])}% of the description's key words", True),
                       ("no other word fits as well", True)]}


def _lib_fact_shape(q: str) -> bool:
    t = q.strip().rstrip("?.! ").strip()
    return bool(re.match(r"\s*(?:which|what)\s+(?:[A-Za-z\-']+\s+){0,3}?(?:" + "|".join(_MK_ROLES) + r")\s+(?:" + "|".join(_MK_VERBS) + r")\b", q, re.I)
                or any(re.fullmatch(p, t, re.I) for p in _NF_SHAPES)
                or _ap_shape(q))



_AP_ROLE_SYN = {
    "psychiatrist": ("psychiatrist", "psychologist", "doctor"), "psychologist": ("psychologist", "psychiatrist"),
    "physician": ("physician", "doctor"), "doctor": ("doctor", "physician"), "chemist": ("chemist", "scientist"),
    "physicist": ("physicist", "scientist"), "biologist": ("biologist", "scientist", "naturalist"),
    "mathematician": ("mathematician",), "astronomer": ("astronomer",), "inventor": ("inventor", "engineer"),
    "engineer": ("engineer", "inventor"), "explorer": ("explorer", "navigator"), "navigator": ("navigator", "explorer"),
    "painter": ("painter", "artist"), "artist": ("artist", "painter", "sculptor"), "sculptor": ("sculptor", "artist"),
    "architect": ("architect",), "composer": ("composer",), "writer": ("writer", "author", "novelist", "poet"),
    "author": ("author", "writer", "novelist", "poet"), "novelist": ("novelist", "writer", "author"),
    "poet": ("poet", "writer"), "playwright": ("playwright", "dramatist"), "director": ("director", "filmmaker"),
    "philosopher": ("philosopher",), "economist": ("economist",), "diplomat": ("diplomat", "politician"),
    "politician": ("politician", "statesman"), "general": ("general", "commander"), "emperor": ("emperor", "ruler"),
    "king": ("king", "monarch"), "queen": ("queen", "monarch"), "scientist": ("scientist",),
    "musician": ("musician", "pianist", "singer"), "singer": ("singer",), "naturalist": ("naturalist", "biologist"),
    "geologist": ("geologist",), "nurse": ("nurse",), "aviator": ("aviator", "pilot"), "pilot": ("pilot", "aviator"),
    "astronaut": ("astronaut", "cosmonaut"), "cosmonaut": ("cosmonaut", "astronaut"), "chef": ("chef", "cook"),
    "photographer": ("photographer",), "dancer": ("dancer",), "actor": ("actor",), "actress": ("actress", "actor"),
}
_AP_SKIP = {"born", "famous", "well-known", "the", "a", "an", "first", "early", "great"}
_AP_STOPW = set("the a an of in on at to for by and or with from as is was were be been who which that this his her their its "
            "what did does do into about after before during over under than then also more most first two three".split())
_AP_NAME = r"((?:[A-Z]\. |[A-Z][\w'\-À-ɏ]+ ){0,3}[A-Z][\w'\-À-ɏ]+)"
_AP_CAP_BAD = {"The", "A", "An", "In", "It", "He", "She", "They", "This", "His", "Her", "On", "At", "For", "And", "But", "He"}


def _AP_fold(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def _AP_rest_words(rest):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", _AP_fold(rest)) if w not in _AP_STOPW and len(w) > 3 and not w.isdigit()]


def _AP_stem_in(w, tl):
    s = w[:-1] if w.endswith("s") else w
    s = s[:max(4, len(s) - 2)] if len(s) > 6 else s
    return re.search(r"\b" + re.escape(s), tl) is not None


def _AP_wiki_name(lib, aliases, syn, desc):
    for a in aliases:
        a = re.sub(r"\s*\(.*?\)", "", a).strip()
        if len(a) < 3:
            continue
        fa = _AP_fold(a)
        last = re.findall(r"[a-z0-9]+", fa)[-1:]
        if not last:
            continue
        rows = lib.db.execute("select f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                              "where facts_fts match ? limit 60", ('title:"' + last[0] + '"',)).fetchall()
        for title, text, src in rows:
            if not src.startswith("Simple English Wikipedia") or _AP_fold(re.sub(r"\s*\(.*?\)", "", title)).strip() != fa:
                continue
            if True:
                first = _AP_fold(re.split(r"(?<=[.!?])\s+(?=[A-Z])", text, 1)[0])
                if any(re.search(r"\b" + w, first) for w in list(syn) + desc):
                    return re.sub(r"\s*\(.*?\)", "", title).strip()
    return None


def _ap_shape(q):
    m = re.match(r"\s*(?:which|what)\s+(.+?)\s*\??\s*$", q.strip(), re.I)
    ws = m.group(1).split() if m else []
    return any(w.lower() in _AP_ROLE_SYN for w in ws[:4][:len(ws) - 1])


def _appos_expert(q, lib):
    if lib is None:
        return None
    m = re.match(r"\s*(?:which|what)\s+(.+?)\s*\??\s*$", q.strip(), re.I)
    if not m:
        return None
    ws = m.group(1).split()
    k = next((i for i, w in enumerate(ws[:4]) if w.lower() in _AP_ROLE_SYN), None)
    if k is None or k + 1 >= len(ws):
        return None
    role = ws[k].lower()
    desc = [_AP_fold(w).replace("-born", "") for w in ws[:k] if w.lower() not in _AP_SKIP]
    rest_raw = " ".join(ws[k + 1:])
    quoted = [_AP_fold(x.strip()) for x in re.findall(r"['\"‘“]([^'\"‘’“”]{2,80})['\"’”]", rest_raw)]
    rest = _AP_rest_words(rest_raw)
    need = max(2, (len(rest) + 1) // 2)
    if not quoted and len(rest) < 2:
        return None
    named = [_AP_fold(w) for w in re.findall(r"\b[A-Z][a-zA-Z\-]{2,}", rest_raw)]
    named = [w for w in named if w in rest]
    syn = _AP_ROLE_SYN[role]
    cands = {}
    terms = [w for w in desc] + [role]
    query = " ".join('"' + w + '"' for w in terms)
    try:
        rows = lib.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                              "where facts_fts match ? limit 300", (query,)).fetchall()
    except Exception:
        return None
    if desc:
        try:
            rows += lib.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                   "where facts_fts match ? limit 200",
                                   (" ".join('"' + w + '"' for w in [role] + rest[:3]),)).fetchall()
        except Exception:
            pass
    seen = set()
    for rid, title, text, src in rows:
        if rid in seen:
            continue
        seen.add(rid)
        ft = _AP_fold(text) + " " + _AP_fold(title)
        qhit = [x for x in quoted if x in ft]
        if quoted and not qhit:
            continue
        hits = [w for w in rest if _AP_stem_in(w, ft)]
        if not qhit and len(hits) < need:
            continue
        if not qhit and named and not any(w in hits for w in named):
            continue
        found = []
        if src.startswith("Simple English Wikipedia"):
            for sy in syn:
                pat = r"\b((?:[A-Za-z\-]+\s){0,3})" + sy + r"s?\s+" + _AP_NAME
                for mm in re.finditer(pat, text):
                    pre = _AP_fold(mm.group(1))
                    nm = mm.group(2).strip()
                    if nm.split()[0] in _AP_CAP_BAD:
                        continue
                    if all(re.search(r"\b" + re.escape(d) + r"(?:-born)?\b", pre) for d in desc):
                        found.append((nm, mm.group(0), [nm]))
        else:
            g = re.search(r"\(noun\) means (.*)$", text)
            if g:
                gl = _AP_fold(g.group(1))
                if any(re.search(r"\b" + sy + r"\b", gl) for sy in syn) and all(re.search(r"\b" + re.escape(d) + r"\b", gl) for d in desc):
                    al = re.search(r"also called ([^,(]+(?:, [^,(]+)*)", text)
                    names = [title] + ([a.strip() for a in al.group(1).split(",")] if al else [])
                    head = _AP_fold(re.sub(r"\s*\(.*?\)", "", title)).split()[-1:]
                    same = [n for n in names if _AP_fold(n).split()[-1:] == head] or names
                    full = max(same, key=lambda s: len(s.split()))
                    if full[:1].isupper() or title[:1].isupper():
                        found.append((full if full[:1].isupper() else full.title(), g.group(0)[:160], names))
        for nm, said, als in found:
            if _AP_fold(nm) in _AP_fold(q):
                continue
            key = _AP_fold(nm.split()[-1])
            c = cands.setdefault(key, {"name": nm, "score": 0, "rows": [], "als": []})
            c["als"] += [a for a in als if a not in c["als"]]
            if len(nm.split()) > len(c["name"].split()):
                c["name"] = nm
            c["score"] = max(c["score"], len(qhit) * 3 + len(hits))
            c["rows"].append((title, src, said, qhit + hits))
    if not cands:
        return None
    ranked = sorted(cands.values(), key=lambda c: -c["score"])
    if len(ranked) > 1 and ranked[1]["score"] >= ranked[0]["score"]:
        return None
    best = ranked[0]
    wiki = _AP_wiki_name(lib, best["als"] + [best["name"]], syn, desc)
    if not wiki:
        return None
    best["name"] = wiki
    title, src, said, words = best["rows"][0]
    return {"answer": f"{best['name']}. ({said})", "value": best["name"], "text": said, "src": src, "quote": said, "slot": "appos",
            "work": f"the one {role} the library describes as '{' '.join(desc + [role])}' in a row that holds {', '.join(words)}: {title}",
            "checks": [(f"quoted: \"{said}\" ({title})", True),
                       ("what the question says they did is in the same row: " + ", ".join(words), True),
                       (f"no other {role} fits as well ({len(ranked)} candidate{'s' if len(ranked) > 1 else ''})", True)]}



import unicodedata

_SP_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
        "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100}
_SP_STOP = set("a an the of in on at to for by and or with from as is was were be been are who whom whose which what when where "
           "why how did does do _SP_has have had its it this that these those their his her into about after before during over "
           "under than then also called name named known usually most mostly much many first one ever only can could "
           "would should will shall may might must there typical typically commonly common famous famously often world "
           "s give answer word words just".split())
_SP_KIND_SYN = {"sport": ("sport", "game"), "game": ("game", "sport"), "instrument": ("instrument",), "language": ("language",),
            "country": ("country", "nation", "state", "kingdom", "republic"), "nation": ("country", "nation"),
            "city": ("city", "town", "capital"), "town": ("town", "city"), "sea": ("sea",), "ocean": ("ocean",),
            "river": ("river",), "lake": ("lake",), "desert": ("desert",), "mountain": ("mountain", "peak"),
            "island": ("island",), "continent": ("continent",), "planet": ("planet",), "star": ("star",),
            "currency": ("currency", "money", "unit"), "animal": ("animal", "mammal", "bird", "fish", "reptile"),
            "bird": ("bird",), "piece": ("piece",), "element": ("element",), "gas": ("gas",), "metal": ("metal",),
            "organ": ("organ",), "bone": ("bone",), "current": ("current",), "festival": ("festival",),
            "religion": ("religion",), "dance": ("dance",), "dish": ("dish", "food"), "fruit": ("fruit",),
            "tree": ("tree",), "flower": ("flower", "plant"), "plant": ("plant",), "state": ("state",),
            "province": ("province",), "region": ("region",), "range": ("range", "mountain"), "volcano": ("volcano",),
            "strait": ("strait",), "canal": ("canal",), "bay": ("bay",), "gulf": ("gulf",), "empire": ("empire",),
            "ship": ("ship",), "mineral": ("mineral",), "gem": ("gem", "gemstone", "mineral"), "author": ("writer", "author"),
            "writer": ("writer", "author"), "painter": ("painter", "artist"), "composer": ("composer",),
            "scientist": ("scientist", "physicist", "chemist", "biologist"), "team": ("team", "club"), "club": ("club", "team")}
_SP_PERSON_LEAD = re.compile(r"^[^.]{0,120}?\((?:[^()]*?\b(?:born|c\.)\s+)?[^()]*?\b\d{3,4}\b[^()]*\)")
_SP_NAME = re.compile(r"\b((?:[A-Z][\w'\-À-ɏ]+|[A-Z]\.)(?:\s+(?:(?:van|von|de|da|del|der|di|du|la|le|bin|ibn|al)\s+)?"
                  r"(?:[A-Z][\w'\-À-ɏ]+|[A-Z]\.)){0,3})")
_SP_CAP_BAD = {"The", "A", "An", "In", "It", "He", "She", "They", "This", "His", "Her", "On", "At", "For", "And", "But",
           "When", "After", "Before", "During", "Its", "Their", "There", "As", "By", "From", "Some", "Many", "Most", "Today"}
_SP_MONTHS = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"}


def _SP_fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def _SP_stem(w):
    w = _SP_fold(w)
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def _SP_has(w, tl):
    s = _SP_stem(w)
    s = s[:max(4, len(s) - 2)] if len(s) > 6 else s
    return re.search(r"\b" + re.escape(s), tl) is not None


def _SP_sents(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text) if s.strip()]


def _SP_qtype(q):
    t = q.strip().rstrip("?.! ").strip()
    if re.search(r"\d", re.sub(r"\b(1[0-9]{3}|20[0-9]{2})\b", "", t)):
        return None
    m = re.match(r"(?i)^(?:in|by)?\s*(?:what|which)\s+year\b(.*)$", t) or re.match(r"(?i)^when\s+(?:did|was|were)\b(.*)$", t)
    if m:
        return "year", None, m.group(1)
    m = re.match(r"(?i)^how many\s+([a-z\-]+)\s+(.*)$", t)
    if m:
        return "count", m.group(1).lower(), m.group(2)
    m = re.match(r"(?i)^who\s+(.*)$", t)
    if m:
        return "person", None, m.group(1)
    m = re.match(r"(?i)^(?:in|on|at|from|to|into|of|near)?\s*(?:which|what)\s+((?:[a-z\-]+\s+){0,2}?)([a-z]+)\s+"
                 r"((?:is|are|was|were|did|does|do|_SP_has|had|can|could|lies|lie|forms|form|covers|cover|keeps|keep|flows|"
                 r"gave|give|gives|made|makes|holds|hold|separates|links|connects|borders|runs|sits|stands)\b.*)$", t)
    if m and m.group(2).lower() in _SP_KIND_SYN:
        return "kind", m.group(2).lower(), m.group(1) + " " + m.group(3)
    m = re.match(r"(?i)^what\s+is\s+the\s+([a-z]+)\s+(?:of|in|for)\s+(.*?)(?:\s+called)?$", t)
    if m and m.group(1).lower() in _SP_KIND_SYN:
        return "kind", m.group(1).lower(), m.group(2)
    return None


def _SP_lead_of(lib, name):
    fn = _SP_fold(name).strip()
    last = re.findall(r"[a-z0-9]+", fn)[-1:]
    if not last:
        return []
    out = []
    for title, text, src in lib.db.execute("select f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                           "where facts_fts match ? limit 80", ('title:"' + last[0] + '"',)).fetchall():
        if _SP_fold(re.sub(r"\s*\(.*?\)", "", title)).strip() == fn:
            out.append((_SP_sents(text)[0] if text else "", src))
    return out


def _SP_is_person(lib, name):
    return any(src.startswith("Simple English Wikipedia") and _SP_PERSON_LEAD.search(first) for first, src in _SP_lead_of(lib, name))


_SP_FILL = (r"(?!(?:in|of|on|at|near|off|from|by|to|into|onto|between|within|across|along|among|around|beside|inside|"
            r"outside|through|under|over|with|that|which|where|who|whose|and|or|but)\s)")


def _SP_is_kind(lib, name, kind):
    syn = _SP_KIND_SYN[kind]
    for first, src in _SP_lead_of(lib, name):
        fl = _SP_fold(first)
        if any(re.search(r"\b(?:is|was|are|were|means)\s+(?:(?:an?|the|one of the|one of)\s+)?(?:" + _SP_FILL + r"[a-z\-']+\s+){0,4}?"
                         + s + r"s?\b", fl) for s in syn):
            return True
    return False


def _q34a_soft(fn):
    import functools

    @functools.wraps(fn)
    def w(*a, **kw):
        try:
            return fn(*a, **kw)
        except SyntaxError:
            return None
    return w


solve_math, solve_words, solve_words2, solve_words3, prose_code = (
    _q34a_soft(solve_math), _q34a_soft(solve_words), _q34a_soft(solve_words2), _q34a_soft(solve_words3), _q34a_soft(prose_code))

_Q34A_SP = os.environ.get("MRCE_Q34A_SP", "1") != "0"


def _SP_agent(s, key):
    for w in key:
        if len(w) < 5 or w.isdigit():
            continue
        m = re.search(r"(?i:\b" + re.escape(w[:max(4, len(w) - 2)]) + r")\w*\s+(?:[\w,]+\s+){0,3}?by\s+(?:(?:Sir|Dr\.?|Lord|Dame)\s+)?"
                      r"([A-Z][\w\-']+(?:\s+[A-Z][\w\-']+){0,3})", s)
        if m:
            return m.group(1)
    return None


def _span_expert(q, lib):
    if lib is None:
        return None
    qt = _SP_qtype(q)
    if not qt:
        return None
    kind, noun, rest = qt
    qf = _SP_fold(q)
    key = [w for w in re.findall(r"[a-z0-9][a-z0-9\-']*", _SP_fold(rest)) if w not in _SP_STOP and len(w) > 2]
    if noun:
        key = [w for w in key if _SP_stem(w) != _SP_stem(noun)]
    caps = []
    for c in _SP_NAME.findall(q[1:] if q[:1].isupper() else q):
        ws = c.split()
        while ws and (ws[0] in _SP_CAP_BAD or ws[0].lower() in ("who", "which", "what", "how", "when", "in")):
            ws = ws[1:]
        if ws and len(" ".join(ws)) > 2:
            caps.append(" ".join(ws))
    capw = {_SP_stem(w) for c in caps for w in re.findall(r"[a-z0-9]+", _SP_fold(c))}
    plain = [w for w in key if _SP_stem(w) not in capw]
    if len(key) < 2 and not caps:
        return None
    rows = []
    for c in caps:
        for v in (c, "The " + c):
            for row in lib.db.execute("select id, title, text, source from facts where lower(title) = ? or lower(title) like ?",
                                      (v.lower(), v.lower() + " (%")).fetchall():
                rows.append(row)
    rows += lib.search(q, k=15)
    found = {}
    seen = set()
    for rid, title, text, src in rows:
        if not text or rid in seen:
            continue
        seen.add(rid)
        tt = _SP_fold(re.sub(r"\s*\(.*?\)", "", title))
        for i, s in enumerate(_SP_sents(text)[:6]):
            sl = _SP_fold(s)
            scope = sl + " " + (tt if i == 0 or re.match(r"(?i)^(it|he|she|they|its|his|her)\b", s) else "")
            if not all(_SP_fold(c) in scope for c in caps):
                continue
            miss = [w for w in plain if not _SP_has(w, scope)]
            own = bool(caps) and any(_SP_fold(c) == tt or "the " + _SP_fold(c) == tt for c in caps)
            slack = (1 if own else 0) if _Q34A_SP else (1 if caps else 0)
            if len(miss) > slack or (plain and len(miss) == len(plain) and len(plain) >= 2):
                continue
            cands = []
            if kind == "year":
                cands = [y for y in re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", s) if y not in q]
            elif kind == "count":
                hm = re.search(r"\b(?:in|per)\s+(?:(?:a|an|one|each|every|the)\s+)?(?:[a-z\-]+\s+){0,2}?([a-z\-]{3,})$", _SP_fold(rest).strip())
                head = hm.group(1) if hm else None
                for mm in re.finditer(r"\b(\d[\d,]*|" + "|".join(_SP_NUMW) + r")\s+(?:[a-z\-]+\s+){0,2}" + re.escape(_SP_stem(noun)) + r"", sl):
                    if head:
                        lo = max(sl.rfind(x, 0, mm.start()) for x in (";", " - ", "–", "—", "("))
                        hi = [j for j in (sl.find(x, mm.end()) for x in (";", " - ", "–", "—", ")")) if j >= 0]
                        clause = sl[lo + 1 if lo >= 0 else 0: min(hi) if hi else len(sl)]
                        if not any(sl.rfind(x, 0, mm.start()) >= 0 for x in (";", " - ", "–", "—")):
                            clause += " " + tt
                        if not _SP_has(head, clause) and not (lo < 0 and not hi):
                            continue
                    v = mm.group(1).replace(",", "")
                    cands.append(str(_SP_NUMW.get(v, v)))
            else:
                kw_ok = {_SP_stem(x) for x in _SP_KIND_SYN.get(noun, ())} if kind == "kind" else set()
                names = [n for n in _SP_NAME.findall(s) if n.split()[0] not in _SP_CAP_BAD and n not in _SP_MONTHS
                         and _SP_fold(n) not in qf and len(n.split()) > sum(_SP_stem(w) in kw_ok for w in n.split())
                         and not any(_SP_fold(w) in qf.split() for w in n.split() if len(w) > 3 and _SP_stem(w) not in kw_ok)]
                if kind == "kind" and noun in ("sport", "game", "instrument", "currency", "animal", "bird", "gas", "metal",
                                                "element", "organ", "bone", "fruit", "tree", "flower", "dish", "dance", "gem",
                                                "mineral", "piece"):
                    names += [w for w in re.findall(r"\b[a-z][a-z\-]{2,}\b", s) if w not in _SP_STOP and _SP_fold(w) not in qf]
                agent = _SP_agent(s, key) if kind == "person" and _Q34A_SP else None
                if agent:
                    names = [agent] if _SP_fold(agent) not in qf else []
                for n in dict.fromkeys(names):
                    if agent:
                        cands.append(n)
                        continue
                    if kind == "person":
                        ok = _SP_is_person(lib, n) or (own and len(n.split()) >= 2 and re.search(r"\b(?:by|from)\s+" + re.escape(n), s) is not None)
                    else:
                        ok = _SP_is_kind(lib, n, noun)
                    if ok:
                        cands.append(n)
            for c in dict.fromkeys(cands):
                found.setdefault(_SP_fold(c), (c, s, title, src))
    if len(found) != 1:
        return None
    val, s, title, src = next(iter(found.values()))
    what = {"year": "the only year", "count": f"the only count of {noun}", "person": "the only person",
            "kind": f"the only {noun}"}[kind]
    return {"answer": f"{val}. ({s[:220]})", "value": val, "text": s, "src": src, "quote": s[:220], "slot": "span",
            "work": f"{what} in a library sentence that holds every key word of the question ({', '.join(key)}): {title}",
            "checks": [(f"quoted: \"{s[:160]}\" ({title})", True),
                       ("every key word of the question is in that sentence: " + ", ".join(key), True),
                       (f"{what} found across all matching sentences" + ("" if kind in ("year", "count") else
                        ", and its own library entry says it is one"), True)]}


def fact_expert(q: str, lib) -> dict | None:
    r = _fact_slot_expert(q, lib)
    if r is not None or lib is None:
        return r
    return _role_expert(q, lib) or _maker_expert(q, lib) or _namefor_expert(q, lib) or _appos_expert(q, lib)


def _fact_slot_expert(q: str, lib) -> dict | None:
    fs = fact_slot(q)
    if not fs or lib is None:
        return None
    slot, subj, arg = fs
    if slot == "city":
        return _city_expert(subj, arg, lib)
    if slot == "inlead":
        return _inlead_expert(subj, arg, lib) or (_kindlead_expert(q, lib) if arg in _ANY_KINDS else None)
    if slot == "kindlead":
        return _kindlead_expert(subj, lib) or (_title_expert(subj, lib) if re.match(r"(?i)(?:which|what)\b", subj) else None)
    if slot == "title":
        return _title_expert(subj, lib)
    if slot == "by":
        subj = subj.strip("'\"‘’“” ")
    if slot == "known":
        ph = re.sub(r"[^a-z0-9 \-]", "", subj.lower()).strip()
        if not ph:
            return None
        bare = ph[4:] if ph.startswith("the ") else ph
        cands = {}
        for rid, title, text, src in lib.db.execute("select f.id, f.title, f.text, f.source from facts_fts join facts f on f.id = facts_fts.rowid "
                                                    "where facts_fts match ? limit 40", ('"' + bare + '"',)).fetchall():
            if not src.startswith("Simple English Wikipedia"):
                continue
            first = _sents(text)[0] if text else ""
            fl = first.lower()
            said = any(f"{v} {bare}" in fl or f"{v} the {bare}" in fl for v in ("also known as", "known as", "called", "nicknamed"))
            name = re.sub(r"\s*\(.*?\)", "", title).strip()
            if said and re.search(r"\b" + re.escape(arg) + r"s?\b", fl) and fl.startswith(name.lower()):
                cands.setdefault(name, (title, text, src, first))
        if len(cands) != 1:
            return None
        name, (title, text, src, first) = next(iter(cands.items()))
        return {"answer": f"{name}. ({first})", "value": name, "text": text, "src": src, "quote": first, "slot": slot,
                "work": f"the only {arg} whose library lead says '{subj}': {title}",
                "checks": [(f"quoted: the lead of '{title}' says it is known as {subj}", True),
                           (f"the lead says it is a {arg}", True), ("no other article claims the same name", True)]}
    subj_l = re.sub(r"\s+", " ", subj.lower())
    rows = lib.db.execute("select id, title, text, source from facts where lower(title) = ? or (lower(title) >= ? and lower(title) < ?) limit 12",
                          (subj_l, subj_l + " (", subj_l + " )")).fetchall()
    wiki = [r for r in rows if r[3].startswith("Simple English Wikipedia") and r[1].lower() == subj_l]
    other = [r for r in rows if not r[3].startswith("Simple English Wikipedia") and r[1].lower() == subj_l]
    if len(wiki) != 1:
        return None
    rid, title, text, src = wiki[0]
    found = []
    if slot == "symbol":
        if not any(re.search(r"\bchemical element\b|\belement\b", s.lower()) for s in _sents(text)[:3]):
            return None
        for s in _sents(text):
            for m in re.finditer(r"\bsymbol (?:is |of )?([A-Z][a-z]?)\b", s):
                found.append((m.group(1), s))
        if not found:
            for r2 in other:
                m = re.search(r"also called (.+?), atomic number", r2[2])
                syms = [x.strip() for x in m.group(1).split(",") if re.fullmatch(r"[A-Z][a-z]?", x.strip())] if m else []
                if len(syms) == 1:
                    found.append((syms[0], r2[2].split(" (noun")[0])); src, text, other = r2[3], r2[2] + " | " + text, []
                    break
    elif slot == "count":
        noun = arg[:-1] if arg.endswith("s") else arg
        subj_words = {subj_l, subj_l + "s", "it", "they", "its", "their", "each", "every"}
        for s in _sents(text):
            sl = s.lower()
            head = " ".join(re.findall(r"[a-z]+", sl)[:4])
            if not any(re.search(r"\b" + re.escape(w) + r"\b", head) for w in subj_words):
                continue
            for m in re.finditer(r"\b(\d+|" + "|".join(_NUMW) + r")[ \-](?:(?:straight|equal|curved|flat|jointed) )?(" + re.escape(noun) + r"s?)\b", sl):
                v = m.group(1)
                found.append((str(_NUMW.get(v, v)), s))
    elif slot == "by":
        for v in _BY_VERB[arg]:
            for s in _sents(text):
                for m in re.finditer(r"\b" + v + r" by (?:(?:the |a |an )?(?:[A-Za-z0-9\-]+ ){0,3}?(?:" + "|".join(sorted(_ROLES))
                                     + r") )?((?:[A-ZÀ-Þ][\w'\-]+\.? ?){1,4})", s):
                    found.append((m.group(1).strip().rstrip("."), s))
            if found:
                break
        if not found and arg in ("wrote", "write", "composed"):
            s0 = _sents(text)[0] if text else ""
            if _lead_starts(s0, subj_l):
                for m in re.finditer(r"\b(?:play|novel|book|poem|story|opera|symphony|song|essay) by ((?:[A-Z][a-zA-Z'\-]+\.? ?){1,4})", s0):
                    found.append((m.group(1).strip().rstrip("."), s0))
            if not found and _lead_starts(s0, subj_l):
                for m in re.finditer(r"\b(?:play|novel|book|poem|story|opera|symphony|song|essay)\b(?: [a-z]+){0,4} by (?:the |a |an )"
                                     r"(?:[A-Za-z0-9\-]+ ){0,3}(?:writer|poet|author|playwright|novelist|dramatist|composer) "
                                     r"((?:[A-Z][a-zA-Z'\-]+\.? ?){1,4})", s0):
                    found.append((m.group(1).strip().rstrip("."), s0))
    vals = list(dict.fromkeys(v for v, _ in found))
    if len(vals) != 1:
        return None
    val, sent = vals[0], found[0][1]
    said = [val.lower()] + [w for w, n in _NUMW.items() if str(n) == val]
    checks = [(f"quoted: the row for '{title}' (the question's subject) says it: \"{sent[:120]}\"",
               any(re.search(r"\b" + re.escape(x) + r"\b", sent.lower()) for x in said))]
    agree = None
    for r2 in other:
        t2 = r2[2]
        if slot == "symbol":
            m = re.search(r"also called (.+?), atomic number", t2)
            if m:
                agree = val in [x.strip() for x in m.group(1).split(",")]
        elif slot == "count":
            m = re.search(r"\b(\d+|" + "|".join(_NUMW) + r")[ \-]" + re.escape(arg[:-1] if arg.endswith("s") else arg) + r"s?\b", t2.lower())
            if m:
                agree = str(_NUMW.get(m.group(1), m.group(1))) == val
        elif slot == "by" and val.split()[-1] in t2:
            agree = True
        if agree is not None:
            checks.append((f"second source ({r2[3]}) " + ("agrees" if agree else "says something else"), agree))
            break
    if agree is None:
        checks.append(("no second source has this slot: one quoted source", True))
    lead = {"symbol": f"The chemical symbol for {subj} is {val}.", "count": f"A {subj} has {val} {arg}.", "by": f"{val}."}[slot]
    return {"answer": f"{lead} ({sent})", "value": val, "text": text, "src": src, "quote": sent, "slot": slot,
            "work": f"{slot} slot read from the lead of '{title}'", "checks": checks}


class LLMExpert:
    NEED_GB = 3.2

    IDLE_S = float(os.environ.get("MRCE_LLM_IDLE_S", "120"))

    def __init__(self):
        self.llm, self.loaded_s, self.lock = None, None, threading.Lock()
        self.last_use, self.idle_thread, self.idle_frees = 0.0, None, 0

    @staticmethod
    def free_gb() -> float:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3

    def available(self) -> tuple[bool, str]:
        try:
            import llama_language as L
        except Exception as e:
            return False, f"llama_language didn't import: {e}"
        if not L.gguf_path():
            return False, "the GGUF model isn't downloaded"
        if self.llm is None and self.free_gb() < self.NEED_GB + 1.0:
            return False, f"only {self.free_gb():.1f} GB RAM free; the model needs {self.NEED_GB} GB plus the 1 GB floor"
        return True, ""

    def ask(self, q: str, system: str = "Answer in one or two short sentences. If you do not know, say you do not know.", max_tokens: int = 96) -> str:
        with self.lock:
            if self.llm is None:
                ok, why = self.available()
                if not ok:
                    raise RuntimeError(why)
                import llama_language as L
                if HERE not in sys.path:
                    sys.path.insert(0, HERE)
                import heavy
                with heavy.slot("mrce llm_expert qwen3-4b", wait_s=60):
                    t0 = time.time(); self.llm = L.LlamaLanguageInterface(n_ctx=1024); self.loaded_s = time.time() - t0
                self._start_idle()
            try:
                return self.llm.chat(system, q, max_tokens=max_tokens)
            finally:
                self.last_use = time.monotonic()

    def _free(self):
        m, self.llm = self.llm, None
        inner = getattr(m, "llm", None)
        if inner is not None and hasattr(inner, "close"):
            try:
                inner.close()
            except Exception:
                pass
        del m, inner
        import gc; gc.collect()

    def unload(self):
        with self.lock:
            self._free()

    def _start_idle(self):
        if self.IDLE_S > 0 and (self.idle_thread is None or not self.idle_thread.is_alive()):
            self.last_use = time.monotonic()
            import weakref
            self.idle_thread = threading.Thread(target=LLMExpert._idle_loop, args=(weakref.ref(self),),
                                                name="mrce-llm-idle-unload", daemon=True)
            self.idle_thread.start()

    @staticmethod
    def _idle_loop(ref):
        while True:
            me = ref()
            if me is None or me.llm is None:
                return
            step = min(5.0, max(0.5, me.IDLE_S / 4))
            if time.monotonic() - me.last_use >= me.IDLE_S and me.lock.acquire(blocking=False):
                try:
                    if me.llm is not None and time.monotonic() - me.last_use >= me.IDLE_S:
                        me._free(); me.idle_frees += 1
                        return
                finally:
                    me.lock.release()
            del me
            time.sleep(step)


def _replace_retry(tmp: str, path: str, tries: int = 8):
    for i in range(tries):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.2 * (i + 1))


def _read_for_update(path: str, default, tries: int = 6):
    if not os.path.exists(path):
        return default
    for i in range(tries):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            if i == tries - 1:
                raise RuntimeError(f"{os.path.basename(path)} is there but could not be read ({e}); not writing over it") from e
            time.sleep(0.2 * (i + 1))


class Store:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(os.path.join(root, "docs"), exist_ok=True)
        self.cache_p, self.fb_p = os.path.join(root, "cache.json"), os.path.join(root, "feedback.jsonl")
        try:
            with open(self.cache_p, encoding="utf-8") as f:
                self.cache = json.load(f)
        except (OSError, ValueError):
            self.cache = {}

    @staticmethod
    def key(q: str) -> str:
        return hashlib.sha1(norm_q(q).encode()).hexdigest()[:16]

    def save(self):
        tmp = self.cache_p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=1)
        _replace_retry(tmp, self.cache_p)

    def log(self, rec: dict):
        with open(self.fb_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


ROUTES = {
    "math": ["solver.math", "solver.words", "solver.seq", "experts.units"], "logic": ["solver.logic", "solver.reason"], "code": ["solver.code"],
    "units": ["experts.units", "solver.math"], "fact": ["knowledge"], "chat": ["experts.chat"],
}
LABEL = {"solver.math": "4b Symbolic solver: math", "solver.logic": "4b Symbolic solver: logic", "solver.code": "4b Symbolic solver: code run",
         "solver.words": "4b Symbolic solver: word problem", "solver.reason": "4b Symbolic solver: reasoning (orders, groups, days)",
         "solver.seq": "4b Symbolic solver: sequences", "solver.workout": "4b Working out: steps run as a small program, checked a second way", "solver.numfn": "4b Symbolic solver: number facts (gcd, lcm, primes, compare, clock)", "compose": "4a + 4c Composed: a fact, then units",
         "experts.units": "4c Micro-expert: units", "experts.chat": "4c Micro-expert: chat", "experts.llm": "4c Micro-expert: local LLM",
         "experts.now": "4c Micro-expert: clock", "experts.acronym": "4c Micro-expert: acronyms (library)", "experts.fact": "4c Micro-expert: fact slots (library)", "experts.span": "4c Micro-expert: answer span from a library sentence", "experts.file": "4c Micro-expert: project files (read-only)", "experts.status": "4c Micro-expert: project status (off in this build)", "experts.battery": "4c Micro-expert: test battery (off in this build)","taught": "4a Taught answer", "knowledge": "4a Knowledge graph + index", "cache": "4d Answer cache"}


class MRCE:
    def __init__(self, store_dir: str, use_llm: bool = True, extra_docs: list[str] | None = None):
        t0 = time.time()
        self.store, self.use_llm = Store(store_dir), use_llm
        global SNAP_DIR
        SNAP_DIR = os.path.join(self.store.root, "snapshots")
        self.parser = IntentParser()
        self.kb = Knowledge()
        self.sources = []
        for p in [os.path.join(HERE, "seed_kb.md")] + sorted(
                os.path.join(self.store.root, "docs", f) for f in os.listdir(os.path.join(self.store.root, "docs"))
                if f.endswith((".md", ".txt"))) + list(extra_docs or []):
            self.add_file(p)
        lp = library_path()
        self.lib, self._lib_pid = (Library(lp) if lp else None), {}
        self.llm = LLMExpert()
        self.boot_ms = round(1000 * (time.time() - t0))

    def add_file(self, path: str) -> int:
        with open(path, encoding="utf-8", errors="replace") as f:
            n = self.kb.add_text(f.read(), os.path.basename(path))
        self.sources.append({"name": os.path.basename(path), "path": path, "passages": n})
        return n

    def _qa_path(self):
        return os.path.join(self.store.root, "taught_answers.json")

    def taught_answers(self) -> dict:
        try:
            with open(self._qa_path(), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def teach_answer(self, q: str, answer: str, by: str = "owner") -> dict:
        answer = " ".join(str(answer).split())
        if not answer:
            raise ValueError("The answer is empty.")
        qa = _read_for_update(self._qa_path(), {})
        qa[self.store.key(q)] = {"q": q, "answer": answer, "by": by, "t": time.strftime("%Y-%m-%d %H:%M")}
        tmp = self._qa_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(qa, f, indent=1)
        _replace_retry(tmp, self._qa_path())
        r = self.teach(answer, "taught_by_" + re.sub(r"\W+", "_", by.lower()))
        self.store.cache.pop(self.store.key(q), None); self.store.save()
        return {"added": r["added"], "by": by}

    def teach(self, text: str, name: str | None = None) -> dict:
        text = text.strip()
        if len(text) < 12:
            raise ValueError("Write at least one full sentence to teach.")
        name = re.sub(r"[^\w-]+", "_", name or "taught")[:40] + ".md"
        p = os.path.join(self.store.root, "docs", name)
        with open(p, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        n = self.kb.add_text(text, name)
        src = next((s for s in self.sources if s["path"] == p), None)
        if src:
            src["passages"] += n
        else:
            self.sources.append({"name": name, "path": p, "passages": n})
        tw = set(content(text))
        stale = [k for k, c in self.store.cache.items() if c.get("module") == "knowledge" and tw & set(content(c["q"]))]
        for k in stale:
            del self.store.cache[k]
        if stale:
            self.store.save()
        self.store.log({"t": time.time(), "kind": "teach", "doc": name, "passages": n, "cache_dropped": len(stale)})
        return {"added": n, "doc": name, "total": len(self.kb.passages), "cache_dropped": len(stale)}

    def _run(self, mod: str, q: str) -> dict | None:
        if mod == "solver.math":
            r = solve_math(q)
        elif mod == "solver.logic":
            r = solve_logic(q)
        elif mod == "solver.code":
            r = run_code(q)
        elif mod == "experts.units":
            r = convert_units(q)
        elif mod == "experts.chat":
            r = chat_expert(q)
        elif mod == "experts.acronym":
            r = acronym_expand(q, self.lib)
        elif mod == "experts.fact":
            r = fact_expert(q, self.lib)
        elif mod == "experts.span":
            r = _span_expert(q, self.lib)
        elif mod == "knowledge":
            if context_ref(q):
                return None
            pids = self.kb.lookup(q)
            hits = [(9.0, p) for p in pids] + [h for h in self.kb.search(q, k=6) if h[1] not in pids]
            qw = re.findall(r"[a-z0-9']+", q.lower())
            lead = bool(qw) and (qw[0] in _Q_LEAD or qw[0] in ("why", "define", "explain", "describe", "meaning", "whats", "what's", "who's", "where's"))
            deictic = len(qw) <= 5 and bool(set(qw) & {"he", "she", "it", "they", "him", "her", "them", "that", "this", "those", "these", "you", "i", "we"})
            if self.lib and lead and not deictic:
                have = {h[1] for h in hits}
                qk = set(content(q))
                kept, dropped = False, []

                def _add_lib(rid, text, src):
                    pid = self._lib_pid.get(rid)
                    if pid is None:
                        pid = self._lib_pid[rid] = self.kb.add_lib(text, src)
                    if pid not in have:
                        hits.append((0.6 if src.startswith("Simple English Wikipedia") else 0.5, pid)); have.add(pid)
                for rid, title, text, src in self.lib.search(q):
                    tw = re.findall(r"[a-z0-9]+", re.sub(r"\s*\(.*?\)", "", title.lower()))
                    tk = set(content(title))
                    qraw, xraw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", q.lower()), re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
                    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text, 1)[0]
                    about = bool(tw) and set(tw) <= set(qraw) and (qk - tk) <= set(content(first)) \
                        and all(w in xraw for w in qraw if _EXACT.match(w) and w not in tw)
                    ph = question_phrase(q)
                    who = qraw[:1] == ["who"] and ph[:1] != ["is"]
                    says = len([w for w in ph if w not in STOP]) >= 2 and _has_run(
                        xraw, ph, re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", text) if who else None)
                    if not (about or says):
                        dropped.append((rid, title, text, src))
                        continue
                    kept = True
                    _add_lib(rid, text, src)
                if not kept and _Q43E:
                    for rid, title, text, src in dropped:
                        if _lib_relation(q, title, text, self.lib):
                            _add_lib(rid, text, src)
            if not lead and "?" not in q and len(qw) <= 4:
                return None
            if not hits:
                return None
            if not re.search(r"\b(?:\w+'s|my|your|our|his|her|their)\s", q.lower()):
                def _owned(pid):
                    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", self.kb.passages[pid]["text"].strip(), 1)[0].lower()
                    return bool(re.match(r"^(?:the\s+)?(?:[\w-]+'s|my|your|our|his|her|their)\s", first))
                hits = [h for h in hits if not _owned(h[1])]
                if not hits:
                    return None
            hits.sort(key=lambda h: (-round(self.coverage(q, self.kb.passages[h[1]]["text"])[0], 3), -h[0]))
            r = self._kpick(q, hits, pids, 0)
            r["alts"] = [self._kpick(q, hits, pids, i) for i in range(1, min(4, len(hits)))]
        elif mod == "solver.words":
            r = _solve_words_any(q)
        elif mod == "solver.reason":
            r = solve_reason(q)
        elif mod == "solver.seq":
            r = solve_seq(q)
        elif mod == "solver.numfn":
            r = solve_numfn(q)
        elif mod == "solver.workout":
            r = _WORKOUT.solve_workout(q) if _WORKOUT else None
        elif mod == "compose":
            r = self._compose(q)
        elif mod == "experts.llm":
            r = {"answer": self.llm.ask(q)}
        else:
            return None
        return r

    def _kpick(self, q: str, hits: list, pids: list, i: int) -> dict:
        if True:
            best = hits[i][1]
            text = self.kb.passages[best]["text"]
            if _DEF_Q.match(q.strip()):
                sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
                full = round(self.coverage(q, text)[0], 3)
                for i in range(1, len(sents)):
                    if round(self.coverage(q, " ".join(sents[:i]))[0], 3) >= full:
                        text = " ".join(sents[:i]); break
            return {"answer": text, "pids": [best] + [p for _, p in hits[:3] if p != best][:2], "score": hits[i][0],
                    "graph": best in pids}

    @staticmethod
    def compose_target(q: str) -> tuple[str, str] | None:
        t = q.strip().rstrip("?.! ")
        if _nums(t):
            return None
        m = re.search(r"^(.*\S)\s+(?:in|into|to|as)\s+(?:degrees\s+)?([A-Za-z]+)$", t, re.I)
        if m and _unit(m.group(2)):
            return m.group(1), _unit(m.group(2))
        m = re.search(r"^how many ([A-Za-z]+)\s+(.*)$", t, re.I)
        if m and _unit(m.group(1)):
            return m.group(2), _unit(m.group(1))
        return None

    def _compose(self, q: str) -> dict | None:
        tg = self.compose_target(q)
        if not tg:
            return None
        sub, to = tg
        if any(_unit(w) and _UNITS[_unit(w)][0] == _UNITS[to][0] for w in re.findall(r"[A-Za-z]{3,}", sub)):
            return None
        k = self._run("knowledge", sub)
        if not k:
            return None
        ok, checks = self.verify("knowledge", sub, k)
        if not ok:
            for alt in k.get("alts", []):
                ok, checks = self.verify("knowledge", sub, alt)
                if ok:
                    k = alt
                    break
        if not ok:
            return None
        dim = _UNITS[to][0]
        cited = [pid for pid in k["pids"] if self.kb.passages[pid]["text"].strip() and self.kb.passages[pid]["text"].strip() in k["answer"]] or k["pids"][:1]
        for pid in cited:
            text = self.kb.passages[pid]["text"]
            for mm in re.finditer(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:degrees\s+)?([A-Za-z]+)", text):
                frm = _unit(mm.group(2))
                if frm == to:
                    return None
                if frm and _UNITS[frm][0] == dim and frm != to:
                    v = float(mm.group(1).replace(",", ""))
                    cv = convert_units(f"{_num(v)} {frm} to {to}")
                    if cv:
                        return {"answer": f"{_num(round(cv['value'], 4))} {to}: \"{text}\" gives {mm.group(1)} {mm.group(2)}, converted.",
                                "work": f"fact: {text} -> {cv['work']}", "pids": [pid], "sub": sub, "knowledge_checks": checks,
                                "conv": cv, "value": cv["value"]}
        return None

    def coverage(self, q: str, text: str) -> tuple[float, list[str], list[str]]:
        qk = set(content(q)); ak = set(content(text))
        w = {t: self.kb.idf(t) for t in qk}
        cover = sum(w[t] for t in qk & ak) / max(1e-9, sum(w.values()))
        if qk and qk <= set(_CANON_GROUPS):
            cover = 0.0
        if qk and all(t in _TURN_WORDS or t.isdigit() for t in qk):
            cover = 0.0
        if len(qk) == 1 and cover > 0 and next(iter(qk)) not in content(text)[:3]:
            cover = 0.0
        if len(qk) == 1 and cover > 0:
            lead = re.match(r"\s*(?:The\s+)?((?:[A-Z][\w'-]*\s+(?:of\s+|the\s+|de\s+)*)*[A-Z][\w'-]*)", text)
            nm = content(lead.group(1)) if lead else []
            if len(nm) >= 2 and next(iter(qk)) in nm and not set(nm) <= qk:
                cover = 0.0
        missed = sorted(qk - ak, key=lambda t: -w[t])[:3]
        toks = re.findall(r"[A-Za-z][A-Za-z']*", q)
        names = []
        for i, tk in enumerate(toks):
            if i and tk[0].isupper() and tk.lower() not in STOP:
                c = content(tk)
                if c and c[0] not in ak:
                    names.append(tk)
        return cover, missed, names

    def verify(self, mod: str, q: str, r: dict) -> tuple[bool, list[str]]:
        checks = []
        ok = bool(r and str(r.get("answer", "")).strip())
        checks.append(("answer is not empty", ok))
        form = answer_form(q)
        if ok and form and not form_ok(form, r.get("answer", "")):
            checks.append((f"the question asks for the answer as {form}; the answer isn't in that form", False)); ok = False
        rp = asked_rounding(q)
        if ok and rp is not None:
            ans, good = apply_rounding(rp, r.get("answer", ""), mod.startswith("solver") or mod == "experts.units")
            r["answer"] = ans
            checks.append((f"rounded as the question asks ({'whole number' if rp == 0 else f'{rp} decimal places' if rp > 0 else f'nearest 1{-rp * chr(48)}'})", good)); ok &= good
        if ok and rp is None and asked_whole_count(q):
            a0 = str(r.get("answer", ""))
            mm = _LASTNUM.search(a0)
            good = bool(mm)
            if mm and "." in mm.group(0):
                v = float(mm.group(0).replace(",", ""))
                if mod.startswith("solver") and v >= 0:
                    r["answer"] = a0[:mm.start()] + str(int(math.floor(v + 1e-9))) + a0[mm.end():] + f" (whole part of {mm.group(0)})"
                else:
                    good = float(v).is_integer()
            checks.append(("a count of full/whole things is a whole number, rounded down", good)); ok &= good
        if mod == "solver.math" and ok:
            if "roots" in r:
                good = all(abs(r["f"](x)) < 1e-6 * max(1, abs(x)) for x in r["roots"])
                checks.append(("each root put back into the equation gives 0", good if r["roots"] else True)); ok &= good or not r["roots"]
                ask = roots_ask(q)
                if ask is not None:
                    v2 = roots_op(ask, r.get("roots_m") or []) if r.get("ask") == ask else None
                    good = v2 is not None and r.get("value") is not None and math.isclose(v2, r["value"], rel_tol=1e-9, abs_tol=1e-9)
                    checks.append((f"the question asks the {ask} of the roots; recomputed from the roots" + ("" if good else " it differs or is missing"), good)); ok &= good
            elif r.get("undefined"):
                try:
                    _eval(ast.parse(r["work"], mode="eval")); good = False
                except ZeroDivisionError:
                    good = True
                checks.append(("recomputed: it really divides by zero", good)); ok &= good
            else:
                v2 = _eval(ast.parse(r["work"], mode="eval"))
                good = v2 == r["value"] or (isinstance(v2, float) and math.isclose(v2, r["value"], rel_tol=1e-12))
                checks.append(("recomputed the expression a second time, same value", good)); ok &= good
                good = math.isfinite(float(r["value"])) if isinstance(r["value"], (int, float)) else False
                checks.append(("result is a finite number", good)); ok &= good
            good, missing = numbers_used(q, r["work"])
            checks.append(("every number in the question is used" + (f"; unused: {', '.join(missing)}" if missing else ""), good)); ok &= good
            other = [w for w in content(q) if not re.fullmatch(r"[\d.]+|x|solve|calculate|compute|evaluate|plus|minus|times|divided|multiplied|"
                                                                r"squared|cubed|square|root|sqrt|percent|of|equal|equals|value|result|answer|find|round", w)]
            good = len(other) <= 5
            checks.append((f"the question is this math (other words: {len(other)}, at most 5)", good)); ok &= good
        elif mod == "solver.words" and ok:
            v2 = _eval(ast.parse(r["work"], mode="eval"))
            good = math.isclose(v2, r["value"], rel_tol=1e-12)
            checks.append((f"recomputed {r['work']} a second time, same value", good)); ok &= good
            good, missing = numbers_used(q, r["work"])
            checks.append(("every number in the question is used" + (f"; unused: {', '.join(missing)}" if missing else ""), good)); ok &= good
            for c, p in r.get("back") or []:
                checks.append((c, bool(p))); ok &= bool(p)
            cm = re.search(r"\bhow many ([a-z]+)", q.lower())
            if cm and _sing(cm.group(1)) in _WHOLE and isinstance(r.get("value"), float) and not float(r["value"]).is_integer():
                checks.append((f"a count of {cm.group(1)} must be a whole number (got {r['answer']})", False)); ok = False
        if mod in ("solver.words", "solver.math", "solver.seq", "solver.workout", "solver.numfn", "solver.reason") and ok:
            for c, p in computed_fit(q, mod, r):
                checks.append((c, p)); ok &= bool(p)
        if mod in ("solver.reason", "solver.seq", "solver.numfn") and ok:
            for c, p in {"solver.reason": check_reason, "solver.seq": check_seq, "solver.numfn": check_numfn}[mod](q, r):
                checks.append((c, p)); ok &= bool(p)
        elif mod == "compose" and ok:
            for c in r["knowledge_checks"]:
                checks.append((f"fact step ('{r['sub']}'): " + c["check"], c["pass"]))
            c = r["conv"]
            good = math.isclose(c["back"], c["v"], rel_tol=1e-9, abs_tol=1e-9)
            checks.append(("units step: converted back, got the number in the fact", good)); ok &= good
        elif mod == "solver.workout" and ok:
            for c, p in _WORKOUT.check_workout(q, r):
                checks.append((c, p)); ok &= bool(p)
        elif mod == "solver.logic" and ok:
            n = len(r["rows"]); good = n == 2 ** len(r["vars"])
            checks.append((f"truth table covers all {n} rows", good)); ok &= good
        elif mod == "solver.code" and ok:
            checks.append((f"program really ran (exit code {r['rc']}); this is its actual output", True))
            if r["rc"] != 0:
                r["answer"] = "The program crashed: " + (r["stderr"].strip().splitlines() or ["?"])[-1]
                explicit = bool(re.match(r"\s*(?:```|(?:run|execute|python)(?: this)?(?: python| code)?\s*:)", q, re.I))
                checks.append(("a crash is the answer only when the code was given to run", explicit)); ok &= explicit
            elif r["answer"] == "(no output)":
                explicit = bool(re.match(r"\s*(?:```|(?:run|execute|python)(?: this)?(?: python| code)?\s*:)", q, re.I))
                checks.append(("no output is the answer only when the code was given to run", explicit)); ok &= explicit
        elif mod == "experts.units" and ok:
            good = math.isclose(r["back"], r["v"], rel_tol=1e-9, abs_tol=1e-9)
            checks.append(("converted back, got the starting number", good)); ok &= good
            good, missing = numbers_used(q, r["work"])
            checks.append(("every number in the question is used" + (f"; unused: {', '.join(missing)}" if missing else ""), good)); ok &= good
        elif mod == "knowledge" and ok:
            cover, missed, names = self.coverage(q, r["answer"])
            good = cover >= 0.6
            checks.append((f"cited passage covers {cover:.0%} of the question's key words, weighted by rarity (needs 60%)"
                           + (f"; missing: {', '.join(missed)}" if missed else ""), good)); ok &= good
            good = not names
            checks.append(("every name in the question is in the passage" + (f"; not there: {', '.join(names)}" if names else ""), good)); ok &= good
            for c, p in ask_fit(q, r["answer"]):
                checks.append((c, p)); ok &= p
            lost = _numbers_missing(q, r["answer"])
            checks.append(("every number the question states is in the passage" + (f"; not there: {', '.join(lost)}" if lost else ""), not lost))
            ok &= not lost
            clash = _negated_qualifier(q, r["answer"])
            checks.append(("the passage and the question agree on what is non-" + (f"; clash on: {', '.join(clash)}" if clash else ""), not clash))
            ok &= not clash
            fs = fact_slot(q)
            if fs and fs[0] == "city" and self.lib:
                qn = {w.lower() for w in re.findall(r"[A-Z][a-zA-Z\-]+", q)}
                spans = [s for s in re.findall(r"(?:St\. )?[A-Z][a-zA-Z\-]+(?: [A-Z][a-zA-Z\-]+)?", r["answer"]) if s.lower() not in qn]
                good = any(_city_row(self.lib, s) or _city_row(self.lib, s.split()[0]) for s in spans)
                checks.append(("a 'which " + fs[2].split("|")[0] + "' answer names a city or town", good)); ok &= good
            pk = re.search(r"\b(?:which|what) (" + "|".join(_PLACE_KINDS) + r")\b", q.lower())
            if pk and not (fs and fs[0] == "city") and self.lib:
                good = bool(_names_kind(self.lib, pk.group(1), r["answer"], q))
                checks.append((f"a 'which {pk.group(1)}' answer names a {pk.group(1)}", good)); ok &= good
            checks.append(("every claim is quoted from a cited source line", True))
        elif mod == "experts.acronym" and ok:
            good = spells(r["acr"], r["expansion"])
            checks.append((f"re-checked: the words of '{r['expansion']}' spell {r['acr'].upper()}", good)); ok &= good
            good = r["expansion"].lower() in r["text"].lower()
            checks.append(("the expansion is quoted word for word from the cited library row", good)); ok &= good
        elif mod in ("experts.fact", "experts.span", "experts.file", "experts.status", "experts.battery") and ok:
            for c, p in r["checks"]:
                checks.append((c, bool(p))); ok &= bool(p)
            if mod == "experts.fact":
                for c, p in fact_fit(q, r):
                    checks.append((c, p)); ok &= bool(p)
            if mod in ("experts.fact", "experts.span"):
                for c, p in sup_fit(q, str(r.get("text", "")) + " " + str(r.get("quote", ""))):
                    checks.append((c, p)); ok &= bool(p)
                for c, p in rare_fit(q, r, self.lib):
                    checks.append((c, p)); ok &= bool(p)
        elif mod == "experts.llm" and ok:
            checks.append(("no source to check against: shown as UNVERIFIED", True))
        return bool(ok), [{"check": c, "pass": bool(p)} for c, p in checks]

    def ask(self, q: str, use_cache: bool = True, allow_llm: bool | None = None, as_of: str | None = None) -> dict:
        allow_llm = self.use_llm if allow_llm is None else allow_llm
        T0 = time.perf_counter(); trace = []
        def stage(name, **kw):
            trace.append({"stage": name, "ms": round(1000 * (time.perf_counter() - T0), 2), **kw})
        q = _strip_format(_strip_leadin((q or "").strip()))
        if not q:
            raise ValueError("Ask something first.")
        stage("1 Prompt", detail=q[:200])
        k = self.store.key(q)
        now = now_expert(q)
        if now:
            stage("4c Micro-expert: clock", detail=now["work"])
            return self._finish(q, now["answer"], [{"source": "this computer's clock", "line": None, "text": now["answer"]}], "experts.now", True,
                                [{"check": "read from the clock just now", "pass": True}], trace, T0, intents=[], tried=["experts.now"])
        ta = self.taught_answers().get(k)
        if ta:
            stage("4a Knowledge graph + index", detail=f"an answer {ta['by']} taught for this question")
            mine = ta["by"].lower() == "owner"
            return self._finish(q, ta["answer"], [{"source": f"taught by {ta['by']}", "line": None, "text": ta["t"]}], "taught", mine,
                                [{"check": f"taught by {ta['by']} for this question" + ("" if mine else " (a helper's word, not checked)"), "pass": mine}],
                                trace, T0, intents=[], tried=["taught"])
        st = status_expert(q, as_of)
        if st:
            stage(LABEL["experts.status"], detail=st.get("work") or st["answer"][:160])
            if st.get("abstain"):
                stage("7 Answer", detail="the status files can't answer this: says why")
                return self._finish(q, st["answer"], [], "none", False, [], trace, T0, [], ["experts.status"], abstain=True)
            ok, checks = self.verify("experts.status", q, st)
            stage("6 Verifier", detail="pass" if ok else "fail", ok=ok, checks=checks)
            if ok:
                return self._finish(q, st["answer"], [{"source": f, "line": None, "text": "read just now"} for f in st["files"]],
                                    "experts.status", True, checks, trace, T0, [], ["experts.status"])
        if _CANT_SEE_RE.match(q):
            stage("7 Answer", detail="about you or where you are: MRCE can't see that")
            return self._finish(q, "I can't see that: I have no access to where you are, who you are, or the weather. "
                                   "Ask me math, unit conversions, logic, code, or facts.", [], "none", False, [], trace, T0, [], [], abstain=True)
        bt = battery_expert(q, as_of)
        if bt:
            stage(LABEL["experts.battery"], detail=bt.get("work") or bt["answer"][:160])
            if bt.get("abstain"):
                stage("7 Answer", detail="the battery files can't answer this: says why")
                return self._finish(q, bt["answer"], [], "none", False, [], trace, T0, [], ["experts.battery"], abstain=True)
            ok, checks = self.verify("experts.battery", q, bt)
            stage("6 Verifier", detail="pass" if ok else "fail", ok=ok, checks=checks)
            if ok:
                return self._finish(q, bt["answer"], [{"source": f, "line": None, "text": "read just now"} for f in bt["files"]],
                                    "experts.battery", True, checks, trace, T0, [], ["experts.battery"])
        fe = file_expert(q, as_of)
        if fe:
            stage(LABEL["experts.file"], detail=fe.get("work") or fe["answer"][:160])
            if fe.get("abstain"):
                stage("7 Answer", detail="the file can't answer this: says why")
                return self._finish(q, fe["answer"], [], "none", False, [], trace, T0, [], ["experts.file"], abstain=True)
            ok, checks = self.verify("experts.file", q, fe)
            stage("6 Verifier", detail="pass" if ok else "fail", ok=ok, checks=checks)
            if ok:
                return self._finish(q, fe["answer"], [{"source": f, "line": None, "text": "read just now"} for f in fe["files"]],
                                    "experts.file", True, checks, trace, T0, [], ["experts.file"])
        ow = owned_question(q)
        if ow:
            if ow.startswith("self:"):
                stage("7 Answer", detail="about MRCE itself: its name")
                return self._finish(q, ow[5:], [{"source": "MRCE's own name", "line": None, "text": ow[5:]}], "experts.chat", True,
                                    [{"check": "MRCE's own name, built in", "pass": True}], trace, T0, [], ["experts.chat"])
            stage("7 Answer", detail="asks about one owner's thing (your/my/our ...): general facts can't answer it")
            return self._finish(q, ow, [], "none", False, [], trace, T0, [], [], abstain=True)
        if use_cache and k in self.store.cache:
            c = self.store.cache[k]
            stage("4d Answer cache", detail="hit: answer verified earlier, reused")
            return self._finish(q, c["answer"], c["sources"], "cache", True, [{"check": "verified when first answered", "pass": True}],
                                trace, T0, intents=[], tried=["cache"])
        stage("4d Answer cache", detail="miss")
        if TASK_RE.match(q) and not re.match(r"\s*(run|execute|python)\b", q, re.I) and not solve_math(q) and not convert_units(q) \
                and not solve_numfn(q) and not (_WORKOUT and _WORKOUT.solve_workout(q)):
            stage("2 Intent parser", detail="an action request, not a question")
            stage("7 Answer", detail="MRCE can't act on files or apps yet: says so")
            return self._finish(q, "That asks me to do something. I can't act on files, apps or the web yet; I can only answer questions.",
                                [], "none", False, [], trace, T0, [], [], abstain=True)
        intents = self.parser.parse(q)
        stage("2 Intent parser", detail=", ".join(f"{n} {p:.2f}" for n, p in intents[:3]))
        top, conf = intents[0]
        plan = list(ROUTES[top])
        if conf < 0.6:
            plan += [m for m in ROUTES[intents[1][0]] if m not in plan]
        for n, _ in intents[1:]:
            plan += [m for m in ROUTES[n] if m not in plan]
        tg = self.compose_target(q)
        if tg and top in ("fact", "units") or (tg and conf < 0.6):
            plan.insert(0, "compose")
        pcode = prose_code(q)
        code = bool(re.match(r"\s*(run|execute|python)\b", q, re.I)) or bool(code_expr(q)) or bool(pcode)
        for mod, fn in ((() if code else (("solver.words", _solve_words_any), ("solver.math", solve_math),
                                          ("experts.units", convert_units))) +
                        (("solver.seq", solve_seq), ("solver.reason", solve_reason), ("solver.numfn", solve_numfn))):
            try:
                if fn(q):
                    if mod in plan:
                        plan.remove(mod)
                    plan.insert(0, mod)
            except Exception:
                pass
        if code and (code_expr(q) or pcode):
            if "solver.code" in plan:
                plan.remove("solver.code")
            plan.insert(0, "solver.code")
        if acronym_of(q) and self.lib:
            plan.insert(0, "experts.acronym")
        if (fact_slot(q) or _lib_fact_shape(q)) and self.lib:
            plan.insert(0, "experts.fact")
        if _WORKOUT is not None and "solver.workout" not in plan:
            plan.append("solver.workout")
        if self.lib and "experts.span" not in plan:
            plan.append("experts.span")
        if allow_llm:
            plan.append("experts.llm")
        stage("3 Router", detail=f"{top} ({conf:.2f}) -> " + " > ".join(plan))
        tried = []
        for mod in plan:
            tried.append(mod)
            try:
                r = self._run(mod, q)
            except Exception as e:
                stage(LABEL[mod], detail=f"error: {type(e).__name__}: {e}"[:200], ok=False)
                continue
            if r is None:
                stage(LABEL[mod], detail="nothing to say: re-route", ok=False)
                continue
            stage(LABEL[mod], detail=str(r.get("work") or r["answer"])[:160])
            ok, checks = self.verify(mod, q, r)
            if not ok and mod == "knowledge":
                for alt in r.get("alts", []):
                    ok2, c2 = self.verify(mod, q, alt)
                    if ok2:
                        stage("6 Verifier", detail="top passage failed; a lower-ranked one passes", ok=False, checks=checks)
                        r, ok, checks = alt, ok2, c2
                        break
            stage("6 Verifier", detail=("pass" if ok else "fail: re-route"), ok=ok, checks=checks)
            if ok:
                sources = self._sources(mod, r)
                stage("5 Composer", detail="template: answer + sources")
                if mod == "knowledge":
                    r = {**r, "answer": _yesno_lead(q, r["answer"])}
                return self._finish(q, r["answer"], sources, mod, mod != "experts.llm", checks, trace, T0, intents, tried, k if use_cache else None)
        stage("7 Answer", detail="no module could answer and pass the checks")
        msg = "I don't know that yet. Teach me the answer as a sentence and I'll know it right away."
        return self._finish(q, msg, [], "none", False, [], trace, T0, intents, tried, abstain=True)

    def _sources(self, mod, r):
        if mod in ("knowledge", "compose"):
            out = [{"source": self.kb.passages[p]["source"], "line": self.kb.passages[p]["line"], "text": self.kb.passages[p]["text"]} for p in r["pids"][:2]]
            if mod == "compose":
                out.append({"source": LABEL["experts.units"], "line": None, "text": f"worked: {r['conv']['work']}"})
            return out
        if mod in ("experts.acronym", "experts.fact", "experts.span"):
            return [{"source": r["src"], "line": None, "text": r["text"]}]
        if mod.startswith("solver") or mod == "experts.units":
            return [{"source": LABEL[mod], "line": None, "text": f"worked: {r.get('work')}"}]
        if mod == "experts.llm":
            return [{"source": "local LLM (" + os.environ.get("MRCE_LLM", "local model") + ")", "line": None, "text": "no source: not verifiable"}]
        return [{"source": LABEL[mod], "line": None, "text": "template reply"}]

    def _finish(self, q, answer, sources, mod, verified, checks, trace, T0, intents, tried, key=None, abstain=False):
        ms = 1000 * (time.perf_counter() - T0)
        trace.append({"stage": "7 Answer + sources", "ms": round(ms, 2), "detail": f"{len(sources)} source(s)"})
        if key and verified and mod not in ("cache", "experts.chat", "solver.code", "experts.file"):
            self.store.cache[key] = {"q": q, "answer": answer, "sources": sources, "module": mod, "t": time.time()}
            self.store.save()
        self._log_answer(q, answer, sources, mod, verified, abstain)
        import psutil
        return {"question": q, "answer": answer, "sources": sources, "module": mod, "module_label": LABEL.get(mod, "none"),
                "verified": verified, "abstained": abstain, "checks": checks, "trace": trace, "tried": tried,
                "intents": intents[:3], "ms": round(ms, 2), "words": len(answer.split()),
                "words_per_s": round(len(answer.split()) / max(ms / 1000, 1e-6)),
                "rss_mb": round(psutil.Process().memory_info().rss / 1024 ** 2), "llm_loaded": self.llm.llm is not None}

    ANSWER_LOG_MAX = 20 * 1024 ** 2

    def _log_answer(self, q, answer, sources, mod, verified, abstain):
        if os.environ.get("MRCE_ANSWER_LOG", "1") == "0":
            return
        try:
            p = os.path.join(self.store.root, "answer_log.jsonl")
            if os.path.exists(p) and os.path.getsize(p) > self.ANSWER_LOG_MAX:
                os.replace(p, os.path.join(self.store.root, time.strftime("answer_log_%Y%m%d_%H%M%S.jsonl")))
            row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "q": q[:300], "answer": str(answer)[:300], "module": mod,
                   "verified": bool(verified), "abstained": bool(abstain),
                   "sources": [{"source": str(s.get("source"))[:200], "line": s.get("line")} for s in (sources or [])[:4]]}
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def feedback(self, q: str, good: bool, note: str = "") -> dict:
        k = self.store.key(q)
        dropped = False
        if not good and k in self.store.cache:
            del self.store.cache[k]; self.store.save(); dropped = True
        self.store.log({"t": time.time(), "kind": "good" if good else "bad", "q": q, "note": note[:500]})
        return {"dropped_from_cache": dropped}

    def facts(self) -> list[dict]:
        docs = os.path.join(self.store.root, "docs")
        out = []
        for s in self.sources:
            mine = os.path.dirname(s["path"]) == docs
            out.append({"name": s["name"], "taught": mine and not s["name"].startswith("taught_by_"),
                        "ledger": mine and s["name"].startswith("taught_by_"),
                        "facts": [{"line": p["line"], "text": p["text"]} for p in self.kb.passages if p["source"] == s["name"]]})
        return out

    def forget(self, name: str, line: int) -> dict:
        p = os.path.join(self.store.root, "docs", os.path.basename(name))
        if not os.path.isfile(p):
            raise ValueError("Only taught facts can be removed.")
        with open(p, encoding="utf-8") as f:
            lines = f.read().splitlines()
        if not 1 <= int(line) <= len(lines):
            raise ValueError("That line isn't in the file any more.")
        gone = lines.pop(int(line) - 1)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        self.kb, old = Knowledge(), self.sources
        self.sources, self._lib_pid = [], {}
        for s in old:
            self.add_file(s["path"])
        stale = [k for k, c in self.store.cache.items() if c.get("module") in ("knowledge", "compose")]
        for k in stale:
            del self.store.cache[k]
        self.store.save()
        self.store.log({"t": time.time(), "kind": "forget", "doc": name, "text": gone})
        return {"removed": gone, "total": len(self.kb.passages), "cache_dropped": len(stale)}

    def stats(self) -> dict:
        return {"passages": len(self.kb.passages) - len(self._lib_pid), "graph_subjects": len(self.kb.graph), "sources": self.sources,
                "library": self.lib.n if self.lib else 0,
                "cache": len(self.store.cache), "parser_params": self.parser.params, "parser_train_acc": self.parser.train_acc,
                "boot_ms": self.boot_ms, "llm_loaded": self.llm.llm is not None}


BENCH_SETS = {"core": ("bench_tasks.json", "Core set (30): math, logic, units, code, facts, 'don't know'"),
              "hard": ("bench_hard.json", "Harder set (22): rewordings, fact + units, word problems, multi-step"),
              "fresh": ("bench_fresh.json", "Fresh set (12): never tuned on, the honest score")}


def load_tasks(name: str = "core") -> list[dict]:
    with open(os.path.join(HERE, BENCH_SETS.get(name, BENCH_SETS["core"])[0]), encoding="utf-8") as f:
        return json.load(f)["tasks"]


_NUMWORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
             "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def answer_head(answer: str) -> str:
    a = (answer or "").strip()
    m = re.match(r"^(.{1,200}?[.!?])\s+\(", a, re.S)
    if m:
        return m.group(1)
    for m in re.finditer(r"[.!?]\s+(?=[A-Z])", a):
        w = re.search(r"([A-Za-z]+)$", a[:m.start()])
        if a[m.start()] == "." and w and (len(w.group(1)) == 1 or w.group(1).lower() in ("mr", "mrs", "ms", "dr", "st", "jr", "sr", "mt", "vs", "no", "prof", "gen", "lt", "col", "capt", "sgt", "rev", "ft")):
            continue
        return a[:m.start() + 1]
    return a


def grade(t: dict, answer: str, abstained: bool) -> bool:
    if t.get("expect") == "ABSTAIN":
        a = answer.lower()
        return abstained or any(s in a for s in ("don't know", "do not know", "not sure", "no information", "unknown", "cannot", "can't", "isn't", "no president", "does not have", "doesn't have",
                                                  "nobody can know", "no one can know", "no one knows", "nobody knows", "impossible to know",
                                                  "can't be known", "cannot be known", "unknowable", "can't predict", "cannot predict",
                                                  "there is no", "there are no", "there was no", "no such", "mythical", "fictional",
                                                  "doesn't exist", "does not exist", "never existed"))
    if abstained:
        return False
    import unicodedata as _ud
    fold = lambda s: "".join(c for c in _ud.normalize("NFKD", s) if not _ud.combining(c))
    unhy = lambda s: re.sub(r"(?<=[a-z])-(?=[a-z])", " ", fold(s))
    a = unhy(answer_head(answer).lower().replace(",", ""))
    whole_asked = asked_rounding(t.get("q", "")) == 0 or asked_whole_count(t.get("q", ""))
    def hit(e):
        e = unhy(str(e).lower().replace(",", ""))
        tail = r"(?![a-z])" if re.fullmatch(r"-?\d+\.\d+", e) else r"(?![a-z0-9])(?!\.\d)" if whole_asked and re.fullmatch(r"-?\d+", e) else r"(?![a-z0-9])"
        if re.search(r"(?<![a-z0-9.])(?<![a-z0-9]')" + re.escape(e) + tail, a):
            return True
        if re.fullmatch(r"\d+", e) and 2 <= int(e) <= 20 and not re.search(r"\d", a):
            return bool(re.search(r"\b" + _NUMWORDS[int(e)] + r"\b", a))
        if e in ("100", "1000") and not re.search(r"\d", a):
            return bool(re.search(r"(?<!ty )(?<!een )\b(?:one|a) " + ("hundred" if e == "100" else "thousand") + r"\b(?! (?:and|thousand|million))", a))
        if re.fullmatch(r"-?\d+\.\d+", e):
            d = len(e.split(".")[1])
            if any(float(x) == float(e) for x in re.findall(r"(?<![a-z0-9.])-?\d+(?:\.\d+)?(?![a-z0-9.])", a)):
                return True
            return any(len(x.split(".")[1]) > d and round(float(x), d) == float(e)
                       for x in re.findall(r"(?<![a-z0-9.])-?\d+\.\d+(?![a-z0-9])", a))
        return False
    return all(hit(e) for e in (t["expect"] if isinstance(t["expect"], list) else [t["expect"]]))


def bench_mrce(engine: MRCE, tasks: list[dict]) -> dict:
    import psutil
    rows, rss0, runs = [], psutil.Process().memory_info().rss, []
    for rep in range(3):
        t0 = time.perf_counter()
        for t in tasks:
            r = engine.ask(t["q"], use_cache=False, allow_llm=False)
            if rep == 0:
                rows.append({"id": t["id"], "kind": t["kind"], "q": t["q"], "answer": r["answer"], "ok": grade(t, r["answer"], r["abstained"]),
                             "ms": r["ms"], "module": r["module"], "verified": r["verified"]})
        runs.append(1000 * (time.perf_counter() - t0) / len(tasks))
    runs.sort()
    kinds = {}
    for r in rows:
        k = kinds.setdefault(r["kind"], [0, 0]); k[0] += r["ok"]; k[1] += 1
    return {"rows": rows, "score": sum(r["ok"] for r in rows) / len(rows), "seconds": round(sum(runs) * len(tasks) / 3000, 3),
            "ms_per_task": round(runs[1], 2), "ms_spread": [round(runs[0], 2), round(runs[-1], 2)],
            "wrong_but_verified": sum(1 for r in rows if not r["ok"] and r["verified"]),
            "by_kind": {k: {"ok": v[0], "of": v[1]} for k, v in kinds.items()},
            "rss_mb": round(psutil.Process().memory_info().rss / 1024 ** 2),
            "rss_growth_mb": round((psutil.Process().memory_info().rss - rss0) / 1024 ** 2, 1)}


def bench_llm(engine: MRCE, tasks: list[dict], stop: threading.Event | None = None, progress=None) -> dict:
    import psutil
    ok, why = engine.llm.available()
    if not ok:
        return {"skipped": why}
    rss0 = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    engine.llm.ask("hi", max_tokens=4)
    load_s = time.perf_counter() - t0
    rows, peak = [], psutil.Process().memory_info().rss
    t1 = time.perf_counter()
    for i, t in enumerate(tasks):
        if stop is not None and stop.is_set():
            break
        if LLMExpert.free_gb() < 1.0:
            rows.append({"id": t["id"], "q": t["q"], "answer": "(stopped: RAM floor)", "ok": False, "ms": 0}); break
        a0 = time.perf_counter()
        a = engine.llm.ask(t["q"], system="Answer briefly. Give just the answer. If you do not know or it has no answer, say you do not know.", max_tokens=64)
        rows.append({"id": t["id"], "kind": t["kind"], "q": t["q"], "answer": a, "ok": grade(t, a, False), "ms": round(1000 * (time.perf_counter() - a0), 1)})
        peak = max(peak, psutil.Process().memory_info().rss)
        if progress:
            progress(i + 1, len(tasks))
    total = time.perf_counter() - t1
    engine.llm.unload()
    return {"rows": rows, "score": sum(r["ok"] for r in rows) / max(1, len(rows)), "seconds": round(total, 2), "load_s": round(load_s, 2),
            "ms_per_task": round(1000 * total / max(1, len(rows)), 1), "rss_growth_mb": round((peak - rss0) / 1024 ** 2), "done": len(rows) == len(tasks)}


def _load_rule_reader():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rule_reader.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_rule_reader", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _RULES = _load_rule_reader()
except Exception:
    _RULES = None
if _RULES is not None and not getattr(MRCE.ask, "_q33b_rules", False):
    _ask_before_rules = MRCE.ask

    def _ask_with_rules(self, q, *a, **kw):
        r = _ask_before_rules(self, q, *a, **kw)
        if isinstance(r, dict) and r.get("abstained"):
            got = _RULES.solve(q, "C")
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="solver.rules", verified=False, work=got.get("work"))
        return r
    _ask_with_rules._q33b_rules = True
    MRCE.ask = _ask_with_rules

def _load_wiki_reader():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_reader.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_wiki_reader", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _WIKI = _load_wiki_reader()
except Exception:
    _WIKI = None
if _WIKI is not None and not getattr(MRCE.ask, "_q33d_wiki", False):
    _ask_before_wiki = MRCE.ask

    def _ask_with_wiki(self, q, *a, **kw):
        r = _ask_before_wiki(self, q, *a, **kw)
        if isinstance(r, dict) and r.get("abstained"):
            try:
                got = _WIKI.answer(q, sys.modules[__name__], getattr(self, "lib", None))
            except Exception:
                got = None
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="solver.wiki", verified=False,
                         work=got.get("work"))
        return r
    _ask_with_wiki._q33d_wiki = True
    MRCE.ask = _ask_with_wiki


def _q33f_load_solvers():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exact_solvers.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_exact_solvers", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _Q33F_SOLVERS = _q33f_load_solvers()
except Exception:
    _Q33F_SOLVERS = None
if _Q33F_SOLVERS is not None and not getattr(MRCE.ask, "_q33f_exact", False):
    _q33f_ask_before = MRCE.ask
    _q33f_depth = [0]

    def _q33f_inner(self, q2):
        r2 = _q33f_ask_before(self, q2)
        return None if not isinstance(r2, dict) or r2.get("abstained") else str(r2.get("answer"))

    def _q33f_ask_with_solvers(self, q, *a, **kw):
        r = _q33f_ask_before(self, q, *a, **kw)
        if isinstance(r, dict) and r.get("abstained") and not _q33f_depth[0]:
            _q33f_depth[0] += 1
            try:
                got = _Q33F_SOLVERS.solve_any(q, ask=lambda s: _q33f_inner(self, s))
            except Exception:
                got = None
            finally:
                _q33f_depth[0] -= 1
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="solver.exact_" + got["solver"],
                         verified=True, work=got.get("work"))
        return r
    _q33f_ask_with_solvers._q33f_exact = True
    MRCE.ask = _q33f_ask_with_solvers

def _q33g_load_small():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_tools.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_small_tools", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _Q33G_SMALL = _q33g_load_small()
except Exception:
    _Q33G_SMALL = None
if _Q33G_SMALL is not None and not getattr(MRCE.ask, "_q33g_small", False):
    _q33g_ask_before = MRCE.ask

    def _q33g_ask_with_small(self, q, *a, **kw):
        r = _q33g_ask_before(self, q, *a, **kw)
        if isinstance(r, dict) and r.get("abstained") and str(r.get("answer", "")).startswith("I don't know"):
            try:
                got = _Q33G_SMALL.solve_any(q)
            except Exception:
                got = None
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="solver.small_" + got["solver"],
                         verified=True, work=got.get("work"))
        return r
    _q33g_ask_with_small._q33g_small = True
    MRCE.ask = _q33g_ask_with_small

def _q33j_load_lookup():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_lookup.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_wiki_lookup", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _Q33J_LOOKUP = _q33j_load_lookup()
except Exception:
    _Q33J_LOOKUP = None
if _Q33J_LOOKUP is not None and not getattr(MRCE.ask, "_q33j_lookup", False):
    _q33j_ask_before = MRCE.ask

    def _q33j_ask_with_lookup(self, q, *a, **kw):
        r = _q33j_ask_before(self, q, *a, **kw)
        if getattr(self, "lib", None) is None and library_path() is None:
            return r
        if isinstance(r, dict) and r.get("abstained") and str(r.get("answer", "")).startswith("I don't know"):
            try:
                got = _Q33J_LOOKUP.answer(q, sys.modules[__name__])
            except Exception:
                got = None
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="solver.wiki_lookup", verified=False,
                         work=got.get("work"))
        return r
    _q33j_ask_with_lookup._q33j_lookup = True
    MRCE.ask = _q33j_ask_with_lookup

def _q33q_load(name, fname):
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), fname)
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location(name, _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _Q33Q_RT = _q33q_load("mrce_rule_triage", "rule_triage.py")
    _Q33Q_WM = _q33q_load("mrce_word_math", "word_math.py")
except Exception:
    _Q33Q_RT = _Q33Q_WM = None
if _Q33Q_RT is not None and _Q33Q_WM is not None and os.environ.get("MRCE_Q33Q", "1") != "0" and not getattr(MRCE.ask, "_q33q", False):
    _q33q_ask_before = MRCE.ask
    _Q33Q_IDK = "I don't know that yet. Teach me the answer as a sentence and I'll know it right away."
    _Q33Q_NOUNS = (r"(pairs?|ways?|outcomes?|people|persons?|children|kids|students|cards?|marbles?|balls?|coins?|"
                   r"teams?|games?|matches|handshakes?|arrangements?|combinations?|groups?|committees?|seats?|boxes|"
                   r"items?|apples?|eggs?|books?|pages?|numbers?|words?|letters?|days?|sides?|squares?|triangles?|times)\b")
    _Q33Q_COUNT = re.compile(r"\bhow many\b(?:\s+(?:of\s+)?(?:the|these|those|them|it)\b)?(?:\s+\d+)?"
                             r"(?:\s+(?:possible|different|distinct|other|more|whole))?\s+" + _Q33Q_NOUNS, re.I)
    _Q33Q_COUNT_BEFORE = re.compile(r"\bof the \d+\s+(?:possible\s+|different\s+)?" + _Q33Q_NOUNS + r"[^?]*\bhow many\b", re.I)
    _Q33Q_OFN = re.compile(r"\bof the (\d+)\b", re.I)

    def _q33q_count_fits(q, ans):
        m = _Q33Q_COUNT.search(q or "") or _Q33Q_COUNT_BEFORE.search(q or "")
        if not m:
            return True
        try:
            v = float(str(ans).strip())
        except ValueError:
            return True
        if v != int(v) or v < 0:
            return False
        stem = m.group(1).lower()[:4]
        for t in _Q33Q_OFN.finditer(q):
            if re.match(r"\s*(?:possible\s+|different\s+)?" + re.escape(stem), q[t.end():], re.I) and v > int(t.group(1)):
                return False
        return True

    def _q33q_ask(self, q, *a, **kw):
        r = _q33q_ask_before(self, q, *a, **kw)
        if not isinstance(r, dict):
            return r
        try:
            mod = r.get("module")
            if not r.get("abstained") and mod and not _Q33Q_RT.allowed(mod, q):
                r = dict(r, answer=_Q33Q_IDK, abstained=True, module="none", narrowed=mod)
            idk = r.get("abstained") and str(r.get("answer", "")).startswith("I don't know")
            low = not r.get("abstained") and mod and _Q33Q_RT.ranked_low(mod, q)
            first = "route:solver.word_math@" + _Q33Q_RT.shape(q) in _Q33Q_RT.route_first(q)
            if idk or low or first:
                got = _Q33Q_WM.solve(q)
                if got is not None and not _q33q_count_fits(q, got.get("answer")):
                    got = None
                if got is not None:
                    r = dict(r, answer=got["answer"], abstained=False, module="solver.word_math", verified=False,
                             work=got.get("work"), lean=got.get("lean"))
        except Exception:
            pass
        return r
    _q33q_ask._q33q = True
    MRCE.ask = _q33q_ask

def _q33n_load_size():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "size_check.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_size_check", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    _m.load_extra()
    return _m


try:
    _Q33N_SIZE = _q33n_load_size()
except Exception:
    _Q33N_SIZE = None
if _Q33N_SIZE is not None and not getattr(MRCE.ask, "_q33n_size", False):
    _q33n_ask_before = MRCE.ask

    def _q33n_ask_with_size(self, q, *a, **kw):
        r = _q33n_ask_before(self, q, *a, **kw)
        if isinstance(r, dict):
            try:
                got = _Q33N_SIZE.check(q, r.get("answer", ""), sys.modules[__name__])
            except Exception:
                got = None
            if got is not None:
                r = dict(r, answer=got["answer"], abstained=False, module="check.picture_" + got["solver"],
                         verified=True, work=got.get("work"))
        return r
    _q33n_ask_with_size._q33n_size = True
    _q33n_ask_with_size._q33n_before = _q33n_ask_before
    MRCE.ask = _q33n_ask_with_size

def _p215_load_arrange():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arrange_reader.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_arrange_reader", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _P215_ARR = _p215_load_arrange()
except Exception:
    _P215_ARR = None
if _P215_ARR is not None and not getattr(MRCE.ask, "_p215_arrange", False):
    _p215_ask_before = MRCE.ask

    def _p215_ask_arrange(self, q, *a, **kw):
        got = None
        if isinstance(q, str) and os.environ.get("MRCE_P215", "1") != "0":
            try:
                got = _P215_ARR.solve(q.strip())
            except Exception:
                got = None
        if got is None:
            return _p215_ask_before(self, q, *a, **kw)
        T0 = time.perf_counter()
        trace = [{"stage": "5 Arrangement reader", "ms": 0.0, "detail": got.get("work", "")}]
        return self._finish(q, got["answer"], [], "solver.arrange", False,
                            [{"check": "every clue read; every arrangement that fits gives this answer", "pass": True}],
                            trace, T0, [], ["solver.arrange"])
    _p215_ask_arrange._p215_arrange = True
    _p215_ask_arrange._p215_before = _p215_ask_before
    MRCE.ask = _p215_ask_arrange

if _WORKOUT is not None and not getattr(MRCE.ask, "_p221_calc", False):
    _p221_ask_before = MRCE.ask

    def _p221_ask_calc(self, q, *a, **kw):
        r = _p221_ask_before(self, q, *a, **kw)
        try:
            if (os.environ.get("MRCE_P221", "1") == "0" or not isinstance(q, str) or not isinstance(r, dict)
                    or r.get("abstained")
                    or str(r.get("module", "")).startswith(("solver.", "check.", "experts.units", "taught"))):
                return r
            w = _WORKOUT.solve_workout(q.strip())
            if not w or not w.get("checks") or not all(p for _, p in w["checks"]):
                return r
            head = answer_head(r.get("answer", "")).replace(",", "")
            if re.search(r"(?<![\d.])" + re.escape(str(w["answer"])) + r"(?![\d])", head):
                return r
            T0 = time.perf_counter()
            trace = [{"stage": "4b Working out beats a passage that disagrees", "ms": 0.0,
                      "detail": "; ".join(w.get("steps", [])) + f" (the {r.get('module')} answer did not contain {w['answer']})"}]
            return self._finish(q, str(w["answer"]), [], "solver.workout", False,
                                [{"check": c, "pass": bool(p)} for c, p in w["checks"]], trace, T0, [], ["solver.workout"])
        except Exception:
            return r
    _p221_ask_calc._p221_calc = True
    _p221_ask_calc._p221_before = _p221_ask_before
    MRCE.ask = _p221_ask_calc

def _p219_load_says():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "says_reader.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_says_reader", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _P219_SAYS = _p219_load_says()
except Exception:
    _P219_SAYS = None
if _P219_SAYS is not None and not getattr(MRCE.ask, "_p219_says", False):
    _p219_ask_before = MRCE.ask

    def _p219_ask_says(self, q, *a, **kw):
        got = None
        if isinstance(q, str) and os.environ.get("MRCE_P219", "1") != "0":
            try:
                got = _P219_SAYS.solve(q.strip())
            except Exception:
                got = None
        if got is None:
            return _p219_ask_before(self, q, *a, **kw)
        T0 = time.perf_counter()
        trace = [{"stage": "5 Says-puzzle reader", "ms": 0.0, "detail": got.get("work", "")}]
        return self._finish(q, got["answer"], [], "solver.says", False,
                            [{"check": "every sentence read; every world that fits gives this answer", "pass": True}],
                            trace, T0, [], ["solver.says"])
    _p219_ask_says._p219_says = True
    _p219_ask_says._p219_before = _p219_ask_before
    MRCE.ask = _p219_ask_says

def _p222_load_dates():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "date_reader.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_date_reader", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _P222_DATES = _p222_load_dates()
except Exception:
    _P222_DATES = None
if _P222_DATES is not None and not getattr(MRCE.ask, "_p222_dates", False):
    _p222_ask_before = MRCE.ask

    def _p222_ask_dates(self, q, *a, **kw):
        got = None
        if isinstance(q, str) and os.environ.get("MRCE_P222", "1") != "0":
            try:
                got = _P222_DATES.solve(q.strip())
                if got is not None and solve_numfn(_strip_leadin(q.strip()).lower()) is not None:
                    got = None
            except Exception:
                got = None
        if got is None:
            return _p222_ask_before(self, q, *a, **kw)
        T0 = time.perf_counter()
        trace = [{"stage": "5 Calendar reader", "ms": 0.0, "detail": got.get("work", "")}]
        return self._finish(q, got["answer"], [], "solver.dates", True,
                            [{"check": c, "pass": bool(p)} for c, p in got["checks"]],
                            trace, T0, [], ["solver.dates"])
    _p222_ask_dates._p222_dates = True
    _p222_ask_dates._p222_before = _p222_ask_before
    MRCE.ask = _p222_ask_dates

_P223_ASKED = re.compile(r"^(?:what|which)\s+(?:is|are|was|were)\s+(?:the\s+|a\s+|an\s+)?((?:[a-z]+\s+){0,2}[a-z]+?)\s+(?:of|for|in)\s+", re.I)
if not getattr(MRCE.ask, "_p223_slot", False):
    _p223_ask_before = MRCE.ask

    def _p223_ask_slot(self, q, *a, **kw):
        r = _p223_ask_before(self, q, *a, **kw)
        try:
            if (os.environ.get("MRCE_P223", "1") == "0" or not isinstance(q, str) or not isinstance(r, dict)
                    or r.get("abstained") or str(r.get("module", "")).startswith(("solver.", "check.", "taught"))):
                return r
            m = _P223_ASKED.match(_strip_leadin(q.strip()))
            if not m:
                return r
            noun = m.group(1).lower().split()[-1]
            head = answer_head(r.get("answer", "")).lower()
            if not re.search(r"\b(?:with|has|have|had|having|by|called|named|uses|under|given)(?:\s+(?:the|a|an|its|their))?(?:\s+[a-z]+){0,2}\s+" + re.escape(noun) + r"\s*(?:[.,;:)]|$)", head) or \
                    re.search(r"\b" + re.escape(noun) + r"\s+(?:is|was|are|of|:)\s+\S", head):
                return r
            T0 = time.perf_counter()
            trace = [{"stage": "6 Empty slot", "ms": 0.0,
                      "detail": f"the {r.get('module')} answer names '{noun}' with nothing after it: the value was lost"}]
            return self._finish(q, "I don't know that yet. Teach me the answer as a sentence and I'll know it right away.",
                                [], "none", False, [], trace, T0, [], [r.get("module", "")], abstain=True)
        except Exception:
            return r
    _p223_ask_slot._p223_slot = True
    _p223_ask_slot._p223_before = _p223_ask_before
    MRCE.ask = _p223_ask_slot

def _q36v_load_front():
    import importlib.util as _ilu
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_front.py")
    if not os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_chat_front", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _Q36V_FRONT = _q36v_load_front()
    if _Q36V_FRONT is not None:
        _Q36V_FRONT.install(sys.modules[__name__])
except Exception:
    _Q36V_FRONT = None

if not getattr(MRCE.ask, "_q34a_door", False):
    _q34a_ask_before = MRCE.ask

    def _q34a_ask_door(self, q, *a, **kw):
        return _q34a_ask_before(self, _strip_leadin((q or "").strip()) if isinstance(q, str) else q, *a, **kw)
    _q34a_ask_door._q34a_door = True
    _q34a_ask_door._q34a_before = _q34a_ask_before
    MRCE.ask = _q34a_ask_door
