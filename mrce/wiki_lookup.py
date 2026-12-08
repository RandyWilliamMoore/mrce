import glob
import os
import re
import sqlite3
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
SIMPLE = os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'sources', 'simplewiki', 'wiki_fts.sqlite')
SHARDS = os.environ.get("MRCE_ENWIKI_SHARDS") or next(
    (p for p in (os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'sources', 'enwiki_fts'),
                 os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'enwiki_fts')) if glob.glob(os.path.join(p, "shard_*.sqlite"))), "")
MODEL = os.environ.get("MRCE_QA_MODEL") or os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'models', 'roberta-base-squad2')
FLOOR = 0.5
TOPK = 8

SUPER = {"hottest": ["hottest", "highest temperature", "warmest"], "coldest": ["coldest", "lowest temperature"],
         "largest": ["largest", "biggest"], "biggest": ["biggest", "largest"], "smallest": ["smallest"],
         "tallest": ["tallest", "highest"], "highest": ["highest", "tallest"], "longest": ["longest"],
         "deepest": ["deepest"], "most": ["most", "largest number"], "fastest": ["fastest"],
         "closest": ["closest", "nearest"], "nearest": ["nearest", "closest"], "oldest": ["oldest"]}
VERB = {"wrote": ["wrote", "written by", "author"], "painted": ["painted", "painting by"],
        "invented": ["invented", "inventor"], "discovered": ["discovered", "discovery"],
        "composed": ["composed", "composer"], "founded": ["founded", "founder"], "directed": ["directed", "director"],
        "built": ["built"], "designed": ["designed", "designer"], "called": ["called", "known as", "named"]}
STOPQ = {"what", "which", "who", "whom", "whose", "where", "when", "how", "is", "are", "was", "were", "the", "a", "an",
         "of", "in", "on", "to", "for", "does", "do", "did", "our", "by", "with", "at", "from", "and", "or", "that",
         "this", "name", "many", "much", "called", "known", "as", "its", "it", "has", "have", "had", "be", "there"}
_m = {}

IDLE_S = float(os.environ.get("MRCE_WL_IDLE_S", "120"))
_use_lock = threading.RLock()
_last_use = 0.0
_unloads = 0
_idle_thread = None

CHILD = os.environ.get("MRCE_WL_CHILD", "auto").strip().lower()
CHILD_START_S = float(os.environ.get("MRCE_WL_CHILD_START_S", "240"))
START_BACKOFF_S = float(os.environ.get("MRCE_WL_START_BACKOFF_S", "600"))


def _want_child():
    if CHILD in ("1", "yes", "true", "child"):
        return True
    if CHILD in ("0", "no", "false", "inproc"):
        return False
    return "torch" not in sys.modules


class _Child:

    def __init__(self):
        import json
        import subprocess
        self._json = json
        self._io = threading.Lock()
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   MRCE_WL_CHILD_IDLE_S=str(IDLE_S + 30 if IDLE_S > 0 else 0), PYTHONIOENCODING="utf-8")
        self.p = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "wl_reader_child.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env=env, text=True, encoding="utf-8", bufsize=1,
                                  creationflags=(0x08000000 | 0x4000) if os.name == "nt" else 0)
        first = self._line(CHILD_START_S)
        if not first or not first.get("ready"):
            self.close()
            if first and first.get("err") == "timeout":
                raise TimeoutError("wiki_lookup reader child: heavy slot did not open")
            raise RuntimeError("wiki_lookup reader child did not start: %r" % (first,))
        self.pid = self.p.pid

    def _line(self, timeout):
        box = []
        t = threading.Thread(target=lambda: box.append(self.p.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not box or not box[0]:
            return None
        return self._json.loads(box[0])

    def alive(self):
        return self.p.poll() is None

    def qa(self, question, context, max_len):
        with self._io:
            self.p.stdin.write(self._json.dumps({"q": question, "c": context, "n": max_len}) + "\n")
            self.p.stdin.flush()
            r = self._line(120)
        if r is None:
            self.close()
            raise RuntimeError("wiki_lookup reader child gave no answer")
        if "err" in r:
            raise RuntimeError("wiki_lookup reader child: " + r["err"])
        return r

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(10)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass


def _touch():
    global _last_use
    _last_use = time.monotonic()


def unload():
    global _unloads
    if "mdl" not in _m and "child" not in _m:
        return False
    if not _use_lock.acquire(blocking=False):
        return False
    try:
        ch = _m.pop("child", None)
        if ch is not None:
            ch.close()
            _unloads += 1
            return True
        mdl, tok = _m.pop("mdl", None), _m.pop("tok", None)
        if mdl is None:
            return False
        del mdl, tok
        import gc
        gc.collect()
        torch = _m.get("torch")
        if torch is not None and _m.get("dev") == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        _unloads += 1
        return True
    finally:
        _use_lock.release()


def _idle_loop():
    while True:
        time.sleep(min(5.0, max(0.5, IDLE_S / 4)))
        try:
            if IDLE_S > 0 and ("mdl" in _m or "child" in _m) and time.monotonic() - _last_use >= IDLE_S:
                unload()
        except Exception:
            pass


def _start_idle():
    global _idle_thread
    if IDLE_S > 0 and (_idle_thread is None or not _idle_thread.is_alive()):
        _idle_thread = threading.Thread(target=_idle_loop, name="mrce-wl-idle-unload", daemon=True)
        _idle_thread.start()


def _q(t):
    return '"' + t.replace('"', "") + '"'


def rewrites(q):
    low = q.lower()
    raw = re.findall(r"[a-z0-9]+", low)
    cw = [w for w in raw if w not in STOPQ and len(w) > 1]
    out = []
    if cw:
        out.append(" AND ".join(_q(w) for w in cw))
        out.append(" OR ".join(_q(w) for w in cw))
    for i in range(len(cw) - 1):
        out.append(_q(cw[i] + " " + cw[i + 1]) + (" AND " + " AND ".join(_q(w) for w in cw if w not in (cw[i], cw[i + 1]))
                                                  if len(cw) > 2 else ""))
    for w in cw:
        for alt in SUPER.get(w, []) + VERB.get(w, []):
            if alt != w:
                out.append(" AND ".join([_q(alt)] + [_q(x) for x in cw if x != w]))
    for n in re.findall(r"\b[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)*", q.strip()[1:]):
        out.append("title:" + _q(n.lower()))
    return list(dict.fromkeys(out))


def unknowable(q):
    low = q.lower()
    if re.search(r"\b(?:i|me|my|mine|am i|i'm|i've|you|your|yours)\b", low):
        return True
    if not_a_lookup(q):
        return True
    return bool(re.search(r"\b(?:will|tomorrow|tomorrow's|next (?:week|month|year|person|time))\b", low))


_REPLY_OPEN = re.compile(r"^\s*(?:yes|yeah|yep|yup|ok|okay|nope|no,|sure|now|go|do it|start|redo|replace|rename|"
                         r"redraw|fix|keep|continue|try again|lets|let's)\b", re.I)
_BARE_PRONOUN = re.compile(r"^\s*(?:wtf|what|where|who|how|why)(?:\s+the\s+\w+)?\s+(?:is|was|are|were|did|does)?\s*"
                           r"(?:it|he|she|they|him|her|them|this|that)\s*(?:man|dude|bro|now)?\s*[!?.]*\s*$", re.I)


def not_a_lookup(q):
    if _REPLY_OPEN.search(q):
        return True
    if _BARE_PRONOUN.search(q):
        return True
    if re.search(r"\b(?:we|we're|we've)\b", q.lower()) or re.search(r"\bus\b", q):
        return True
    if _STRING_Q.search(q) and _QUOTED.search(q):
        return True
    if _NUM_RUN.search(q):
        return True
    return bool(_CAL_Q.search(q))


_STRING_Q = re.compile(r"(?i)\b(?:letters?|vowels?|consonants?|spell(?:s|ed|ing)?|syllables?|characters?|palindromes?|anagrams?)\b")
_NUM_RUN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*,\s+-?\d+(?:\.\d+)?){2,}(?![\w.])")
_QUOTED = re.compile(r"['\"‘“][A-Za-z][A-Za-z\-]*['\"’”]")
_WD = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_CAL_Q = re.compile(r"(?i)\b(?:begins?|began|starts?|started|falls?|fell|ends?|ended) on an? " + _WD + r"\b|\bhow many " + _WD + r"s\b")


_ALIAS_ASK = re.compile(r"(?i)\b(?:born|birth|real|original|other|also known|nick ?name|known as|called|alias|maiden|full name|given name)\b")


def _article(lib, title, para):
    try:
        rows = lib.rows('title:"' + re.sub(r'["]', "", title) + '"', 60)
    except Exception:
        rows = []
    return para + " " + " ".join(x for _, t, x in rows if t == title and x != para)


def subject_alias(q, title, ctx, ans, lib=None):
    t = re.sub(r"\s*\(.*?\)", "", title).strip()
    if not t or not _name_in_q(q, t) or _ALIAS_ASK.search(q):
        return False
    a = ans.strip().strip(".,;:")
    if not a or a.lower() == t.lower():
        return False
    ea = re.escape(a)
    if lib is not None and a.lower() in ctx.lower():
        ctx = _article(lib, title, ctx)
    return bool(re.search(re.escape(t) + r"[^.]{0,40}\([^)]*\b" + ea + r"\b", ctx[:400])
                or re.search(r"(?i)\b(?:born|also known as|real name|birth name|original name|originally named|né|née)\s+"
                             r"(?:as\s+|was\s+|is\s+)?[\"“'‘]?" + ea + r"\b", ctx))


def _stem(w):
    return re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w


_ECHO_SKIP = {"by", "of", "and", "the", "to", "in", "on", "for", "with", "be", "been", "do", "does", "did",
              "would", "could", "should", "can", "i", "you", "it"}


def echoes_question(q, a):
    if re.search(r"\w\s+or\s+\w[^?]*\?\s*$", q):
        return False
    aw = [w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in STOPQ and w not in _ECHO_SKIP]
    if not aw:
        return False
    qs = {_stem(w) for w in re.findall(r"[a-z0-9]+", q.lower())}
    return all(_stem(w) in qs for w in aw)


class Lib:

    def __init__(self, paths, stop, use_or=True):
        self.cons = [sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False) for p in paths]
        self.stop = stop
        self.use_or = use_or

    def rows(self, match, k):
        if not self.use_or and " OR " in match:
            return []
        got = []
        for si, c in enumerate(self.cons):
            try:
                got += [(s, si * 10 ** 10 + rid, t, x) for rid, t, x, s in c.execute(
                    "select rowid, title, text, bm25(paras, 6.0, 1.0, 1.0) from paras where paras match ? "
                    "order by bm25(paras, 6.0, 1.0, 1.0) limit ?", (match, k))]
            except sqlite3.OperationalError:
                pass
        got.sort(key=lambda r: r[0])
        return [(rid, t, x) for _, rid, t, x in got[:k]]

    def base(self, q, k):
        raw = re.findall(r"[a-z0-9]+", q.lower())
        out, seen = [], set()

        def add(rows):
            for r in rows:
                if r[0] not in seen:
                    seen.add(r[0])
                    out.append(r)
        for n in (3, 2, 1):
            for i in range(len(raw) - n + 1):
                g = raw[i:i + n]
                if all(w in self.stop for w in g):
                    continue
                if not self.use_or and (g[0] in self.stop or g[-1] in self.stop):
                    continue
                t = " ".join(g)
                rows = [r for r in self.rows('title:"' + t + '"', 40)
                        if re.sub(r"\s*\(.*?\)", "", r[1]).lower() in (t, "the " + t)]
                ws = [w for w in raw if w not in self.stop and w not in g and len(w) > 2]
                rows.sort(key=lambda r: -sum(1 for w in ws if w in r[2].lower()))
                add(rows[:6])
        ws = list(dict.fromkeys(w for w in raw if w not in self.stop and len(w) > 1))
        if ws:
            add(self.rows((" OR " if self.use_or else " AND ").join(f'"{w}"' for w in ws), k))
        return out

    def search(self, q, k=TOPK):
        lists = [self.base(q, k)] + [self.rows(m, 20) for m in rewrites(q)]
        score, keep = {}, {}
        for L in lists:
            for rank, (rid, title, text) in enumerate(L):
                score[rid] = score.get(rid, 0.0) + 1.0 / (60 + rank)
                keep[rid] = (title, text)
        return [keep[r] for r in sorted(score, key=lambda r: -score[r])[:max(k, 15)]]


def _load(E):
    if "simple" not in _m:
        _m.update(simple=Lib([SIMPLE], E.STOP),
                  en=Lib(sorted(glob.glob(os.path.join(SHARDS, "shard_*.sqlite"))), E.STOP, use_or=False))
    if "mdl" in _m:
        return _m
    ch = _m.get("child")
    if ch is not None and ch.alive():
        return _m
    _m.pop("child", None)
    left = _m.get("start_failed_until", 0) - time.time()
    if left > 0:
        raise RuntimeError("wiki_lookup reader: last start failed (%s); next try in %d s" % (_m.get("start_error", "?"), left))
    try:
        if _want_child():
            _m["child"] = _Child()
            _start_idle()
        else:
            _load_model()
    except Exception as e:
        _m["start_failed_until"] = time.time() + START_BACKOFF_S
        _m["start_error"] = ("%s: %s" % (type(e).__name__, e))[:200]
        raise
    _m.pop("start_failed_until", None)
    return _m


def _load_model():
    if "mdl" not in _m:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import heavy
        with heavy.slot("mrce wiki_lookup qa", wait_s=60):
            _m.update(torch=torch, dev=dev, tok=AutoTokenizer.from_pretrained(MODEL),
                      mdl=AutoModelForQuestionAnswering.from_pretrained(MODEL).to(dev).eval())
        _start_idle()
    return _m


def qa(question, context, max_len=20):
    ch = _m.get("child")
    if ch is not None:
        if not ch.alive():
            _m.pop("child", None)
            _m["child"] = ch = _Child()
        try:
            return ch.qa(question, context, max_len)
        except (OSError, RuntimeError):
            if ch.alive():
                raise
            _m["child"] = ch = _Child()
            return ch.qa(question, context, max_len)
    return _qa_local(question, context, max_len)


def _qa_local(question, context, max_len=20):
    m = _m
    torch = m["torch"]
    enc = m["tok"](question, context, truncation="only_second", max_length=384, return_offsets_mapping=True,
                   return_tensors="pt")
    off = enc.pop("offset_mapping")[0].tolist()
    seq = enc.sequence_ids(0)
    with torch.no_grad():
        o = m["mdl"](**{k: v.to(m["dev"]) for k, v in enc.items()})
    st, en = o.start_logits[0].float().cpu(), o.end_logits[0].float().cpu()
    ctx = torch.tensor([s_ == 1 for s_ in seq])
    sc = st[:, None] + en[None, :]
    n = len(seq)
    ii = torch.arange(n)
    ok = ctx[:, None] & ctx[None, :] & (ii[None, :] >= ii[:, None]) & (ii[None, :] < ii[:, None] + max_len)
    sc = sc.masked_fill(~ok, -1e9)
    i, j = divmod(int(sc.argmax()), n)
    p = float(torch.softmax(st, 0)[i] * torch.softmax(en, 0)[j])
    return {"answer": context[off[i][0]:off[j][1]], "score": p, "margin": float(sc[i, j] - (st[0] + en[0]))}


def windows(text, n=1200):
    if len(text) <= n:
        return [text]
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if cur and len(cur) + len(s) > n:
            parts.append(cur)
            cur = ""
        cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return parts


def other_thing(q, title):
    names = re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*", q.strip())
    if not names:
        return False
    tl = title.lower()
    qw = set(re.findall(r"[a-z0-9]+", q.lower()))
    for n in names:
        nl = n.lower()
        if nl in STOPQ or tl == nl or not re.search(r"(?<![a-z0-9])" + re.escape(nl) + r"(?![a-z0-9])", tl):
            continue
        extra = [w for w in re.findall(r"[a-z0-9]+", tl) if w not in qw and w not in STOPQ]
        if extra and _q34u("GU") and _about(nl, tl, extra):
            continue
        if extra:
            return True
    return False


def _q34u(part):
    return os.environ.get("MRCE_Q34U") == "1" and os.environ.get("MRCE_Q34U_" + part, "1") != "0"


def _about(nl, tl, extra):
    if re.search(r"(?<![a-z0-9])(?:of|in)\s+(?:[a-z0-9'-]+\s+){0,2}" + re.escape(nl) + r"(?![a-z0-9])", tl):
        return True
    return all(re.search(r"[0-9]", w) for w in extra)


def says_relation(q, ctx, ans, title=""):
    m = re.search(r"\b([a-z]+)\s+of\s+(?:the\s+)?[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\s*\??\s*$", q.strip())
    if not m or m.group(1) in STOPQ:
        return True
    rel = m.group(1)
    i = ctx.find(ans)
    if i < 0:
        return True
    a = max(ctx.rfind(". ", 0, i), ctx.rfind("\n", 0, i)) + 1
    b = ctx.find(". ", i + len(ans))
    sent = ctx[a:b if b > 0 else len(ctx)]
    stem = rel[:-1] if rel.endswith("s") and len(rel) > 4 else rel
    name = re.search(r"of\s+(?:the\s+)?([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)\s*\??\s*$", q.strip()).group(1)
    if _q34u("GU") and re.fullmatch(re.escape(stem) + r"\w*\s+of\s+(?:the\s+)?" + re.escape(name), title.strip(), re.I):
        return True
    if stem not in sent.lower():
        return False
    for k in re.finditer(re.escape(name), sent):
        if not re.match(r"\s+[A-Z]", sent[k.end():]) and not re.search(r"[A-Z][\w'-]*\s+$", sent[:k.start()]):
            return True
    return False


def _guard_log(q, title, r):
    p = os.environ.get("MRCE_GUARD_LOG")
    if p:
        import json
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"q": q, "title": title, "answer": r["answer"], "p": round(r["score"], 3)}) + "\n")


AG_FLOOR = 0.7


def _q36i(part):
    return os.environ.get("MRCE_Q36I") == "1" and os.environ.get("MRCE_Q36I_" + part, "1") != "0"


NUMWORD = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                            "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUM_RE = r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|dozen)\b"


def _key(a):
    w = re.findall(r"[a-z0-9]+", a.lower())
    if _q36i("N"):
        w = [NUMWORD.get(x, x) for x in w]
    while w and w[0] in ("the", "a", "an"):
        w = w[1:]
    return " ".join(w)


def _qtype(q):
    ql = q.lower()
    if re.search(r"\bhow (?:many|much)\b", ql):
        return "count"
    if re.search(r"\b(?:which|what) (?:country|nation)\b|\bin which country\b", ql):
        return "country"
    return ""


def _type_ok(qt, ans):
    a = ans.strip()
    if qt == "count":
        return bool(re.search(r"[0-9]", a) or re.search(NUM_RE, a.lower()))
    if qt == "country":
        return not re.search(r"(?i)(?:ian|ese|ish|can)$", a)
    return True


def _words(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def _on_subject(q, r, k, part):
    t = _words(re.sub(r"\s*\(.*?\)", "", r.get("title", "")))
    if not t:
        return False
    if part == "q":
        return f" {t} " in f" {_words(q)} "
    return f" {t} " in f" {k} " or (bool(k) and f" {k} " in f" {_words(r.get('title', ''))} ")


def _q36n(part):
    return os.environ.get("MRCE_Q36N") == "1" and os.environ.get("MRCE_Q36N_" + part, "1") != "0"


LIBRARY = os.environ.get("MRCE_LIBRARY", os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'library', 'library.sqlite'))
QSTOP = set("the a an of in on at to for and or is are was were be by with from as that this which what who whom whose how "
            "its it his her their called known main mainly most".split())
QVERB = set("do does did has have had can could will would may might mainly used called known made makes sealed played "
            "worth responsible means says makes describe describes".split())
GENERIC_HEAD = set("animal thing person man woman one name word term type kind size number place year color colour part way".split())
_GLOSS = {}


def _head(q):
    m = re.search(r"\b(?:which|what) (?:is |was |are |were )?(?:the )?(?:main |chief |primary |largest |most common )?([a-z' ]+)", q.lower())
    if not m:
        return ""
    ws = []
    for w in m.group(1).split():
        poss = w.endswith("'s")
        w = w[:-2] if poss else w
        if not ws and (w in NUMWORD or "-" in w):
            continue
        if w in QSTOP or w in QVERB or (ws and len(w) > 4 and w.endswith("ed")):
            break
        ws.append(w)
        if poss or len(ws) == 3:
            break
    h = ws[-1] if ws else ""
    return "" if h in GENERIC_HEAD else h


def _gloss(ans):
    k = _key(ans)
    if k in _GLOSS:
        return _GLOSS[k]
    out = ""
    if LIBRARY and os.path.isfile(LIBRARY):
        db = sqlite3.connect(f"file:{LIBRARY}?mode=ro", uri=True)
        try:
            for t in (k, k.split()[-1] if k else ""):
                if t:
                    out = " ".join(r[0] for r in db.execute("select text from facts where lower(title) = ? limit 4", (t,)).fetchall())
                    if out:
                        break
        finally:
            db.close()
    _GLOSS[k] = out.lower()
    return _GLOSS[k]


def _head_ok(q, ans):
    h = _head(q)
    g = _gloss(ans) if h else ""
    if not h or not g:
        return True
    stem = h[:-1] if h.endswith("s") else h
    return bool(re.search(r"\b" + re.escape(stem) + r"(?:s|es)?\b", g))


def _name_in_q(q, t):
    m = re.search(r"(?i)\b" + r"\W+".join(map(re.escape, t.split())) + r"\b", q)
    return bool(m) and all(w[:1].isupper() or w[:1].isdigit() for w in re.findall(r"\w+", m.group(0)))


def _note_ok(q, title):
    m = re.search(r"\((.*?)\)", title)
    if not m:
        return True
    qw = set(_words(q).split())
    if "u s" in _words(q):
        qw.add("us")
    nw = [w for w in _words(m.group(1)).split() if w not in QSTOP and len(w) >= 3]
    return any(w in qw or (w.endswith("s") and w[:-1] in qw) for w in nw)


def _a_ok(q, r, k, riv, rs):
    if r["score"] < FLOOR:
        return False
    inq = _on_subject(q, r, k, "q") and rs < 0.5
    ina = _on_subject(q, r, k, "a") and not riv
    if _q36n("T1h") and inq:
        t = _words(re.sub(r"\s*\(.*?\)", "", r.get("title", "")))
        if not (len(t.split()) >= 2 or _name_in_q(q, t) or (_head(q) and _gloss(r["answer"]) and _head_ok(q, r["answer"]))):
            inq = False
    if _q36n("T3") and ina and len(k.replace(" ", "")) < 3:
        ina = False
    if not (inq or ina):
        return False
    if _q36n("T2") and not _note_ok(q, r.get("title", "")):
        return False
    if _q36n("T4"):
        aw = [w for w in k.split() if w not in QSTOP]
        if aw and all(w in _words(q).split() for w in aw):
            return False
    if _q36n("Q") and len(re.findall(r"\d+(?:\.\d+)?", q)) >= 2:
        return False
    if _q36n("H") and not _head_ok(q, r["answer"]):
        return False
    return True


def _q44q():
    return os.environ.get("MRCE_Q44Q") == "1"


Q44Q_FLOOR = 0.33
Q44Q_SUP = {"most", "least", "best", "worst", "first", "last", "biggest", "largest", "longest", "highest", "tallest",
            "smallest", "deepest", "oldest", "youngest", "fastest", "slowest", "heaviest", "lightest", "hottest",
            "coldest", "widest", "shortest", "lowest", "greatest", "closest", "farthest", "furthest", "brightest",
            "richest", "poorest", "densest", "earliest", "latest", "nearest", "strongest", "weakest", "loudest"}
Q44Q_HEDGE = re.compile(r"\b(one of|among|some of|several|many of|second|third|fourth|fifth)\b", re.I)
Q44Q_STOP = {"the", "a", "an", "of", "in", "on", "at", "to", "by", "for", "with", "from", "and", "or", "is", "was",
             "are", "were", "be", "been", "ever", "very", "which", "what", "who", "whom", "whose", "where", "when", "how",
             "that", "this", "it", "its", "our", "their", "his", "her", "has", "have", "had", "do", "does", "did", "up",
             "makes", "make", "made", "s", "known", "called", "any", "all", "time", "world"}


def _q44q_words(t):
    return [w.lower() for w in re.findall(r"[A-Za-z]+", t.replace("'s ", " "))]


def _q44q_fold(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _q44q_g1(q, window, ans):
    ws = _q44q_words(q)
    sup = next((i for i, w in enumerate(ws) if w in Q44Q_SUP), None)
    if sup is None:
        return True
    head = [x for x in ws[sup + 1:] if x not in Q44Q_STOP][:2]
    ss = [s for s in re.split(r"(?<=[.!?])\s+", window.strip()) if s]
    akey = [w for w in _q44q_words(ans) if w not in Q44Q_STOP]
    near = set()
    for i, s in enumerate(ss):
        if akey and all(w in _q44q_words(s) for w in akey):
            near.add(i)
            if i + 1 < len(ss) and re.match(r"\s*(It|They|This|These|He|She)\b", ss[i + 1]):
                near.add(i + 1)
    for i in sorted(near):
        sw = _q44q_words(ss[i])
        fw = {_q44q_fold(w) for w in sw}
        if ws[sup] in sw and not Q44Q_HEDGE.search(ss[i]) and all(_q44q_fold(h) in fw for h in head):
            return True
    return False


def _q44q_n1(q, window):
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", q))
    return len(nums) < 2 or any(re.search(r"(?<![\d.])" + re.escape(n) + r"(?!\d)", window) for n in nums)


def _q44q_lead(q, k, tot, groups):
    s = tot[k]
    riv = [k2 for k2 in tot if k2 != k and f" {k} " not in f" {k2} " and f" {k2} " not in f" {k} "]
    rs = max([tot[k2] for k2 in riv], default=0.0)
    w = max(groups[k], key=lambda r: r["score"])
    if s < Q44Q_FLOOR or rs >= 0.7 * s or max(r["margin"] for r in groups[k]) < 2.0:
        return False
    if _head(q) and not _head_ok(q, w["answer"]):
        return False
    win = w.get("window", "")
    return (bool(win) and _q44q_g1(q, win, w["answer"]) and _q44q_n1(q, win) and _q44q_l1h(win, w["answer"])
            and _q44q_s1(q, win, w.get("title", "")) and _q44q_n2(q, w["answer"]))


Q44Q_LIST = re.compile(r"\b(among others|among them|one of|such as|including)\b", re.I)


def _q44q_l1h(window, ans):
    ss = [s for s in re.split(r"(?<=[.!?])\s+", window.strip()) if s]
    akey = [w for w in _q44q_words(ans) if w not in Q44Q_STOP]
    near = [s for s in ss if akey and all(w in _q44q_words(s) for w in akey)]
    return not near or any(not Q44Q_LIST.search(s) for s in near)


def _q44q_s1(q, window, title):
    names = {w.lower() for w in re.findall(r"(?<!^)(?<![.?!] )\b([A-Z][a-z]+)\b", q.replace("'s ", " ")) if w.lower() not in Q44Q_STOP}
    if not names:
        return True
    have = set(_q44q_words(window + " " + title))
    return bool(names & have)


def _q44q_n2(q, ans):
    return not (re.search(r"\bname\b", q, re.I) and not re.search(r"[A-Za-z]", ans))


def _pick_sum(found, q=""):
    groups = {}
    if _q36i("B") and _qtype(q):
        found = [r for r in found if _type_ok(_qtype(q), r["answer"])]
    for r in found:
        k = _key(r["answer"])
        if k:
            groups.setdefault(k, []).append(r)
    if not groups:
        return None
    tot = {k: sum(r["score"] for r in v) + sum(r["score"] for k2, v2 in groups.items() if k2 != k and f" {k} " in f" {k2} " for r in v2)
           for k, v in groups.items()}
    k = max(tot, key=lambda k: (tot[k], max(r["score"] for r in groups[k])))
    best = dict(max(groups[k], key=lambda r: r["score"]))
    best.update(score=tot[k], p_window=best["score"], windows=len(groups[k]))
    floor = AG_FLOOR
    if _q36i("A"):
        riv = [k2 for k2 in tot if k2 != k and f" {k} " not in f" {k2} " and f" {k2} " not in f" {k} "]
        rs = max([tot[k2] for k2 in riv], default=0.0)
        if any(_a_ok(q, r, k, riv, rs) for r in groups[k]):
            floor = FLOOR
    if tot[k] < floor and _q44q() and _q44q_lead(q, k, tot, groups):
        floor = Q44Q_FLOOR
        best["q44q_lead"] = True
    if tot[k] < floor:
        return None
    if _q36i("F"):
        longer = [k2 for k2 in tot if k2 != k and f" {k} " in f" {k2} " and len(k2.split()) <= 8]
        if longer:
            k2 = max(longer, key=lambda k2: tot[k2])
            w = max(groups[k2], key=lambda r: r["score"])
            best.update(answer=w["answer"], title=w.get("title", best.get("title")), fuller_of=k)
    return best


def _read(q, lib, split):
    best = None
    found = []
    ag = _q34u("AG")
    for title, text in lib.search(q)[:TOPK]:
        if other_thing(q, title):
            if os.environ.get("MRCE_GUARD_LOG"):
                for w in (windows(text) if split else [text]):
                    r = qa(q, w)
                    if r["margin"] > 0 and r["score"] >= FLOOR:
                        _guard_log(q, title, r)
            continue
        for w in (windows(text) if split else [text]):
            r = qa(q, w)
            if r["margin"] > 0 and r["answer"].strip() and not says_relation(q, w, r["answer"], title):
                if r["score"] >= FLOOR:
                    _guard_log(q, "(no relation) " + title, r)
                continue
            if r["margin"] > 0 and r["answer"].strip() and subject_alias(q, title, text, r["answer"], lib):
                if r["score"] >= FLOOR:
                    _guard_log(q, "(subject's own name) " + title, r)
                continue
            if ag and r["margin"] > 0 and r["answer"].strip():
                found.append(dict(r, title=title, window=w) if _q44q() else dict(r, title=title))
            if r["margin"] > 0 and (best is None or r["score"] > best["score"]):
                best = dict(r, title=title)
    if ag:
        best = _pick_sum(found, q)
        if not best:
            return None
    if not best or best["score"] < (Q44Q_FLOOR if best.get("q44q_lead") else FLOOR) or not best["answer"].strip():
        return None
    a = best["answer"].strip().strip(".,;:")
    return None if len(a.split()) > 8 else (a, best)


def answer(q, E):
    if unknowable(q):
        return None
    with _use_lock:
        _touch()
        try:
            return _answer(q, E)
        finally:
            _touch()


def _answer(q, E):
    m = _load(E)
    for name, lib, split in (("Simple English Wikipedia", m["simple"], False), ("English Wikipedia", m["en"], True)):
        if not lib.cons:
            continue
        got = _read(q, lib, split)
        if got:
            a, b = got
            if echoes_question(q, a):
                return None
            return {"answer": a, "work": f"{name}: '{b['title']}', reader p={b['score']:.2f}"}
    return None
