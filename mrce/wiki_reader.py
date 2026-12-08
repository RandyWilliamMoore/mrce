import os
import re
import sqlite3

WIKI = os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'sources', 'simplewiki', 'wiki_fts.sqlite')
SRC = "Simple English Wikipedia (full text)"


class WikiLib:
    def __init__(self, lib, E, path=WIKI):
        self.lib = lib
        self.E = E
        self.db = lib.db
        self.n = lib.n
        self.w = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)

    def _rows(self, match, k):
        try:
            return self.w.execute("select rowid, title, text from paras where paras match ? "
                                  "order by bm25(paras, 6.0, 1.0, 1.0) limit ?", (match, k)).fetchall()
        except sqlite3.OperationalError:
            return []

    def search(self, q, k=10):
        E = self.E
        raw = re.findall(r"[a-z0-9]+", q.lower())
        out, seen = [], set()

        def add(rows):
            for rid, title, text in rows:
                if rid not in seen:
                    seen.add(rid)
                    out.append((-rid, title, text, SRC))
        for n in (3, 2, 1):
            for i in range(len(raw) - n + 1):
                g = raw[i:i + n]
                if all(w in E.STOP for w in g):
                    continue
                t = " ".join(g)
                rows = self._rows('title:"' + t + '"', 40)
                rows = [r for r in rows if re.sub(r"\s*\(.*?\)", "", r[1]).lower() in (t, "the " + t)]
                ws = [w for w in raw if w not in E.STOP and w not in g and len(w) > 2]
                rows.sort(key=lambda r: -sum(1 for w in ws if w in r[2].lower()))
                add(rows[:6])
        ws = list(dict.fromkeys(w for w in raw if w not in E.STOP and len(w) > 1))
        if ws:
            add(self._rows(" OR ".join(f'"{w}"' for w in ws), k))
        return out


_W = {}


def answer(q, E, lib):
    if lib is None or not os.path.exists(WIKI):
        return None
    key = id(lib)
    if key not in _W:
        _W[key] = WikiLib(lib, E)
    wl = _W[key]
    for how in (E._span_expert, E.fact_expert):
        try:
            r = how(q, wl)
        except Exception:
            r = None
        if r is None:
            continue
        sent = (r.get("text") or r.get("quote") or str(r.get("answer", ""))).lower()
        need = [w for w in re.findall(r"[a-z]+", q.lower()) if w in RANK]
        if any(not re.search(r"\b" + w, sent) for w in need):
            continue
        names = [w.lower() for w in re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]{2,}\b", q.strip())]
        if any(n not in sent for n in names):
            continue
        val = str(r.get("value") or str(r.get("answer", "")).split(". (")[0]).strip()
        last = val.split()[-1] if val.split() else ""
        if re.match(r"(?i)\s*who\b", q) and (not re.match(r"[A-Z]", val) or "-" in val
                                             or (len(val.split()) == 1 and re.search(r"(?:ian|ese|ish|ch)$", last))):
            continue
        return r
    return None


RANK = {"first", "last", "only", "largest", "smallest", "biggest", "longest", "shortest", "tallest", "highest",
        "lowest", "oldest", "youngest", "fastest", "slowest", "deepest", "most", "least", "second", "third", "earliest",
        "latest", "heaviest", "lightest", "hottest", "coldest", "closest", "nearest", "farthest", "main"}
