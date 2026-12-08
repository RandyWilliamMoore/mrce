import itertools
import re

_NW = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
_ORD.update({f"{i}{s}": i for i in range(1, 11) for s in ("st", "nd", "rd", "th")})
_COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "violet", "black", "white", "brown", "grey", "gray",
            "pink", "silver", "gold"]
_STOP = {"the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "is", "are", "who", "which", "what", "where",
         "if", "each", "every", "one", "it", "they", "he", "she", "his", "her", "their", "its", "but", "not", "no",
         "five", "four", "three", "six", "seven", "two", "in", "of", "exactly", "then", "there", "this", "that",
         "nobody", "none", "neither", "nor", "both", "all", "some", "how", "many", "when", "after", "before"}
_MAXN = 7


def _num(s):
    s = s.strip().lower()
    if s in _NW:
        return _NW[s]
    return int(s) if s.isdigit() else None


def _sents(q):
    q = re.sub(r"\s+", " ", q.strip())
    parts = re.findall(r"[^.?!]+[.?!]?", q)
    return [p.strip() for p in parts if p.strip()]


def _split_list(s):
    s = re.sub(r"\b(?:a|an|the)\s+", "", s.strip(), flags=re.I)
    items = [x.strip() for x in re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", s) if x.strip()]
    return items



def _setup(first):
    f = first.rstrip(".")
    m = re.match(r"^(.+?)\s+each\s+(?:have|has|get|got|take|took|use|uses|rent|rents|own|owns)\s+(?:a different\s+|one\s+)?(?:of\s+)?(?:the\s+)?(\w+?)s?\s+((?:\d+\s*,\s*)*\d+\s*(?:,\s*)?(?:and|or)\s+\d+)$", f, re.I)
    if m:
        ents = _split_list(m.group(1))
        dom = [int(x) for x in re.findall(r"\d+", m.group(3))]
        if len(ents) == len(dom) and len(set(dom)) == len(dom):
            return "POS", ents, sorted(dom), m.group(2).lower()
    m = re.match(r"^(.+?)\s+each\s+\w+\s+(?:exactly\s+)?(?:one|a)\s+(?:different\s+)?(?:(\w+)\s*:\s*|of\s+)(.+)$", f, re.I)
    if m:
        ents = _split_list(m.group(1))
        dom = _split_list(m.group(3))
        if 2 <= len(ents) == len(dom) <= _MAXN and all(len(x.split()) <= 3 for x in ents + dom):
            return "ASSIGN", ents, dom, (m.group(2) or "").lower()
    m = re.match(r"^(.+?)\s+are\s+(.+?),?\s+(?:one each|in some order)$", f, re.I)
    if m:
        ents = _split_list(m.group(1))
        dom = _split_list(m.group(2))
        if 2 <= len(ents) == len(dom) <= _MAXN and all(len(x.split()) <= 3 for x in ents + dom):
            return "ASSIGN", ents, dom, ""
    m = re.match(r"^(\w+)\s+(\w+?)s?\s+(?:stand|stands|hang|hangs|are|sit|sits|wait|waits|are held|are parked|are placed|are lined up|line up|run|finish|finished)\s+(?:in\s+a\s+(?:row|line|queue)|one after another|in order|left to right)(?:\s*:\s*(.+))?$", f, re.I)
    if m and _num(m.group(1)):
        n = _num(m.group(1))
        ents = _split_list(m.group(3)) if m.group(3) else None
        if ents is not None and len(ents) != n:
            return None
        return "POS", ents, list(range(1, n + 1)), m.group(2).lower()
    m = re.match(r"^(\w+)\s+(\w+?)s?\s+((?:[A-Z]\w*\s*,\s*)*[A-Z]\w*\s*,?\s+and\s+[A-Z]\w*)\s+(?:are held|happen|take place|are|stand|hang|run)\s+(?:one after another|in a row|in a line|in order)$", f)
    if m and _num(m.group(1)):
        n = _num(m.group(1))
        ents = _split_list(m.group(3))
        if len(ents) == n:
            return "POS", ents, list(range(1, n + 1)), m.group(2).lower()
    m = re.match(r"^(\w+)\s+(runners|swimmers|cyclists|horses|cars|riders|students|people|friends|children|players)\s+(?:finish|finished|ran|run|swam|race|raced|ride|rode)\s+(?:in\s+)?a\s+race$", f, re.I)
    if m and _num(m.group(1)):
        return "POS", None, list(range(1, _num(m.group(1)) + 1)), "race"
    return None



class _Ctx:
    def __init__(self, mode, ents, dom, unit):
        self.mode, self.ents, self.dom, self.unit = mode, ents, dom, unit

    def find_ents(self, text):
        out = []
        for e in self.ents:
            for mm in re.finditer(r"(?<![\w'])" + re.escape(e) + r"(?![\w])", text, 0 if len(e) == 1 else re.I):
                out.append((mm.start(), e))
        return [e for _, e in sorted(out)]

    def find_vals(self, text):
        out = []
        for v in self.dom:
            for mm in re.finditer(r"(?<![\w'])" + re.escape(str(v)) + r"(?:s|es)?(?![\w])", text, re.I):
                out.append((mm.start(), v))
        return [v for _, v in sorted(out)]


_LEFT1 = r"(?:at\s+the\s+)?(?:far\s+left|left\s+end|front|start|beginning|head of the line|first(?:\s+place)?)"
_RIGHTN = r"(?:at\s+the\s+)?(?:far\s+right|right\s+end|back|end of the line|last(?:\s+place)?)"


def _pos_clause(c, cx):
    t = c.strip().rstrip(".").strip()
    t = re.sub(r"^(?:and|also|but)\s+", "", t, flags=re.I)
    low = t.lower()
    es = cx.find_ents(t)
    lo, hi, n = cx.dom[0], cx.dom[-1], len(cx.dom)
    if not es:
        return None
    neg = bool(re.search(r"\b(?:not|never|isn't|is n't|doesn't|does not|didn't)\b", low))
    P = []
    if len(es) >= 3 and re.search(r"next to each other,? in that order|in that order,? next to each other|side by side,? in that order", low) and not neg:
        if cx.dom != list(range(lo, hi + 1)):
            return None
        P.append(lambda p, es=es: all(p[es[i + 1]] == p[es[i]] + 1 for i in range(len(es) - 1)))
        return P
    if len(es) == 2 and re.search(r"\bnext to each other\b|\bside by side\b", low):
        a, b = es
        P.append(lambda p, a=a, b=b, neg=neg: (abs(p[a] - p[b]) == 1) != neg)
        return P
    if len(es) == 1:
        a = es[0]
        rest = low
        m = re.search(r"\bat an end but not (?:at )?the (left|right) end\b", rest)
        if m and not re.search(r"\b(?:is not|isn't) at an end", rest):
            side = m.group(1)
            P.append(lambda p, a=a, side=side: p[a] == (hi if side == "left" else lo))
            return P
        if re.search(r"\b(?:is|are|stands|hangs|sits)\s+(?:not\s+)?(?:at\s+)?(?:an|either)\s+end\b", rest):
            P.append(lambda p, a=a, neg=neg: (p[a] in (lo, hi)) != neg)
            return P
        if re.search(r"\b(?:in the middle|the middle one)\b", rest) and n % 2 == 1:
            mid = cx.dom[n // 2]
            P.append(lambda p, a=a, neg=neg, mid=mid: (p[a] == mid) != neg)
            return P
        m = re.search(r"\b(?:is|finishes|finished|came|comes|stands|hangs|sits|was|ends)\s+(?:not\s+)?(?:in\s+)?(?:the\s+)?(second|third|fourth|fifth|sixth|2nd|3rd|4th|5th|6th)(?:\s+place)?\b", rest)
        if m:
            k = _ORD[m.group(1)]
            if k <= n:
                P.append(lambda p, a=a, neg=neg, k=k: (p[a] == cx.dom[k - 1]) != neg)
                return P
        if re.search(r"\b(?:is|finishes|finished|came|comes|stands|hangs|sits|was|one)\b.*\b" + _LEFT1 + r"\b", rest) and not re.search(r"\b(?:left|right)\s+of\b|\bthan\b", rest):
            P.append(lambda p, a=a, neg=neg: (p[a] == lo) != neg)
            return P
        if re.search(r"\b(?:is|finishes|finished|came|comes|stands|hangs|sits|was|one)\b.*\b" + _RIGHTN + r"\b", rest) and not re.search(r"\b(?:left|right)\s+of\b|\bthan\b", rest):
            P.append(lambda p, a=a, neg=neg: (p[a] == hi) != neg)
            return P
        m = re.search(r"\b(?:number|is|in|at|position|locker|slot|place)\s+(?:not\s+)?(\d+)\b", rest)
        if m and re.search(r"\b(?:is|in|at)\b", rest) and int(m.group(1)) in cx.dom:
            v = int(m.group(1))
            P.append(lambda p, a=a, neg=neg, v=v: (p[a] == v) != neg)
            return P
        m = re.search(r"\b(?:number|locker|position|slot|place|house|seat|room)?\s*is\s+(?:not\s+)?(odd|even)\b", rest)
        if m and cx.mode == "POS" and cx.unit not in ("race",):
            par = 1 if m.group(1) == "odd" else 0
            P.append(lambda p, a=a, neg=neg, par=par: (p[a] % 2 == par) != neg)
            return P
        return None
    if len(es) == 2:
        a, b = es
        if re.search(r"\b(?:directly|immediately|just|right)\s+(?:to the\s+)?left of\b", low):
            P.append(lambda p, a=a, b=b, neg=neg: (p[a] == p[b] - 1) != neg); return P
        if re.search(r"\b(?:directly|immediately|just|right)\s+(?:to the\s+)?right of\b", low):
            P.append(lambda p, a=a, b=b, neg=neg: (p[a] == p[b] + 1) != neg); return P
        if re.search(r"\b(?:directly|immediately|just|right)\s+(?:after|behind)\b", low):
            P.append(lambda p, a=a, b=b, neg=neg: (p[a] == p[b] + 1) != neg); return P
        if re.search(r"\b(?:directly|immediately|just|right)\s+(?:before|ahead of|in front of)\b", low):
            P.append(lambda p, a=a, b=b, neg=neg: (p[a] == p[b] - 1) != neg); return P
        if re.search(r"\bnext to\b|\bbeside\b|\badjacent to\b", low):
            P.append(lambda p, a=a, b=b, neg=neg: (abs(p[a] - p[b]) == 1) != neg); return P
        if re.search(r"\b(?:somewhere\s+)?(?:to the\s+)?left of\b|\bbefore\b|\bahead of\b|\bin front of\b|\bbeats?\b|\bbeat\b|\boutran\b|\boutruns?\b|\b(?:higher|greater|bigger|larger)\b|\b(?:lower|smaller)\b|\b(?:to the\s+)?right of\b|\bafter\b|\bbehind\b", low):
            if re.search(r"\b(?:higher|greater|bigger|larger)\b", low):
                if re.search(r"\b(?:lower|smaller)\b", low):
                    return None
                P.append(lambda p, a=a, b=b, neg=neg: (p[a] > p[b]) != neg); return P
            if re.search(r"\b(?:lower|smaller)\b", low):
                P.append(lambda p, a=a, b=b, neg=neg: (p[a] < p[b]) != neg); return P
            before = re.search(r"\bleft of\b|\bbefore\b|\bahead of\b|\bin front of\b|\bbeats?\b|\bbeat\b|\boutran\b|\boutruns?\b", low)
            after = re.search(r"\bright of\b|\bafter\b|\bbehind\b", low)
            if bool(before) == bool(after):
                return None
            flip = bool(re.search(r"\bbeaten by\b", low))
            if before and not flip:
                P.append(lambda p, a=a, b=b, neg=neg: (p[a] < p[b]) != neg)
            else:
                P.append(lambda p, a=a, b=b, neg=neg: (p[a] > p[b]) != neg)
            return P
        return None
    if len(es) == 3 and re.search(r"\bbetween\b", low) and low.find(es[0].lower()) < low.find("between"):
        a, b, c2 = es
        direct = bool(re.search(r"\b(?:directly|immediately|right)\s+between\b", low))
        P.append(lambda p, a=a, b=b, c2=c2, neg=neg, d=direct:
                 ((min(p[b], p[c2]) < p[a] < max(p[b], p[c2])) and (not d or abs(p[b] - p[c2]) == 2)) != neg)
        return P
    return None


def _assign_clause(c, cx):
    t = c.strip().rstrip(".").strip()
    t = re.sub(r"^(?:and|also|but)\s+", "", t, flags=re.I)
    low = t.lower()
    es = cx.find_ents(t)
    vs = cx.find_vals(t)
    if len(es) != 1 or not vs or len(set(vs)) != len(vs):
        return None
    a = es[0]
    rest = low
    for w in [a] + list(vs):
        rest = re.sub(r"(?<![\w'])" + re.escape(str(w).lower()) + r"(?:s|es)?(?![\w])", " ", rest)
    words = re.findall(r"[a-z']+", rest)
    glue = {"is", "was", "isn't", "wasn't", "not", "does", "doesn't", "did", "didn't", "neither", "nor", "the", "a",
            "an", "own", "owns", "has", "have", "picked", "pick", "chose", "choose", "drinks", "drink", "plays", "play",
            "wear", "wears", "keeps", "keep", "drove", "drives", "drive", "ate", "eat", "eats", "got", "get", "took",
            "take", "likes", "like", "orders", "ordered", "order", "rides", "ride", "work", "works", "as", "s", "'s",
            "pet", "job", "fruit", "and", "or", "either", "also", "of", "one", "with"}
    if cx.unit:
        glue |= {cx.unit, cx.unit + "s"}
    if any(w not in glue for w in words):
        return None
    neg = bool(re.search(r"\b(?:not|neither|nor|isn't|doesn't|didn't|wasn't|never)\b", low))
    if neg:
        return [lambda p, a=a, vs=tuple(vs): p[a] not in vs]
    if len(vs) != 1 or re.search(r"\b(?:either|or)\b", low):
        return None
    return [lambda p, a=a, v=vs[0]: p[a] == v]


def _clauses(sent):
    yield [sent]
    parts = [x for x in re.split(r"\s*;\s*|\s*,\s*(?:and\s+|but\s+)?|\s+and\s+(?=(?:the\s+)?[A-Za-z]+(?:'s)?\s+(?:is|isn't|was|finishes|finished|beats|beat|does|did|owns|picked|has|stands|hangs|sits|came|comes|number|locker)\b)|\s+and\s+(?=the\s+\w+\s+one\b)", sent) if x and x.strip()]
    if len(parts) > 1:
        yield parts



def _ask_pos(q, cx):
    low = q.lower().rstrip("?").strip()
    es = cx.find_ents(q)
    if len(es) == 1 and re.match(r"^(?:which|what)\s+(?:number|locker|position|place|slot|room|seat|house number)\b|^where\s+(?:does|did|is)\b|^in (?:which|what) (?:place|position)\b", low):
        return ("pos_of", es[0])
    if es:
        return None
    m = re.search(r"\b(?:at|on)\s+the\s+(far left|left end|far right|right end|front|back|start|end)\b", low)
    k = None
    if m:
        k = cx.dom[0] if m.group(1) in ("far left", "left end", "front", "start") else cx.dom[-1]
    m2 = re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|last|middle|2nd|3rd|4th|5th)\b", low)
    if k is None and m2:
        w = m2.group(1)
        if w == "last":
            if re.search(r"\b(?:second|next)[ -](?:to[ -])?last\b", low):
                k = cx.dom[-2]
            else:
                k = cx.dom[-1]
        elif w == "middle":
            if len(cx.dom) % 2 == 0:
                return None
            k = cx.dom[len(cx.dom) // 2]
        else:
            i = _ORD[w]
            if i > len(cx.dom):
                return None
            k = cx.dom[i - 1]
    m3 = re.search(r"\b(?:number|position|locker|slot|place)\s+(\d+)\b", low)
    if k is None and m3 and int(m3.group(1)) in cx.dom:
        k = int(m3.group(1))
    if k is None or not re.match(r"^(?:who|which|what)\b", low):
        return None
    return ("ent_at", k)


def _ask_assign(q, cx):
    low = q.lower().rstrip("?").strip()
    es, vs = cx.find_ents(q), cx.find_vals(q)
    if len(vs) == 1 and not es and re.match(r"^(?:who|which (?:person|one|of them))\b", low):
        return ("ent_of", vs[0])
    if len(es) == 1 and not vs and re.match(r"^(?:which|what)\b", low):
        return ("val_of", es[0])
    if len(es) == 1 and not vs and re.match(r"^what\s+(?:is|does)\b", low):
        return ("val_of", es[0])
    return None


def _names_from_clues(sents, n, unit):
    text = " ".join(sents)
    cols = [c for c in _COLOURS if re.search(r"\b" + c + r"\b", text, re.I)]
    if len(cols) == n:
        return cols
    names = []
    for s in sents:
        for w in re.findall(r"\b[A-Z][a-z]+\b", s):
            if w.lower() in _STOP or w.lower() == unit:
                continue
            if w not in names:
                names.append(w)
    if len(names) == n:
        return names
    return None


def solve(q):
    if not isinstance(q, str) or len(q) > 600 or "?" not in q:
        return None
    ss = _sents(q)
    if len(ss) < 2 or not ss[-1].endswith("?"):
        return None
    setup = None
    for i in range(min(2, len(ss) - 1)):
        setup = _setup(ss[i])
        if setup:
            first_i = i
            break
    if not setup:
        return None
    mode, ents, dom, unit = setup
    clue_sents = ss[first_i + 1:-1]
    ask_s = ss[-1]
    if not clue_sents:
        return None
    if ents is None:
        ents = _names_from_clues(clue_sents, len(dom), unit)
        if ents is None:
            return None
    ents = [e.strip() for e in ents]
    if not (2 <= len(ents) <= _MAXN) or len(set(e.lower() for e in ents)) != len(ents):
        return None
    cx = _Ctx(mode, ents, dom, unit)
    preds = []
    for s in clue_sents:
        got = None
        for parts in _clauses(s):
            ps = []
            for c in parts:
                r = _pos_clause(c, cx) if mode == "POS" else _assign_clause(c, cx)
                if r is None:
                    ps = None
                    break
                ps.extend(r)
            if ps:
                got = ps
                break
        if got is None:
            return None
        preds.extend(got)
    ask = _ask_pos(ask_s, cx) if mode == "POS" else _ask_assign(ask_s, cx)
    if ask is None:
        return None
    sols = []
    for perm in itertools.permutations(dom):
        p = dict(zip(ents, perm))
        if all(f(p) for f in preds):
            sols.append(p)
    if not sols:
        return None
    outs = set()
    for p in sols:
        if ask[0] == "pos_of":
            outs.add(p[ask[1]])
        elif ask[0] == "ent_at":
            outs.add(next(e for e in ents if p[e] == ask[1]))
        elif ask[0] == "ent_of":
            outs.add(next(e for e in ents if p[e] == ask[1]))
        elif ask[0] == "val_of":
            outs.add(p[ask[1]])
    if len(outs) != 1:
        return None
    ans = str(outs.pop())
    return {"answer": ans, "n_solutions": len(sols),
            "work": f"{mode}: {len(preds)} clues over {ents} x {dom}; {len(sols)} arrangement(s) fit; asked {ask[0]} -> {ans}"}


if __name__ == "__main__":
    import sys
    print(solve(" ".join(sys.argv[1:])))
