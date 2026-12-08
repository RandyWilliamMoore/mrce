import itertools
import re

_NW = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_MAXN = 6


def _num(s):
    s = (s or "").strip().lower()
    if s in _NW:
        return _NW[s]
    return int(s) if s.isdigit() else None


def _sents(q):
    q = re.sub(r"\s+", " ", q.strip()).replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    parts = re.split(r"(?<=[.?!]['\"])\s+|(?<=[.?!])\s+(?=[A-Z'\"])", q)
    return [p.strip() for p in parts if p.strip()]


def _split_list(s):
    s = re.sub(r"\b(?:the)\s+", "", s.strip(), flags=re.I)
    return [x.strip() for x in re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", s) if x.strip()]


def _sing(w):
    w = w.lower()
    if re.search(r"(?:x|ch|sh|ss)es$", w):
        return w[:-2]
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def _key(name):
    n = name.strip().lower()
    n = re.sub(r"^(?:the\s+)?", "", n)
    n = re.sub(r"'s(?:\s+label)?$", "", n)
    m = re.fullmatch(r"(?:box|cup|jar|door|chest|card)\s+(\w+)", n) or re.fullmatch(r"(\w+)\s+(?:box|cup|jar|door|chest|card)", n)
    if m:
        n = m.group(1)
    return n



_TRUTH_W = r"(?:knights?|truth-tellers?|truth tellers?|truthful|honest|telling the truth|tells? the truth)"
_LIE_W = r"(?:knaves?|liars?|lying|lies|a liar|dishonest)"


def _types_setup(s):
    t = s.rstrip(".").strip()
    m = re.fullmatch(r"(?:on an island,?\s+|on this island,?\s+)?(\w+?)s?(?: \w+)? always tells? the truth,? and (\w+?)s?(?: \w+)? always lie", t, re.I)
    if m:
        return m.group(1).lower(), m.group(2).lower(), None
    m = re.fullmatch(r"(?:on an island,?\s+)?(\w+?)s?(?: \w+)? always lie,? and (\w+?)s?(?: \w+)? always tells? the truth", t, re.I)
    if m:
        return m.group(2).lower(), m.group(1).lower(), None
    m = re.fullmatch(r"each of (.+?) (?:either )?always (?:lies or always tells the truth|tells the truth or always lies)", t, re.I)
    if m:
        return None, None, _split_list(m.group(1))
    return None


def _one_setup(s):
    t = s.rstrip(".").strip()
    m = re.fullmatch(r"(?:exactly|only) one of (.+?) (holds|has|contains|hides|ate|took|broke|stole|did|is) (.+)", t, re.I)
    if m:
        lst, verb, rest = m.group(1), m.group(2).lower(), m.group(3)
        mm = re.fullmatch(r"(?:the\s+)?(\w+)\s+(\w+s)", lst, re.I)
        if mm and _num(mm.group(1)) is not None:
            return {"count": _num(mm.group(1)), "thing": _sing(mm.group(2)), "verb": verb, "obj": rest.lower()}
        names = _split_list(lst)
        if len(names) >= 2:
            return {"names": names, "verb": verb, "obj": rest.lower()}
    m = re.fullmatch(r"(?:a|the) (\w+) is (?:under|in|inside|behind) one of (?:the )?(\w+) (\w+s)", t, re.I)
    if m and _num(m.group(2)) is not None:
        return {"count": _num(m.group(2)), "thing": _sing(m.group(3)), "verb": "holds", "obj": m.group(1).lower()}
    return None


def _count_rule(s):
    t = s.rstrip(".").strip().lower()
    m = re.fullmatch(r"(?:exactly|only) (\w+)(?: of (?:the \w+|them|these|those|the statements|the labels|the three|us))?(?: (?:statements?|labels?|signs?|claims?))? (?:is|are) (telling the truth|true|lying|false|telling a lie)", t)
    if not m or _num(m.group(1)) is None:
        return None
    return _num(m.group(1)), ("true" if m.group(2) in ("telling the truth", "true") else "false")



def _says(s):
    out = []
    for part in re.split(r",\s*(?:and\s+)?(?=[A-Z]?\w*(?:\s+\w+)?(?:'s label)?\s+says\b)", s.strip().rstrip(".")):
        m = re.fullmatch(r"(.+?)\s+says:?\s*['\"]?(.+?)['\"]?[.!]?['\"]?", part.strip(), re.I)
        if not m:
            return None
        out.append((m.group(1).strip(), m.group(2).strip().rstrip(".!").strip()))
    return out


def _stmt_types(text, sp, names, tw, lw):
    t = text.lower().strip()
    tru = r"(?:" + re.escape(tw) + r"s?|truth-tellers?|telling the truth|truthful|honest)" if tw else _TRUTH_W
    lie = r"(?:" + re.escape(lw) + r"s?|liars?|lying)" if lw else r"(?:lying|liars?|knaves?)"

    def who(x):
        x = x.strip()
        if x in ("i", "me"):
            return [sp]
        if x in ("we", "we both", "both of us", "the two of us"):
            return names if len(names) == 2 else None
        k = _key(x)
        if k == sp or k in names:
            return [k]
        mm = re.fullmatch(r"(.+?) and (.+)", x)
        if mm:
            a, b = who(mm.group(1)), who(mm.group(2))
            return (a + b) if a and b else None
        return None

    m = re.fullmatch(r"(.+?) (?:are|am|is) both (?:an? )?(.+)", t) or re.fullmatch(r"(we) are both (?:an? )?(.+)", t)
    if m:
        ws = who(m.group(1))
        if ws and len(ws) >= 2:
            if re.fullmatch(tru, m.group(2)):
                return lambda w, ws=ws: all(w[x] for x in ws)
            if re.fullmatch(lie, m.group(2)):
                return lambda w, ws=ws: not any(w[x] for x in ws)
        return None
    m = re.fullmatch(r"(.+?) (?:is|am|are) (not )?(?:an? )?(.+)", t)
    if m:
        ws = who(m.group(1))
        if ws and len(ws) == 1:
            x, neg = ws[0], bool(m.group(2))
            if re.fullmatch(tru, m.group(3)):
                return lambda w, x=x, neg=neg: w[x] != neg
            if re.fullmatch(lie, m.group(3)):
                return lambda w, x=x, neg=neg: (not w[x]) != neg
    return None


def _stmt_one(text, sp, names, obj):
    t = text.lower().strip()
    if t in ("here", "it is here", "it's here"):
        return lambda c, sp=sp: c == sp
    if t in ("not here", "it is not here", "it's not here", "it isn't here"):
        return lambda c, sp=sp: c != sp
    ob = re.escape(obj.split()[-1]) if obj else r"\w+"

    def ent(x):
        x = x.strip()
        if x in ("i", "me"):
            return sp
        if x == "here":
            return sp
        k = _key(x)
        return k if k in names else None

    m = re.fullmatch(r"(?:the " + ob + r"|it) (?:is|'s) (not |n't )?(?:here|(?:in|under|inside|behind) (.+))", t.replace("isn't", "is not"))
    if m:
        e = sp if m.group(2) is None else ent(m.group(2))
        if e is None:
            return None
        neg = bool(m.group(1))
        return lambda c, e=e, neg=neg: (c == e) != neg
    m = re.fullmatch(r"(.+?) did (not |n't )?(?:do )?it", t) or re.fullmatch(r"(.+?) did(n't| not)", t)
    if m:
        e = ent(m.group(1))
        if e is None:
            return None
        neg = bool(m.group(2))
        return lambda c, e=e, neg=neg: (c == e) != neg
    m = re.fullmatch(r"it (?:was|is) (not )?(.+)", t.replace("wasn't", "was not"))
    if m:
        e = ent(m.group(2))
        if e is None:
            return None
        neg = bool(m.group(1))
        return lambda c, e=e, neg=neg: (c == e) != neg
    return None



def solve(q):
    if not isinstance(q, str) or len(q) > 700 or not re.search(r"\bsays?\b|\bsaid\b", q, re.I):
        return None
    ss = _sents(q)
    yn = False
    if ss and re.fullmatch(r"answer (?:with )?(?:yes or no|'yes' or 'no')\.?", ss[-1], re.I):
        ss, yn = ss[:-1], True
    if len(ss) < 2 or not ss[-1].endswith("?"):
        return None
    ask = ss[-1]
    body = ss[:-1]
    types = one = count = None
    single_liar = None
    stmts = []
    for s in body:
        r = _types_setup(s)
        if r is not None and types is None and one is None:
            types = r
            continue
        r = _one_setup(s)
        if r is not None and one is None and types is None:
            one = r
            continue
        r = _count_rule(s)
        if r is not None and count is None:
            count = r
            continue
        m = re.fullmatch(r"(\w+) always (lies|tells the truth)\.?", s.strip(), re.I)
        if m and types is None and one is None:
            single_liar = (m.group(1).lower(), m.group(2).lower() == "lies")
            continue
        sp = _says(s)
        if sp:
            stmts.extend(sp)
            continue
        return None
    if not stmts:
        return None
    if single_liar is not None:
        if types or one or count or len(stmts) != 1 or _key(stmts[0][0]) != single_liar[0]:
            return None
        claim = stmts[0][1].lower().rstrip(".")
        m = re.fullmatch(r"(it|the \w+|there) (is|are|was|will be|has) (.+)", claim)
        a = ask.lower().rstrip("?").strip()
        a = re.sub(r"\.?\s*answer (?:with )?yes or no\.?$", "", a).strip().rstrip("?")
        if not m or a != f"{m.group(2)} {m.group(1)} {m.group(3)}":
            return None
        ans = "no" if single_liar[1] else "yes"
        return {"answer": ans.capitalize(), "work": f"{stmts[0][0]} always {'lies' if single_liar[1] else 'tells the truth'}, so '{claim}' is {'false' if single_liar[1] else 'true'}.", "n_solutions": 1}

    if types is not None:
        tw, lw, nl = types
        spk = [_key(a) for a, _ in stmts]
        named = [m.lower() for _, txt in stmts for m in re.findall(r"\b([A-Z][a-z]+)\b", txt)
                 if m not in ("I", "We", "Both", "The", "It", "Box", "Cup", "Jar", "Door", "Neither", "Either", "One", "Exactly", "At")]
        names = list(dict.fromkeys(([_key(x) for x in nl] if nl else []) + spk + named))
        if not 1 <= len(names) <= _MAXN or count is not None or one is not None:
            return None
        fs = []
        for a, txt in stmts:
            f = _stmt_types(txt, _key(a), names, tw, lw)
            if f is None:
                return None
            fs.append((_key(a), f))
        worlds = []
        for bits in itertools.product([True, False], repeat=len(names)):
            w = dict(zip(names, bits))
            if all(f(w) == w[s] for s, f in fs):
                worlds.append(w)
        disp = {}
        for a, _ in stmts:
            disp.setdefault(_key(a), a)
        for x in (nl or []):
            disp.setdefault(_key(x), x)
        for _, txt in stmts:
            for x in re.findall(r"\b([A-Z][a-z]+)\b", txt):
                disp.setdefault(x.lower(), x)
        al = ask.lower().rstrip("?").strip()
        al = re.sub(r"\.?\s*answer (?:with )?yes or no\.?$", "", al).strip().rstrip("?")
        tl = tw or "knight"
        ll = lw or "knave"
        m = re.fullmatch(r"can (\w+) be an? (?:islander|inhabitant|resident|native)(?: of the island)?", al)
        if m and _key(m.group(1)) in names:
            return {"answer": "Yes" if worlds else "No", "work": f"{len(worlds)} assignment(s) of {tl}/{ll} fit every statement.", "n_solutions": len(worlds)}
        if not worlds:
            return None
        m = re.fullmatch(r"(?:which (?:one )?of (?:them|the \w+)|who) (?:is (?:the |a |an )?(\w+(?:-\w+)?)|(tells the truth|is telling the truth|is lying|lies))", al)
        if m:
            word = (m.group(1) or m.group(2) or "").lower()
            if re.fullmatch(r"(?:" + re.escape(tl) + r"|truth-teller|tells the truth|is telling the truth|truthful|honest)", word):
                want = True
            elif re.fullmatch(r"(?:" + re.escape(ll) + r"|liar|is lying|lies|lying)", word):
                want = False
            else:
                return None
            sets = {tuple(x for x in names if w[x] == want) for w in worlds}
            if len(sets) != 1:
                return None
            got = list(sets.pop())
            if len(got) != 1:
                return None
            return {"answer": disp.get(got[0], got[0]), "work": f"the only assignment that fits: " + ", ".join(f"{disp.get(x, x)} {'tells the truth' if w[x] else 'lies'}" for w in worlds[:1] for x in names), "n_solutions": len(worlds)}
        m = re.fullmatch(r"(?:what (?:colou?r|type|kind) is|what is|is) (.+?)(?:, an? \w+ or an? \w+| an? \w+ or an? \w+)?", al)
        if m:
            k = _key(m.group(1))
            if k in names:
                vals = {w[k] for w in worlds}
                if len(vals) != 1:
                    return None
                v = vals.pop()
                return {"answer": (tl if v else ll).capitalize(), "work": f"in every assignment that fits, {disp.get(k, k)} {'tells the truth' if v else 'lies'}.", "n_solutions": len(worlds)}
        return None

    if one is not None:
        if count is None:
            return None
        k, kind = count
        spk = [_key(a) for a, _ in stmts]
        if "names" in one:
            names = [_key(x) for x in one["names"]]
            disp = {_key(x): x for x in one["names"]}
            if any(s not in names for s in spk):
                return None
        else:
            names = list(dict.fromkeys(spk))
            if len(names) != one["count"]:
                return None
            disp = {}
            for a, _ in stmts:
                disp.setdefault(_key(a), _key(a).capitalize() if not _key(a).isdigit() else _key(a))
        if not 2 <= len(names) <= _MAXN:
            return None
        fs = []
        for a, txt in stmts:
            f = _stmt_one(txt, _key(a), names, one.get("obj", ""))
            if f is None:
                return None
            fs.append(f)
        fits = []
        for c in names:
            nt = sum(1 for f in fs if f(c))
            if (nt if kind == "true" else len(fs) - nt) == k:
                fits.append(c)
        if len(fits) != 1:
            return None
        al = ask.lower()
        if not re.match(r"(?:who|which|where|under which|in which)\b", al):
            return None
        c = fits[0]
        thing = one.get("thing")
        ans = disp.get(c, c)
        if thing and not c.isdigit():
            ans = f"{ans} {thing}".strip() if not ans.lower().endswith(thing) else ans
        if thing and c.isdigit():
            ans = f"{thing.capitalize()} {c}"
        return {"answer": ans, "work": f"only {disp.get(c, c)} makes exactly {k} statement(s) {kind}.", "n_solutions": 1}
    return None
