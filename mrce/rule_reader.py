import itertools
import math
import re
from fractions import Fraction

_NW = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                  "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
_ORD.update({f"{i}{s}": i for i in range(1, 30) for s in ("st", "nd", "rd", "th")})


def _num(s):
    s = s.strip().lower().replace(",", "")
    if s in _NW:
        return _NW[s]
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _fmt(x):
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    f = float(x)
    return ("%.4f" % f).rstrip("0").rstrip(".")


def _sents(q):
    ss = [s.strip() for s in re.split(r"(?<=[.?!])\s+", q.strip()) if s.strip()]
    while len(ss) > 1 and re.match(r"(?i)(answer|give|reply|write|respond|say)\b.*\b(yes|no|number|name|word|letter|only|just)\b", ss[-1]):
        ss.pop()
    return ss


_CMP = {}
for axis, pos, neg in [("age", "older", "younger"), ("height", "taller", "shorter"), ("length", "longer", "shorter"),
                       ("size", "bigger larger", "smaller"), ("weight", "heavier", "lighter"),
                       ("speed", "faster quicker", "slower"), ("level", "higher", "lower"), ("light", "brighter", "dimmer"),
                       ("amount", "more", "fewer less"), ("depth", "deeper", "shallower"), ("heat", "hotter warmer", "colder cooler"),
                       ("wealth", "richer", "poorer"), ("distance", "farther further", "nearer closer")]:
    for w in pos.split():
        _CMP.setdefault(w, []).append((axis, 1))
    for w in neg.split():
        _CMP.setdefault(w, []).append((axis, -1))
_SUP = {}
for axis, pos, neg in [("age", "oldest", "youngest"), ("height", "tallest", "shortest"), ("length", "longest", "shortest"),
                       ("size", "biggest largest", "smallest"), ("weight", "heaviest", "lightest"),
                       ("speed", "fastest quickest", "slowest"), ("level", "highest", "lowest"), ("light", "brightest", "dimmest"),
                       ("amount", "most", "fewest least"), ("depth", "deepest", "shallowest"), ("heat", "hottest warmest", "coldest coolest"),
                       ("wealth", "richest", "poorest"), ("distance", "farthest furthest", "nearest closest")]:
    for w in pos.split():
        _SUP.setdefault(w, []).append((axis, 1))
    for w in neg.split():
        _SUP.setdefault(w, []).append((axis, -1))

_CAP = r"[A-Z][\wÀ-ɏ'’-]*(?:\s+[A-Z0-9][\w'’-]*)*"
_LOW = r"(?:(?:a|an|the)\s+)?[a-z]+\s+[A-Z0-9]\b|(?:a|an|the)\s+[a-z]+"
_NAME = r"(" + _CAP + r"|" + _LOW + r")"


def _clean_name(n):
    n = re.sub(r"^(?:The|A|An|the|a|an)\s+", "", n.strip())
    n = re.sub(r"['’]s?$", "", n)
    return n.strip()


def _nk(n):
    return _clean_name(n).lower()


def _order_solve(pairs, names):
    names = list(dict.fromkeys(names))
    order, left = [], set(names)
    while left:
        top = [n for n in left if not any(b == n and a in left for a, b in pairs)]
        if len(top) != 1:
            return None
        order.append(top[0])
        left.discard(top[0])
    return order


_REL = re.compile(_NAME + r"(?:['’]s\s+[a-z]+)?((?:\s+[a-z]+){0,3}?)\s+(?:(more|fewer|less)\s+[a-z]+|([a-z]+er))"
                  r"((?:\s+[a-z]+){0,2}?)\s+than\s+" + _NAME + r"(?:['’]s\s+[a-z]+)?")


def part_R(q):
    ss = _sents(q)
    if len(ss) < 2:
        return None
    body, ask = " ".join(ss[:-1]), ss[-1]
    if not re.match(r"(?i)(who|which|whose|what)\b", ask):
        return None
    pairs, names, axes, show = [], [], None, {}
    clauses = []
    for c in re.split(r",\s*(?:and\s+|while\s+)?|\s+and\s+|;\s*|(?<=[.!?])\s+", body):
        bits = re.split(r"\s+but\s+", c)
        clauses.append(bits[0])
        m0 = re.match(_NAME, bits[0])
        for b in bits[1:]:
            clauses.append((m0.group(1) + " is " + b) if m0 and not re.match(_NAME + r"\s", b) else b)
    race = False
    for s in clauses:
        found = False
        for m in _REL.finditer(s):
            w = (m.group(3) or m.group(4)).lower()
            if w not in _CMP:
                continue
            a, b = _nk(m.group(1)), _nk(m.group(6))
            if not a or not b or a == b:
                continue
            ax = {x for x, _ in _CMP[w]}
            axes = ax if axes is None else axes & ax
            pairs.append((a, b) if _CMP[w][0][1] > 0 else (b, a))
            names += [a, b]
            show.setdefault(a, _clean_name(m.group(1))); show.setdefault(b, _clean_name(m.group(6)))
            found = True
        if found:
            continue
        for m in re.finditer(_NAME + r"\s+(?:beat|beats|finished ahead of|came before|finished before|was ahead of)\s+" + _NAME, s):
            a, b = _nk(m.group(1)), _nk(m.group(2))
            pairs.append((a, b)); names += [a, b]; race = True
            show.setdefault(a, _clean_name(m.group(1))); show.setdefault(b, _clean_name(m.group(2)))
        for m in re.finditer(_NAME + r"\s+(?:finished\s+)?(?:right\s+|just\s+)?behind\s+" + _NAME + r"(?:\s+but\s+ahead\s+of\s+" + _NAME + r")?", s):
            a, b = _nk(m.group(1)), _nk(m.group(2))
            pairs.append((b, a)); names += [a, b]; race = True
            show.setdefault(a, _clean_name(m.group(1))); show.setdefault(b, _clean_name(m.group(2)))
            if m.group(3):
                c = _nk(m.group(3)); pairs.append((a, c)); names.append(c); show.setdefault(c, _clean_name(m.group(3)))
    if len(pairs) < 2 or (race and axes is not None) or (not race and not axes):
        return None
    order = _order_solve(pairs, names)
    if not order:
        return None
    al = ask.lower()
    k = 1
    mo = re.search(r"\b(second|third|fourth|2nd|3rd|4th)\b", al)
    if mo:
        k = _ORD[mo.group(1)]
    if race:
        mp = re.search(r"\b(?:came|finished|was|is|in)\s+(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\b", al)
        if not mp:
            return None
        k = len(order) if mp.group(1) == "last" else _ORD[mp.group(1)]
        return show[order[k - 1]] if k <= len(order) else None
    sup = [w for w in re.findall(r"[a-z]+", al) if w in _SUP]
    if len(sup) != 1:
        return None
    sgn = {s for x, s in _SUP[sup[0]] if x in axes}
    if len(sgn) != 1 or k > len(order):
        return None
    return show[order[k - 1] if sgn.pop() > 0 else order[-k]]



_NEG = re.compile(r"\b(no|not|never|isn't|aren't|doesn't|don't|cannot|can't|without|neither)\b|n't\b", re.I)
_ANTI = [("open", "closed"), ("on", "off"), ("wet", "dry"), ("true", "false"), ("lit", "dark"), ("full", "empty"),
         ("awake", "asleep"), ("present", "absent"), ("alive", "dead"), ("locked", "unlocked"), ("up", "down"),
         ("hot", "cold"), ("in", "out"), ("pass", "fail"), ("passed", "failed"), ("win", "lose"), ("won", "lost")]
_STOP = set("a an the is are was were be it its this that there in of to on at for and or if then all every each any "
            "can could does do did has have had must also some answer yes no not puzzle rule always holds assuming".split())


def _words(s):
    return {re.sub(r"(?:es|s)$", "", w) for w in re.findall(r"[a-z]+", s.lower()) if w not in _STOP and len(w) > 1}


def _contradicts(a, b):
    wa, wb = _words(a), _words(b)
    if len(wa & wb) == 0:
        return False
    if bool(_NEG.search(a)) != bool(_NEG.search(b)) and len(wa & wb) >= max(1, min(len(wa), len(wb)) - 1):
        return True
    for x, y in _ANTI:
        for p, r in ((x, y), (y, x)):
            if re.search(r"\b%s\b" % p, a.lower()) and re.search(r"\b%s\b" % r, b.lower()):
                return True
    return False


def _yesno_ask(ask):
    return re.match(r"(?i)(can|could|is|are|was|were|does|do|did|must|has|have|will)\b", ask) is not None


def part_C(q):
    ss = _sents(q)
    if len(ss) < 2:
        return None
    ask = ss[-1]
    prem = " ".join(ss[:-1])
    al = ask.lower()
    m = re.search(r"(?i)exactly one of (?:the )?(\w+) (\w+)", prem)
    if m and re.match(r"(?i)(which|who|where)\b", ask):
        n = _num(m.group(1))
        thing = _stem(m.group(2).lower())
        if n and 2 <= n <= 8:
            labels = [chr(65 + i) for i in range(int(n))]
            out = set(re.findall(r"\b(?:not|nor)\s+(?:in\s+|on\s+|under\s+|behind\s+)?(?:the\s+)?(?:%s\s+)?([A-H])\b" % thing, prem, re.I))
            out |= set(re.findall(r"\band\s+not\s+(?:in\s+)?(?:%s\s+)?([A-H])\b" % thing, prem))
            left = [x for x in labels if x not in out]
            if len(out) == n - 1 and len(left) == 1:
                return f"{thing.capitalize()} {left[0]}" if thing else left[0]
        return None
    m = re.search(r"^(.+?)\s+each\s+(?:own|have|has|owns|chose|choose|picked|ate|wear|wears|drink|drinks|play|plays)\s+(?:one|a different)\s+\w+\s*:\s*(.+?)\.", prem)
    if m:
        people = [p for p in re.split(r",\s*|\s+and\s+", m.group(1).strip()) if p]
        items = [re.sub(r"^(?:a|an|the)\s+", "", i).strip() for i in re.split(r",\s*(?:or\s+)?|\s+or\s+|\s+and\s+", m.group(2)) if i.strip()]
        if not (2 <= len(people) <= 5 and len(people) == len(items)):
            return None
        rest = prem[m.end():]
        ban, must = set(), set()
        for s in _sents(rest):
            who = [p for p in people if re.search(r"\b%s\b" % re.escape(p), s)]
            its = [i for i in items if re.search(r"\b%s\b" % re.escape(i), s)]
            if len(who) != 1 or not its:
                return None
            if _NEG.search(s):
                ban |= {(who[0], i) for i in its}
            elif len(its) == 1:
                must.add((who[0], its[0]))
            else:
                return None
        sols = []
        for perm in itertools.permutations(items):
            asg = dict(zip(people, perm))
            if any(asg[p] == i for p, i in ban) or any(asg[p] != i for p, i in must):
                continue
            sols.append(asg)
        if len(sols) != 1:
            return None
        asg = sols[0]
        qi = [i for i in items if re.search(r"\b%s\b" % re.escape(i), ask)]
        qp = [p for p in people if re.search(r"\b%s\b" % re.escape(p), ask)]
        if re.match(r"(?i)who\b", ask) and len(qi) == 1:
            return next(p for p, i in asg.items() if i == qi[0])
        if len(qp) == 1 and not qi:
            return asg[qp[0]]
        return None
    if not _yesno_ask(ask):
        return None
    cat = part_S(q)
    if cat is not None or re.search(r"(?i)\bsome\b", prem):
        return cat
    m = re.search(r"(?i)\bif\s+(.+?),\s*(?:then\s+)?(.+?)\.", prem)
    if m:
        p, qq = m.group(1), m.group(2)
        others = [s for s in _sents(prem) if not re.search(r"(?i)\bif\b", s)]
        if len(others) == 1:
            f = others[0].rstrip(".")
            ask_p = len(_words(ask) & _words(p)) >= len(_words(ask) & _words(qq)) and len(_words(ask) & _words(p)) > 0
            if _contradicts(qq, f) and ask_p and not _NEG.search(ask):
                return "No"
            if (_words(f) >= _words(p) - {"it"} and not _NEG.search(f) and not _NEG.search(p)
                    and len(_words(ask) & _words(qq)) > len(_words(ask) & _words(p)) and not _NEG.search(ask)):
                return "Yes"
        return None
    m = re.search(r"(?i)\b(?:all|every|each)\s+(.+?)\s+(?:in\s+[a-z ]+?\s+|of\s+[a-z ]+?\s+|at\s+[a-z ]+?\s+|there\s+)?(are|is|have|has|can|also)\s+(.+?)\.", prem)
    if not m:
        return None
    xw = _words(m.group(1)) - {"museum", "club", "town", "city", "zoo", "school", "farm", "shop", "garden", "puzzle"} or _words(m.group(1))
    pw = _words(m.group(3))
    facts = [s for s in _sents(prem) if not re.search(r"(?i)\b(all|every|each)\b", s)]
    if len(facts) != 1 or not xw or not pw:
        return None
    f = facts[0]
    fw = _words(f)
    aw = _words(ask)
    ask_member = bool(aw & xw) and re.match(r"(?i)(can|could|is|are|was)\b", ask) and not (aw & pw - xw)
    ask_prop = bool(aw & pw)
    fneg = bool(_NEG.search(f))
    if ask_member and fneg and fw & pw and not _NEG.search(ask):
        return "No"
    if ask_member and not fneg and (fw & pw) and not (fw & xw):
        return None
    if ask_member and not fneg and not _NEG.search(ask):
        nr = re.findall(r"\b(\d+|%s)\s+([a-z]+)" % "|".join(_NW), m.group(3).lower())
        nf = re.findall(r"\b(\d+|%s)\s+([a-z]+)" % "|".join(_NW), f.lower())
        if nr and nf and nr[0][1].rstrip("s") == nf[0][1].rstrip("s") and _num(nr[0][0]) != _num(nf[0][0]):
            return "No"
        for x, y in _ANTI + [("black", "red"), ("black", "white"), ("red", "blue"), ("green", "red")]:
            if (re.search(r"\b%s\b" % x, m.group(3).lower()) and re.search(r"\b%s\b" % y, f.lower())) or \
               (re.search(r"\b%s\b" % y, m.group(3).lower()) and re.search(r"\b%s\b" % x, f.lower())):
                return "No"
        return None
    if ask_prop and not fneg and (fw & xw) and not (aw & xw - pw) and not _NEG.search(ask):
        return "Yes"
    return None


_QUAL = set("puzzle story certain made up land there this that these those room shelf crew box museum office list".split())
_HASV = {"have", "has", "contain", "contains", "carry", "carries", "hold", "holds", "own", "owns"}


def _stem(w):
    if len(w) <= 2:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "ches", "shes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _key(text, keep_short=False):
    ws = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for w in ws:
        if w in ("a", "an", "the", "of", "in", "on", "at", "to", "be", "is", "are", "also", "and", "with", "by", "its",
                 "their", "her", "his", "it", "one", "any", "made"):
            continue
        if w in _HASV:
            out.add("HAS")
            continue
        if len(w) == 1 and not keep_short:
            continue
        out.add(_stem(w))
    return frozenset(out)


def _same(a, b):
    if not a or not b:
        return False
    ca, cb = a - _QUAL, b - _QUAL
    ca, cb = ca or a, cb or b
    return ca <= cb or cb <= ca


def part_S(q):
    ss = _sents(q)
    if len(ss) < 2:
        return None
    ask = ss[-1]
    prem = []
    for s in ss[:-1]:
        prem += [c for c in re.split(r",\s*and\s+|;\s*", s.rstrip(".")) if c]
    sub, dis, some, mem, notm = [], [], [], [], []
    for c in prem:
        c = c.strip()
        m = re.match(r"(?i)(all|every|each|no)\s+(?:of\s+)?(?:the\s+)?(.+?)\s+(are|is|have|has|contain|contains|carry|carries|can|also|feed|feeds|plays?|were|hold|holds)\s+(.+)$", c)
        if m:
            subj = _key(m.group(2))
            verb = m.group(3).lower()
            rest = m.group(4)
            if verb in ("also",):
                verb, rest = rest.split(" ", 1)[0], rest.split(" ", 1)[1] if " " in rest else ""
            pred = _key(("has " if verb in _HASV else "" if verb in ("are", "is", "were") else verb + " ") + rest)
            if m.group(1).lower() == "no":
                dis.append((subj, pred))
            else:
                sub.append((subj, pred))
            continue
        m = re.match(r"(?i)some\s+(.+?)\s+(are|is|have|has|can)\s+(.+)$", c)
        if m:
            some.append((_key(m.group(1)), _key(("has " if m.group(2).lower() in _HASV else "") + m.group(3))))
            continue
        m = re.match(r"(?i)(.+?)\s+(is|are|has|have|contains|carries)\s+(not\s+|no\s+)?(?:a\s+|an\s+)?(.+)$", c)
        if m and not re.match(r"(?i)(if|when|whenever|today)\b", c):
            z = _key(m.group(1), keep_short=True)
            v = m.group(2).lower()
            pred = _key(("has " if v in _HASV else "") + m.group(4))
            (notm if m.group(3) else mem).append((z, pred))
            continue
        return None

    def up(c):
        seen, todo = [c], [c]
        while todo:
            x = todo.pop()
            for a, b in sub:
                if _same(a, x) and not any(_same(b, y) and b == y for y in seen):
                    seen.append(b); todo.append(b)
        return seen

    def disjoint(x, y):
        for a, b in dis:
            if (any(_same(a, u) for u in up(x)) and any(_same(b, u) for u in up(y))) or \
               (any(_same(b, u) for u in up(x)) and any(_same(a, u) for u in up(y))):
                return True
        return False

    m = re.match(r"(?i)must\s+some\s+(.+?)\s+not\s+(?:be|have)\s+(.+?)\?", ask)
    if m:
        x, y = _key(m.group(1)), _key(("has " if re.search(r"(?i)\bnot have\b", ask) else "") + m.group(2))
        for a, b in some:
            for p, r in ((a, b), (b, a)):
                if _same(p, x) and disjoint(r, y):
                    return "Yes"
        return None
    m = re.match(r"(?i)must\s+some\s+(.+?)\s+(?:be|have)\s+(.+?)\?", ask)
    if m and some:
        x = _key(m.group(1))
        y = _key(("has " if re.search(r"(?i)\bhave\b", ask) else "") + m.group(2))
        for a, b in some:
            for p, r in ((a, b), (b, a)):
                if _same(p, x) and any(_same(u, y) for u in up(r)):
                    return "Yes"
        return "No"
    m = re.match(r"(?i)(?:does|is)\s+every\s+(.+?)\s+(have|be|is)?\s*(.+?)\?", ask)
    if m and sub:
        x = _key(m.group(1))
        y = _key(("has " if (m.group(2) or "").lower() == "have" else "") + m.group(3))
        return "Yes" if any(_same(u, y) for u in up(x)[1:]) else None
    m = re.match(r"(?i)can\s+(?:a|an)\s+(.+?)\s+be\s+(?:a\s+|an\s+)?(.+?)\?", ask)
    if m and dis:
        return "No" if disjoint(_key(m.group(1)), _key(m.group(2))) else None
    m = re.match(r"(?i)(?:can|could|is|was)\s+(.+?)\s+(?:be\s+)?(?:a\s+|an\s+|one of\s+)?(?:the\s+)?(.+?)\?", ask)
    if m and re.match(r"(?i)(can|could|is|was)\b", ask):
        z, cls = _key(m.group(1), keep_short=True), _key(m.group(2))
        for zz, p in notm:
            if (_same(zz, z) or zz <= {"it", "dish", "object", "sculpture"} or not zz - _QUAL) and \
               any(_same(u, p) for u in up(cls)):
                return "No"
        for zz, p in mem:
            if _same(zz, z):
                if any(_same(u, cls) for u in up(p)):
                    return "Yes"
                if disjoint(p, cls):
                    return "No"
        return None
    m = re.match(r"(?i)does\s+(.+?)\s+have\s+(.+?)\?", ask)
    if m:
        z, cls = _key(m.group(1), keep_short=True), _key("has " + m.group(2))
        for zz, p in mem:
            if _same(zz, z) and any(_same(u, cls) for u in up(p)):
                return "Yes"
    return None


def part_C2(q):
    ss = _sents(q)
    if len(ss) != 3 or not re.match(r"(?i)(can|could|is)\b", ss[-1]):
        return None
    m = re.match(r"(?i)([A-Z][a-z]+s)\s+(?:have|has)\s+(\d+|\w+)\s+([a-z]+)\.", ss[0])
    n = re.search(r"(?i)\bhas\s+(\d+|\w+)\s+([a-z]+)", ss[1])
    if not m or not n or _num(m.group(2)) is None or _num(n.group(1)) is None:
        return None
    if m.group(3).rstrip("s") != n.group(2).rstrip("s"):
        return None
    if m.group(1).lower().rstrip("s")[:5] not in ss[2].lower():
        return None
    return "No" if _num(m.group(2)) != _num(n.group(1)) else None


_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _roman(s):
    if not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s) or not s:
        return None
    t = 0
    for i, ch in enumerate(s):
        v = _ROMAN[ch]
        t += -v if i + 1 < len(s) and _ROMAN[s[i + 1]] > v else v
    return t


def _expr(text):
    t = text.lower().strip(" ?.")
    t = re.sub(r"\bthe\s+", "", t)
    toks = re.findall(r"\d+(?:\.\d+)?(?:/\d+)?|[a-z]+|[-+*/^()]", t)
    out, i = [], 0
    ops = {"plus": "+", "minus": "-", "times": "*", "multiplied": "*", "divided": "/", "over": "/", "and": None}
    while i < len(toks):
        w = toks[i]
        if re.match(r"\d", w) or w in _NW:
            out.append(str(Fraction(w) if re.match(r"\d", w) else _NW[w]))
        elif w in ("plus", "minus", "times"):
            out.append(ops[w])
        elif w in ("multiplied", "divided") and i + 1 < len(toks) and toks[i + 1] == "by":
            out.append(ops[w]); i += 1
        elif w == "factorial":
            if not out or not re.match(r"[\d.]+$", out[-1]):
                return None
            v = Fraction(out[-1])
            if v.denominator != 1 or v > 20:
                return None
            out[-1] = str(math.factorial(int(v)))
        elif w == "to" and toks[i + 1:i + 3] in (["the", "power"], ["power", "of"]) or w == "power":
            out.append("**")
            i += {"to": 2, "power": 0}[w] if w == "to" else 0
            if i + 1 < len(toks) and toks[i + 1] == "of":
                i += 1
        elif w in ("squared", "cubed"):
            out.append("**" + ("2" if w == "squared" else "3"))
        elif w in ("of", "by", "power"):
            pass
        elif w in "+-*/()":
            out.append(w)
        elif w == "^":
            out.append("**")
        else:
            return None
        i += 1
    if not out or not any(o in ("+", "-", "*", "/", "**") or o.startswith("**") for o in out):
        return None
    src = " ".join(out)
    if not re.fullmatch(r"[\d\s+\-*/().]+", src):
        return None
    if re.search(r"\*\*\s*\d{3,}", src):
        return None
    try:
        v = eval(compile(src, "<expr>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None
    return Fraction(v).limit_denominator(10 ** 6) if isinstance(v, float) else Fraction(v)


def _quoted(q):
    m = re.findall(r"['‘’\"“”]([A-Za-z][A-Za-z ]*?)['‘’\"“”](?!\w)", q)
    return m


def part_N(q):
    ql = q.lower().strip()
    rs = re.findall(r"\b([MDCLXVI]{2,})\b", q)
    if re.search(r"(?i)roman|ordinary number|as a number", q) and re.search(r"\b[MDCLXVI]+\b", q):
        m = re.search(r"\b([MDCLXVI]+)\s+(plus|minus|times|multiplied by|divided by)\s+([MDCLXVI]+)\b", q)
        if m:
            a, b = _roman(m.group(1)), _roman(m.group(3))
            if a is None or b is None or (m.group(2) == "divided by" and a % b):
                return None
            return str({"plus": a + b, "minus": a - b, "times": a * b, "multiplied by": a * b,
                        "divided by": a // b}[m.group(2)])
        vals = [_roman(r) for r in rs]
        if len(vals) == 1 and None not in vals and not re.search(r"\b(plus|minus|times|multiplied|divided)\b", ql):
            return str(vals[0])
        return None
    m = re.match(r"what is the sum of the digits (?:of|in) (.+?)\??$", ql)
    if m:
        v = _expr(m.group(1)) if not re.fullmatch(r"[\d,]+", m.group(1)) else Fraction(m.group(1).replace(",", ""))
        if v is None or v.denominator != 1:
            return None
        return str(sum(int(c) for c in str(abs(v.numerator))))
    if re.search(r"a\s*=\s*1\b.*z\s*=\s*26", ql):
        m = re.search(r"\bword\s+['\"‘“]?([A-Za-z]+)['\"’”]?", q)
        if m and re.search(r"\bsum\b|\btotal\b|\badd\b", ql):
            return str(sum(ord(c) - 96 for c in m.group(1).lower()))
        return None
    qw = _quoted(q)
    if qw:
        w = qw[-1]
        lw = w.lower()
        if re.search(r"backwards|in reverse|reversed", ql) and re.search(r"\bwrite|\bspell|\bget\b", ql) and " " not in w:
            return lw[::-1]
        if re.search(r"alphabetical order", ql) and " " not in w:
            return "".join(sorted(lw))
        if re.search(r"how many different letters", ql):
            return str(len(set(lw.replace(" ", ""))))
        m = re.search(r"how many of the letters ([a-z](?:,\s*[a-z])*(?:,?\s*(?:and|or)\s*[a-z])?) appear", ql)
        if m:
            ls = re.findall(r"\b([a-z])\b", m.group(1))
            return str(sum(1 for c in ls if c in lw))
        m = re.search(r"how many times does (?:the letter )?['\"‘“]?([a-z])['\"’”]? (?:appear|occur)", ql)
        if m:
            return str(lw.count(m.group(1)))
        if re.search(r"how many letters", ql) and " " not in w:
            return str(len(lw))
        m = re.search(r"\b(longest|shortest) word in the sentence", ql)
        if m:
            ws = re.findall(r"[a-z]+", lw)
            best = max(ws, key=len) if m.group(1) == "longest" else min(ws, key=len)
            if sum(1 for x in ws if len(x) == len(best)) != 1:
                return None
            return re.search(best, w, re.I).group(0)
        m = re.search(r"what is the (\w+) (vowel|consonant|letter) in the word", ql)
        if m and m.group(1) in _ORD:
            k = _ORD[m.group(1)]
            pool = [c for c in lw if c.isalpha() and ((c in "aeiou") == (m.group(2) == "vowel") or m.group(2) == "letter")]
            return pool[k - 1].upper() if k <= len(pool) else None
    m = re.search(r"alphabet (?:written )?backwards.*?(\w+) place", ql)
    if m and m.group(1) in _ORD:
        return chr(ord("Z") - _ORD[m.group(1)] + 1)
    m = re.search(r"how many (\w+)-letter (?:strings|codes|words|sequences) .*?from (?:the )?(\d+) .*?repeats? (?:are )?allowed", ql)
    if m and _num(m.group(1)):
        return str(int(m.group(2)) ** int(_num(m.group(1))))
    m = re.findall(r"every (\d+) (second|minute|hour|day|week|year)s?", ql)
    if len(m) >= 2 and len({u for _, u in m}) == 1 and re.search(r"together|same time|again at once|both", ql):
        return str(math.lcm(*[int(n) for n, _ in m]))
    m = re.search(r"\b(?:if\s+)?(?:1|one|a|an)\s+([a-z ]+?)\s+(?:of [a-z]+ )?(?:is|equals|=)\s+([\d.]+)\s+([a-z ]+?)[,.?]", ql)
    if m and re.match(r"how many\b", re.split(r"(?<=[.?!])\s+", ql)[-1] if "." in ql else ql):
        unit, fac, to = m.group(1).strip(), Fraction(m.group(2)), m.group(3).strip()
        n = re.search(r"how many ([a-z ]+?) (?:are )?(?:in|is|make up)\s+([\d.]+|\w+)\s+([a-z ]+?)[,?.]", ql)
        if n and _num(n.group(2)) is not None:
            to_q, u_q = n.group(1).strip(), n.group(3).strip()
            stem = lambda s: s.rstrip("s").replace("feet", "foot").replace("metre", "meter")[:4]
            if stem(u_q.split()[-1]) == stem(unit.split()[-1]) and stem(to_q.split()[-1]) == stem(to.split()[-1]):
                return _fmt(_num(n.group(2)) * fac)
        return None
    m = re.search(r"buys? .*?for \$?([\d.]+).*?sells? (?:it )?for \$?([\d.]+)", ql)
    if m and re.search(r"percent|%", ql) and re.search(r"\bcost\b|\bprofit\b", ql):
        c, s = Fraction(m.group(1)), Fraction(m.group(2))
        if c:
            return _fmt((s - c) / c * 100)
    m = re.search(r"(\w+) (?:stands|is) (\w+) places? (ahead of|behind) (\w+),? and \4 is (?:the )?(\w+)", q)
    if m and _num(m.group(2)) is not None and m.group(5).lower() in _ORD and re.search(r"(?i)what place", q):
        d = int(_num(m.group(2)))
        p = _ORD[m.group(5).lower()]
        return str(p - d if m.group(3) == "ahead of" else p + d)
    m = re.search(r"has (\d+|\w+) (\w+)\. you (?:sit|stand|are) in the (\w+) \w+ from the (front|back)", ql)
    if m and _num(m.group(1)) and m.group(3) in _ORD and re.search(r"from the (front|back)\?", ql):
        n, k = int(_num(m.group(1))), _ORD[m.group(3)]
        if re.search(r"from the (front|back)\?", ql).group(1) != m.group(4):
            return str(n - k + 1)
    m = re.search(r"(noon|midnight|\d{1,2}(?::\d\d)?\s*(?:am|pm)?) in a city at utc([+-]\d+).*?utc([+-]\d+)", ql)
    if m and re.search(r"what (?:hour|time)", ql):
        t = m.group(1)
        h = 12 if t == "noon" else 0 if t == "midnight" else int(re.match(r"\d+", t).group(0)) % 12 + (12 if "pm" in t else 0)
        return str((h + int(m.group(3)) - int(m.group(2))) % 24)
    m = re.match(r"(?:what is|what's|calculate|compute|work out)\s+(.+?)\??$", ql)
    if m:
        v = _expr(m.group(1))
        if v is not None:
            return _fmt(v)
    return None


PARTS = {"R": part_R, "C": lambda q: part_C(q) or part_C2(q), "N": part_N}


def solve(q, parts="RCN"):
    got = {}
    for p in parts:
        try:
            a = PARTS[p](q)
        except Exception:
            a = None
        if a is not None and str(a).strip():
            got[p] = str(a).strip()
    if not got or len(set(v.lower() for v in got.values())) > 1:
        return None
    p, a = next(iter(got.items()))
    return {"answer": a if a.endswith((".", "?", "!")) else a + ".", "part": p, "work": f"part {p}"}
