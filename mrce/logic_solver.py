import itertools
import re

from sympy import symbols, And, Implies, Not
from sympy.logic.inference import satisfiable

ORDW = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "sixth": 5}
NUMW = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
UNIT = {"mm": ("len", 0.001), "cm": ("len", 0.01), "m": ("len", 1.0), "metre": ("len", 1.0), "meter": ("len", 1.0),
        "km": ("len", 1000.0), "in": ("len", 0.0254), "inch": ("len", 0.0254), "inches": ("len", 0.0254),
        "ft": ("len", 0.3048), "foot": ("len", 0.3048), "feet": ("len", 0.3048), "yard": ("len", 0.9144),
        "mile": ("len", 1609.344), "g": ("mass", 0.001), "gram": ("mass", 0.001), "kg": ("mass", 1.0),
        "kilogram": ("mass", 1.0), "lb": ("mass", 0.45359237), "pound": ("mass", 0.45359237),
        "ml": ("vol", 0.001), "l": ("vol", 1.0), "litre": ("vol", 1.0), "liter": ("vol", 1.0)}

REL = [
    ("north of", "ns", 1), ("south of", "ns", -1), ("east of", "ew", 1), ("west of", "ew", -1),
    ("to the left of", "lr", -1), ("left of", "lr", -1), ("to the right of", "lr", 1), ("right of", "lr", 1),
    ("finishes ahead of", "race", 1), ("finished ahead of", "race", 1), ("finish ahead of", "race", 1),
    ("is ahead of", "race", 1), ("was ahead of", "race", 1), ("ahead of", "race", 1), ("beats", "race", 1), ("beat", "race", 1),
    ("finished behind", "race", -1), ("finishes behind", "race", -1), ("behind", "race", -1),
    ("more expensive than", "cost", 1), ("costs more than", "cost", 1), ("cost more than", "cost", 1),
    ("cheaper than", "cost", -1), ("costs less than", "cost", -1), ("cost less than", "cost", -1),
    ("weighs more than", "mass", 1), ("weigh more than", "mass", 1), ("heavier than", "mass", 1),
    ("weighs less than", "mass", -1), ("weigh less than", "mass", -1), ("lighter than", "mass", -1),
    ("longer than", "len", 1), ("shorter than", "len", -1), ("taller than", "len", 1),
    ("older than", "age", 1), ("younger than", "age", -1), ("faster than", "speed", 1), ("slower than", "speed", -1),
    ("bigger than", "size", 1), ("larger than", "size", 1), ("smaller than", "size", -1),
    ("higher than", "height", 1), ("lower than", "height", -1),
]
GEN = re.compile(r"\b(?:has|have|had|uses|use|used|holds|hold|scored|scores|eats|ate|owns|earns|earned|gets|got|reads|read|sold|sells) (more|fewer|less) (\w+(?: \w+)?) than ")
SUP = [
    ("farthest north", "ns", 1), ("northernmost", "ns", 1), ("farthest south", "ns", -1), ("southernmost", "ns", -1),
    ("furthest north", "ns", 1), ("furthest south", "ns", -1),
    ("farthest east", "ew", 1), ("easternmost", "ew", 1), ("farthest west", "ew", -1), ("westernmost", "ew", -1),
    ("furthest east", "ew", 1), ("furthest west", "ew", -1),
    ("leftmost", "lr", -1), ("rightmost", "lr", 1),
    ("most expensive", "cost", 1), ("cheapest", "cost", -1), ("least expensive", "cost", -1),
    ("heaviest", "mass", 1), ("lightest", "mass", -1), ("longest", "len", 1), ("shortest", "len", -1),
    ("tallest", "len", 1), ("oldest", "age", 1), ("youngest", "age", -1), ("fastest", "speed", 1), ("slowest", "speed", -1),
    ("biggest", "size", 1), ("largest", "size", 1), ("smallest", "size", -1), ("highest", "height", 1), ("lowest", "height", -1),
    ("the most", None, 1), ("the least", None, -1), ("the fewest", None, -1),
]
EXT = sorted([s for s in SUP if s[1] is not None] + [
    ("on the far left", "lr", -1), ("at the far left", "lr", -1), ("on the far right", "lr", 1), ("at the far right", "lr", 1),
    ("at the left end", "lr", -1), ("at the right end", "lr", 1)], key=lambda s: -len(s[0]))
LIST_AXIS = [("from west to east", "ew", 1), ("from east to west", "ew", -1), ("from north to south", "ns", -1),
             ("from south to north", "ns", 1), ("from left to right", "lr", 1), ("from right to left", "lr", -1)]
DET = re.compile(r"^(?:and |but |while |then |so )*(?:the |a |an |this |that )?")
VERB_TAIL = re.compile(r"\s+(?:is|are|was|were|lies|lie|stands|stand|sits|sit|is located|lay|runs|ran|finishes|finished|"
                       r"finish|came|comes|costs|cost|weighs|weigh|ended up|ends up)$")
STOP = {"which", "who", "what", "whose", "is", "the", "a", "an", "of", "it", "they", "he", "she", "there", "these", "those",
        "three", "four", "five", "two", "this", "that", "each", "every", "all", "no", "none", "one"}


def _ent(s):
    s = s.strip(" ,.;:?!")
    if "," in s and re.match(r"(?:in|at|on|during|after|before) ", s.lower()):
        s = s.rsplit(",", 1)[1]
    s = VERB_TAIL.sub("", DET.sub("", s.lower().strip()))
    s = DET.sub("", s)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z]+?)s?", s)
    if m and (m.group(2) in UNIT or m.group(2) + "s" in UNIT or m.group(2) + "es" in UNIT):
        u = UNIT.get(m.group(2)) or UNIT.get(m.group(2) + "s") or UNIT.get(m.group(2) + "es")
        return ("#%s:%.9g" % (u[0], float(m.group(1)) * u[1]), s), u[0]
    m = re.fullmatch(r"([a-z]+)'s?(?: \w+){0,2}", s)
    if m:
        s = m.group(1)
    if not s or len(s.split()) > 3 or s in STOP or not re.fullmatch(r"[a-z][a-z ]*", s) or set(s.split()) & {"it", "they", "he", "she"}:
        return None, None
    return (s, s), None


def _disp(key, q):
    m = re.search(r"\b" + re.escape(key).replace(r"\ ", r"\s+") + r"\b", q, re.I)
    return m.group(0) if m else key


def _clauses(q):
    body = q.split("?")[0]
    sents = re.split(r"(?<=[.!;])\s+", body)
    if "?" in q:
        sents = sents[:-1]
    out = []
    for s in sents:
        for c in re.split(r",\s*(?:and|but|while)\s+|,\s*(?=(?:the |a |an )?[\w']+(?: [\w']+){0,2} (?:is|are|was|were|lies|finishes|finished|costs|weighs|uses|has)\b)|\s+and\s+(?=(?:the |a |an )?[\w']+(?: [\w']+){0,2} (?:is|are|was|were|lies|finishes|finished|costs|weighs|uses|has)\b)|;\s*", s):
            c = c.strip(" .;")
            if c:
                out.append(c)
    return out


def _parse_orders(q):
    ql = q.lower()
    pairs, places, values, lists = [], [], {}, []
    things, ends = [], []

    def add(k):
        if k and k[0] not in [t[0] for t in things]:
            things.append(k)

    for ax, dim, sg in LIST_AXIS:
        m = re.search(re.escape(ax) + r"[^:]*:\s*([^.?]+)", ql)
        if m:
            parts = [p for p in re.split(r",\s*(?:then\s+|and then\s+|and\s+)?|\s+then\s+", m.group(1)) if p.strip()]
            ks = [_ent(p)[0] for p in parts]
            if len(ks) < 2 or None in ks:
                return None
            for k in ks:
                add(k)
            seq = [k[0] for k in ks]
            lists.append((seq if sg > 0 else seq[::-1], dim))
    for c in _clauses(q):
        cl = c.lower()
        if any(ax in cl for ax, _, _ in LIST_AXIS):
            continue
        ml = re.fullmatch(r"(?:the )?([A-Z][a-z]+(?:, [A-Z][a-z]+)*,? and [A-Z][a-z]+)\b.*", c)
        if ml and re.search(r"\b(places|ran|raced|finished|competed|took part|entered|teams|runners)\b", cl):
            for nm in re.split(r",\s*(?:and\s+)?|\s+and\s+", ml.group(1)):
                add((nm.lower(), nm.lower()))
            continue
        hit = None
        for ph, dim, sg in REL:
            m = re.search(r"\b" + re.escape(ph) + r"\b", cl)
            if m and (hit is None or len(ph) > len(hit[0][0])):
                hit = ((ph, dim, sg), m)
        mg = GEN.search(cl + " ")
        if mg and (hit is None):
            sg = 1 if mg.group(1) == "more" else -1
            l, r = cl[:mg.start()], cl[mg.end():]
            dim = "gen:" + mg.group(2).split()[-1]
            a, ua = _ent(l); b, ub = _ent(r)
            if not a or not b:
                return None
            add(a); add(b)
            pairs.append((a[0], b[0], dim) if sg > 0 else (b[0], a[0], dim))
            continue
        if hit:
            (ph, dim, sg), m = hit
            l, r = cl[:m.start()], cl[m.end():]
            a, ua = _ent(l); b, ub = _ent(r)
            if not a or not b:
                return None
            if ub and ub != dim and not (dim in ("len",) and ub == "len"):
                return None
            add(a); add(b)
            pairs.append((a[0], b[0], dim) if sg > 0 else (b[0], a[0], dim))
            continue
        m = re.fullmatch(r"(.+?) (?:was|is|finished|finishes|came|comes|placed|ended up) (not )?(?:in )?(first|second|third|fourth|fifth|sixth|last)(?: place)?", cl)
        if m:
            a, _ = _ent(m.group(1))
            if not a:
                return None
            add(a)
            places.append((a[0], bool(m.group(2)), m.group(3)))
            continue
        m = re.fullmatch(r"(.+?) (?:weighs|weigh|is|measures|costs) (\d+(?:\.\d+)?\s*[a-z]+)(?: long| tall| heavy)?", cl)
        if m:
            a, _ = _ent(m.group(1)); v, uv = _ent(m.group(2))
            if a and v and uv:
                add(a)
                values[a[0]] = (v[0], uv)
                continue
        m = None
        for ph, d2, sg in EXT:
            m = re.fullmatch(r"(.+?) (?:is|was|sits|stands|lies|lives|comes|came|is placed|is parked|is sitting|is standing) "
                             r"(?:the )?" + re.escape(ph) + r"(?: one| of (?:them|all(?: of them)?|the \w+))?", cl)
            if m:
                a, _ = _ent(m.group(1))
                if not a:
                    return None
                add(a)
                ends.append((a[0], d2, sg))
                break
        if m:
            continue
        if (re.search(r"\b(than|of|ahead|behind|first|second|third|last|more|less|left|right|middle|end)\b", cl)
                or any(re.search(r"\b" + re.escape(ph) + r"\b", cl) for ph, _, _ in EXT)) \
                and not re.search(r"\b(no ties|there are no ties|with no ties|took the top|top \w+ places|only these)\b", cl):
            return None
    kinds = set(re.findall(r"\b(?:two|three|four|five|six|seven)\s+([a-z]+?)(?:es|s)\b", ql))
    ren = {}
    for k, _ in things:
        for kd in kinds:
            if k.endswith(" " + kd) and k[:-len(kd) - 1].strip():
                ren[k] = k[:-len(kd) - 1].strip()
    if ren:
        R = lambda x: ren.get(x, x)
        pairs = [(R(a), R(b), d) for a, b, d in pairs]
        places = [(R(a), n, w) for a, n, w in places]
        ends = [(R(a), d, s) for a, d, s in ends]
        values = {R(k): v for k, v in values.items()}
        lists = [([R(x) for x in seq], d) for seq, d in lists]
        old, things = things, []
        for k, dsp in old:
            add((R(k), R(dsp)))
    for k, d2, sg in ends:
        for t, _ in things:
            if t != k and not t.startswith("#"):
                pairs.append((k, t, d2) if sg > 0 else (t, k, d2))
    return pairs, places, values, lists, things


def _rankings(keys, pairs, places, n_places):
    for perm in itertools.permutations(keys):
        pos = {k: i for i, k in enumerate(perm)}
        if all(pos[a] < pos[b] for a, b in pairs) and all(
                (pos[k] != (n_places - 1 if w == "last" else ORDW[w])) if neg else (pos[k] == (n_places - 1 if w == "last" else ORDW[w]))
                for k, neg, w in places):
            yield perm


def solve_order(q):
    ql = q.lower()
    got = _parse_orders(q)
    if not got:
        return None
    pairs, places, values, lists, things = got
    if not (pairs or places or lists):
        return None
    dims = {d for _, _, d in pairs} | {d for _, d in lists}
    if places:
        dims.add("race")
    if len(dims) != 1:
        return None
    dim = dims.pop()
    for k, (vk, ud) in values.items():
        pairs_dim = dim if dim not in ("race",) else None
        if pairs_dim and ud != pairs_dim and not (pairs_dim == "len" and ud == "len"):
            return None
    pts = {}
    for k, (vk, ud) in values.items():
        pts.setdefault(vk, []).append(k)
    alias = {}
    for vk, ks in pts.items():
        for k in ks:
            alias[k] = vk
    for a, b, _ in pairs:
        for x in (a, b):
            if x.startswith("#"):
                pts.setdefault(x, [])
    A = lambda x: alias.get(x, x)
    P = [(A(a), A(b)) for a, b, _ in pairs]
    for seq, _ in lists:
        P += [(A(seq[i + 1]), A(seq[i])) for i in range(len(seq) - 1)]
    qs0 = re.split(r"(?<=[.!])\s+", q.split("?")[0])[-1]
    for mn in re.finditer(r"\d+(?:\.\d+)?\s*[a-z]+", qs0.lower()):
        v, uv = _ent(mn.group(0))
        if v and uv:
            if uv != dim:
                return None
            pts.setdefault(v[0], [])
    num = sorted(pts, key=lambda s: float(s.split(":")[1]))
    for i in range(len(num) - 1):
        if float(num[i].split(":")[1]) == float(num[i + 1].split(":")[1]):
            return None
        P.append((num[i + 1], num[i]))
    named = [t[0] for t in things if not t[0].startswith("#")]
    keys = sorted({A(k) for k in named} | set(num))
    if len(keys) > 7 or len(named) < 2:
        return None
    mc = re.search(r"\b(?:of the|these|the|with only these|only these)\s+(two|three|four|five|six)\b", ql)
    if mc and NUMW[mc.group(1)] != len(named):
        return None
    for n in re.findall(r"\b(?:there (?:are|were) )?(two|three|four|five|six)\s+[a-z]+?(?:es|s)\s+(?:are|were|stand|sit|sat|live|lie|hang|line up|are parked|in a (?:row|line))\b", ql) + \
            re.findall(r"\bthere (?:are|were) (two|three|four|five|six)\s+[a-z]+?(?:es|s)\b", ql):
        if NUMW[n] != len(named):
            return None
    ranks = list(_rankings(keys, P, places, len(keys)))
    if not ranks:
        return None
    qpart = ql.split(". ")[-1] if "?" in ql else ql
    qs = re.split(r"(?<=[.!])\s+", q.split("?")[0])[-1].lower()
    if re.search(r"\b(if|swap|swaps|swapped|move|moves|moved|instead|switch|switched)\b", ql):
        return None
    if any(len(ks) > 1 for ks in pts.values()):
        return None

    def real(perm):
        return [(pts[k][0] if pts.get(k) else None) if k.startswith("#") else k for k in perm
                if not k.startswith("#") or pts.get(k)]

    def agree(f):
        ans = {f(p) for p in ranks}
        return ans.pop() if len(ans) == 1 else None

    if "yes or no" in ql:
        for ph, d2, sg in REL:
            m = re.search(r"\b(?:is|was|does|did|can) (.+?) " + re.escape(ph) + r" (.+)$", qs)
            if m:
                a, _ = _ent(m.group(1)); b, _ = _ent(m.group(2))
                if not a or not b or (d2 != dim and not (dim == "race" and d2 == "race")):
                    return None
                ka, kb = A(a[0]), A(b[0])
                if ka not in keys or kb not in keys:
                    return None
                r = agree(lambda p: (p.index(ka) < p.index(kb)) == (sg > 0))
                return None if r is None else {"answer": "yes" if r else "no", "work": f"order search ({len(ranks)} rankings)"}
        return None
    m = re.search(r"immediately (east|west|north|south|left|right|ahead|behind) of (?:the )?(\w+(?: \w+)?)", qs)
    if m:
        dd = {"east": ("ew", 1), "west": ("ew", -1), "north": ("ns", 1), "south": ("ns", -1), "left": ("lr", -1),
              "right": ("lr", 1), "ahead": ("race", 1), "behind": ("race", -1)}[m.group(1)]
        x, _ = _ent(m.group(2))
        if dd[0] != dim or not x or A(x[0]) not in keys:
            return None
        def nb(p):
            r = real(p); i = r.index(x[0]); j = i - dd[1]
            return r[j] if 0 <= j < len(r) else None
        r = agree(nb)
        return None if r is None else {"answer": _disp(r, q), "work": f"order search ({len(ranks)} rankings)"}
    m = re.search(r"\b(first|second|third|fourth|fifth|sixth) from the (left|right|east|west|north|south)\b", qs)
    if m and re.search(r"\b(who|which|whose|what)\b", qs):
        d2, sg = {"left": ("lr", -1), "right": ("lr", 1), "east": ("ew", 1), "west": ("ew", -1),
                  "north": ("ns", 1), "south": ("ns", -1)}[m.group(2)]
        if d2 != dim:
            return None
        k = ORDW[m.group(1)]
        i = k if sg > 0 else -1 - k
        r = agree(lambda p: real(p)[i] if -len(real(p)) <= i < len(real(p)) else None)
        return None if r is None else {"answer": _disp(r, q), "work": f"order search ({len(ranks)} rankings)"}
    if re.search(r"\b(?:in the middle|the middle one|in the centre|in the center)\b", qs):
        if not re.search(r"\b(who|which|whose|what)\b", qs):
            return None
        r = agree(lambda p: real(p)[len(real(p)) // 2] if len(real(p)) % 2 == 1 else None)
        return None if r is None else {"answer": _disp(r, q), "work": f"order search ({len(ranks)} rankings)"}
    if dim == "race":
        m = re.search(r"\b(wins|won|win|first|second|third|fourth|fifth|last)\b", qs)
        if not m or not re.search(r"\b(who|which|whose)\b", qs):
            return None
        w = m.group(1)
        i = 0 if w in ("wins", "won", "win") else (-1 if w == "last" else ORDW[w])
        r = agree(lambda p: real(p)[i] if -len(real(p)) <= i < len(real(p)) else None)
        return None if r is None else {"answer": _disp(r, q), "work": f"race order search ({len(ranks)} rankings)"}
    for ph, d2, sg in SUP:
        if re.search(r"\b" + re.escape(ph) + r"\b", qs):
            if d2 is not None and d2 != dim:
                return None
            if d2 is None and not dim.startswith("gen:"):
                return None
            if not re.search(r"\b(who|which|whose|what)\b", qs):
                return None
            mo = re.search(r"\b(second|third|fourth|fifth) " + re.escape(ph), qs)
            i = ORDW[mo.group(1)] if mo else 0
            i = i if sg > 0 else -1 - i
            r = agree(lambda p: real(p)[i] if -len(real(p)) <= i < len(real(p)) else None)
            return None if r is None else {"answer": _disp(r, q), "work": f"order search ({len(ranks)} rankings)"}
    return None


def _stem(w):
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and re.search(r"(?:x|z|ch|sh|ss)es$", w):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _words(s):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ("a", "an", "the", "any", "certain", "that", "this", "in", "on")]


def _same(p1, p2):
    a, b = _words(p1), _words(p2)
    return bool(a) and a == b


def solve_rules(q):
    ql = q.lower()
    if "yes or no" not in ql:
        return None
    sents = [s.strip() for s in re.split(r"(?<=[.])\s+|,\s*and\s+", q.split("?")[0]) if s.strip()]
    rules, facts = [], []
    for s in sents[:-1] if len(sents) > 1 else []:
        sl = s.lower().rstrip(".")
        m = re.fullmatch(r"(?:all|every|each) (.+?) (are|is|do|does|wear|wears|lie|lies|have|has|can|live|lives|eat|eats) (.+)", sl)
        if m:
            subj, v, pred = m.group(1), m.group(2), m.group(3)
            pred = pred if v in ("are", "is", "do", "does", "can") else v + " " + pred
            rules.append(("all", subj, pred))
            continue
        m = re.fullmatch(r"no (.+?) (?:are|is|can) (.+)", sl)
        if m:
            rules.append(("no", m.group(1), m.group(2)))
            continue
        m = re.fullmatch(r"(.+?) (does not|do not|doesn't|is not|isn't|cannot|can't) (.+)", sl)
        if m:
            facts.append((m.group(1), False, m.group(3)))
            continue
        m = re.fullmatch(r"(.+?) (?:is|are) (?:an? )?(.+)", sl)
        if m:
            facts.append((m.group(1), True, m.group(2)))
            continue
        return None
    if not rules:
        return None
    last = sents[-1].lower()
    m = re.fullmatch(r"(?:is|can|could|does|was) (.+)", last.rstrip("."))
    if not m:
        return None
    rest = m.group(1)
    ma = re.match(r"any (\w+(?: (?:in|on|of) (?:the |that |this |a )?\w+)?) ", rest)
    if ma and not facts:
        qx = ma.group(0).strip()
        facts.append((qx, True, ma.group(1)))
    else:
        norm = lambda s: re.sub(r"^(?:the|a|an) ", "", s.strip().lower())
        subs = {norm(x) for x, _, _ in facts}
        if len(subs) != 1:
            return None
        sub = subs.pop()
        qx = None
        for cand in (sub, "the " + sub, "it", "he", "she", "they"):
            if rest.startswith(cand + " "):
                qx = cand
                break
        if qx is None:
            return None
    qp = re.sub(r"^(?:be )?(?:an? )?", "", rest[len(qx):].strip())
    if not qp:
        return None
    preds = {}

    def sym(p):
        for k in preds:
            if _same(k, p):
                return preds[k]
        preds[p] = symbols("p%d" % len(preds))
        return preds[p]

    kb = []
    for kind, a, b in rules:
        a_in = re.sub(r" (?:in|on|of) .+$", "", a)
        sa = sym(a)
        sb = sym(b)
        kb.append(Implies(sa, sb) if kind == "all" else Implies(sa, Not(sb)))
        if a_in != a:
            preds.setdefault(a_in, sa)
    for x, pos, p in facts:
        s = sym(p)
        kb.append(s if pos else Not(s))
    COL = {"red", "yellow", "blue", "green", "white", "black", "orange", "purple", "pink", "brown"}
    cols = [(k, v) for k, v in preds.items() if _words(k) and _words(k)[0] in COL and len(_words(k)) == 1]
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            kb.append(Not(And(cols[i][1], cols[j][1])))
    target = None
    for k, v in preds.items():
        if _same(k, qp) or (_words(qp) and set(_words(qp)) <= set(_words(k)) and _words(qp)[-1] == _words(k)[-1]):
            target = v
            break
    if target is None:
        if _words(qp) == ["odd"]:
            for k, v in preds.items():
                if _words(k)[-1:] == ["even"]:
                    target = Not(v)
        if target is None:
            return None
    base = And(*kb)
    if not satisfiable(base):
        return None
    can_true = bool(satisfiable(And(base, target)))
    can_false = bool(satisfiable(And(base, Not(target))))
    if can_true and can_false:
        return None
    return {"answer": "yes" if not can_false else "no", "work": "sympy.logic satisfiable over grounded all/no rules"}


def solve(q):
    for f in (solve_order, solve_rules):
        try:
            r = f(q)
        except Exception:
            r = None
        if r is not None:
            return r
    return None
