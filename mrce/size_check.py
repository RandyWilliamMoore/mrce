import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
UNITW = r"((?:square |cubic |sq )?[A-Za-z]+)"

TYPICAL = {
    "ant": ("mass", 3e-6, 1e-6, 5e-6), "bee": ("mass", 1e-4, 6e-5, 2e-4), "mouse": ("mass", 0.02, 0.012, 0.04),
    "sparrow": ("mass", 0.03, 0.024, 0.04), "hamster": ("mass", 0.12, 0.03, 0.2), "apple": ("mass", 0.18, 0.1, 0.3),
    "banana": ("mass", 0.12, 0.09, 0.2), "egg": ("mass", 0.06, 0.045, 0.075), "orange": ("mass", 0.15, 0.1, 0.25),
    "potato": ("mass", 0.2, 0.1, 0.4), "brick": ("mass", 2.5, 2.0, 3.6), "watermelon": ("mass", 7.0, 3.0, 15.0),
    "cat": ("mass", 4.5, 2.5, 7.0), "chicken": ("mass", 2.5, 1.5, 4.0), "rabbit": ("mass", 2.0, 1.0, 5.0),
    "dog": ("mass", 20.0, 2.0, 70.0), "baby": ("mass", 3.5, 2.5, 4.5), "child": ("mass", 25.0, 10.0, 45.0),
    "person": ("mass", 70.0, 45.0, 110.0), "man": ("mass", 80.0, 55.0, 120.0), "woman": ("mass", 65.0, 45.0, 100.0),
    "adult": ("mass", 70.0, 45.0, 120.0), "sheep": ("mass", 70.0, 45.0, 160.0), "pig": ("mass", 150.0, 50.0, 300.0),
    "lion": ("mass", 180.0, 120.0, 250.0), "tiger": ("mass", 200.0, 100.0, 300.0), "bear": ("mass", 300.0, 60.0, 700.0),
    "horse": ("mass", 500.0, 380.0, 1000.0), "cow": ("mass", 700.0, 400.0, 1100.0), "giraffe": ("mass", 1200.0, 700.0, 1900.0),
    "car": ("mass", 1400.0, 900.0, 2500.0), "rhino": ("mass", 2300.0, 800.0, 3600.0), "hippo": ("mass", 1500.0, 1300.0, 3200.0),
    "elephant": ("mass", 5000.0, 2700.0, 7000.0), "bus": ("mass", 12000.0, 8000.0, 18000.0), "truck": ("mass", 15000.0, 3000.0, 40000.0),
    "blue whale": ("mass", 140000.0, 100000.0, 190000.0), "feather": ("mass", 5e-4, 1e-5, 2e-3), "paperclip": ("mass", 1e-3, 5e-4, 1.5e-3),
    "coin": ("mass", 5e-3, 2e-3, 1e-2), "pencil": ("mass", 7e-3, 5e-3, 1e-2), "smartphone": ("mass", 0.19, 0.13, 0.24),
    "laptop": ("mass", 2.0, 1.0, 3.5), "bicycle": ("mass", 12.0, 7.0, 20.0), "piano": ("mass", 300.0, 150.0, 500.0),
    "airplane": ("mass", 80000.0, 1000.0, 400000.0), "train": ("mass", 400000.0, 100000.0, 5000000.0),
    "grape": ("mass", 5e-3, 3e-3, 8e-3), "strawberry": ("mass", 0.012, 0.007, 0.03), "pumpkin": ("mass", 5.0, 2.0, 15.0),
    "ant length": ("len", 0.005, 0.002, 0.012), "pencil length": ("len", 0.18, 0.15, 0.19), "credit card": ("len", 0.0856, 0.085, 0.086),
    "door": ("len", 2.03, 1.9, 2.4), "bed": ("len", 2.0, 1.9, 2.2), "giraffe height": ("len", 5.0, 4.3, 5.8),
    "person height": ("len", 1.7, 1.5, 1.95), "house": ("len", 8.0, 5.0, 12.0), "bus length": ("len", 12.0, 9.0, 18.0),
    "car length": ("len", 4.5, 3.5, 5.5), "football field": ("len", 105.0, 90.0, 120.0), "blue whale length": ("len", 25.0, 20.0, 30.0),
    "elephant height": ("len", 3.0, 2.5, 4.0), "school bus": ("len", 11.0, 6.0, 13.7),
    "teaspoon": ("vol", 0.005, 0.005, 0.005), "cup": ("vol", 0.24, 0.2, 0.3), "glass": ("vol", 0.25, 0.2, 0.35),
    "mug": ("vol", 0.3, 0.25, 0.45), "can of soda": ("vol", 0.355, 0.33, 0.355), "bottle": ("vol", 0.5, 0.33, 2.0),
    "bucket": ("vol", 10.0, 5.0, 20.0), "bathtub": ("vol", 200.0, 150.0, 300.0), "swimming pool": ("vol", 50000.0, 20000.0, 2500000.0),
    "olympic pool": ("vol", 2500000.0, 2500000.0, 2500000.0), "car fuel tank": ("vol", 50.0, 35.0, 80.0),
    "snail": ("speed", 0.01, 0.001, 0.013), "turtle": ("speed", 0.3, 0.1, 0.5), "walking person": ("speed", 1.4, 1.1, 1.7),
    "running person": ("speed", 3.5, 2.5, 10.4), "bicycle speed": ("speed", 5.0, 3.0, 12.0), "horse speed": ("speed", 12.0, 7.0, 20.0),
    "cheetah": ("speed", 25.0, 20.0, 33.0), "car speed": ("speed", 25.0, 13.0, 36.0), "train speed": ("speed", 40.0, 20.0, 90.0),
    "airplane speed": ("speed", 250.0, 200.0, 280.0), "sound": ("speed", 343.0, 340.0, 345.0), "light": ("speed", 3e8, 3e8, 3e8),
}
DIM_WORDS = {"heavier": ("mass", 1), "lighter": ("mass", -1), "heaviest": ("mass", 1), "lightest": ("mass", -1),
             "longer": ("len", 1), "shorter": ("len", -1), "taller": ("len", 1), "longest": ("len", 1), "shortest": ("len", -1),
             "tallest": ("len", 1), "faster": ("speed", 1), "slower": ("speed", -1), "fastest": ("speed", 1), "slowest": ("speed", -1)}
SRC = "seed"


def load_extra():
    global SRC
    p = os.path.join(HERE, "data", "typical_sizes_extra.json")
    if os.path.exists(p):
        for k, v in json.load(open(p, encoding="utf-8")).items():
            TYPICAL.setdefault(k, tuple(v))
        SRC = "seed+extra"


def typical(thing, dim=None):
    t = re.sub(r"^(?:an?|the|one)\s+", "", thing.lower().strip(" ?.,")).strip()
    cands = [t, t[:-1] if t.endswith("s") else t, t[:-2] if t.endswith("es") else t]
    suffix = {"len": ("height", "length"), "speed": ("speed",)}.get(dim, ())
    for c in cands:
        for s in suffix:
            if (c + " " + s) in TYPICAL:
                return TYPICAL[c + " " + s]
        if c in TYPICAL and (dim is None or TYPICAL[c][0] == dim):
            return TYPICAL[c]
    return None


def _num(s):
    return float(s.replace(",", ""))


def _amt(text, E):
    m = re.search(NUM + r"[\s-]*" + UNITW, text)
    if not m:
        return None
    u = E._unit(m.group(2))
    if not u or E._UNITS[u][1] is None:
        return None
    dim, f = E._UNITS[u]
    return round(_num(m.group(1)) * f, 9), dim


def _fmt(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else ("%.4g" % x)


PORTION = r"(glass(?:es)?|cups?|mugs?|servings?|jars?|bottles?|cans?|cartons?|buckets?|bags?|boxes|portions?|doses?|spoons?)"


def _fill(q, E):
    ql = q.lower()
    if not re.search(r"\bhow many\b", ql) or not re.search(r"\bfill|\bpour|\bserve|\bfit", ql):
        return None
    amts = [(m.start(), m.end(), _num(m.group(1)), E._unit(m.group(2))) for m in re.finditer(NUM + r"[\s-]*" + UNITW, q)]
    amts = [(a, b, v, u) for a, b, v, u in amts if u and E._UNITS[u][1] is not None]
    if len(amts) != 2 or E._UNITS[amts[0][3]][0] != E._UNITS[amts[1][3]][0]:
        return None
    hm = re.search(r"how many(?: full)?(?: " + NUM + r"[\s-]*" + UNITW + r")? " + PORTION, ql)
    if not hm:
        return None
    pw = hm.group(3)
    pi = None
    for i, (a, b, v, u) in enumerate(amts):
        after, before = ql[b:b + 25], ql[max(0, a - 20):a]
        if re.match(r"\s*" + PORTION, after) and re.match(r"\s*" + re.escape(pw[:4]), after) or re.search(re.escape(pw[:4]) + r"\w* of\s*$", before):
            pi = i
    if pi is None:
        return None
    ci = 1 - pi
    port = amts[pi][2] * E._UNITS[amts[pi][3]][1]
    cont = amts[ci][2] * E._UNITS[amts[ci][3]][1]
    if port <= 0:
        return None
    cw = re.match(r"\s*(?:of [a-z ]+ )?([a-z]+)", ql[amts[ci][1]:amts[ci][1] + 30])
    n = 1
    if cw:
        w = cw.group(1).rstrip("s")
        mm = re.search(r"\b(\d+) " + re.escape(w) + r"s?\b", ql)
        if mm and mm.start() != amts[ci][0]:
            n = int(mm.group(1))
    pre = ql[max(0, amts[ci][0] - 60):amts[ci][0]]
    mb = re.search(r"\b(\d+) [a-z]+(?: [a-z]+)? (?:that |which |who )?(?:each|every one|apiece)\b[a-z ]*$", pre)
    if mb and n == 1:
        n = int(mb.group(1))
    elif n == 1 and re.search(r"\b(?:each|every|per)\b[a-z ]*$", pre):
        return None
    if re.search(r"\b(each|every|per)\b", ql[amts[ci][1]:]) and n == 1 and "each" not in ql[:amts[ci][0]].split()[-3:]:
        pass
    k = math.floor(n * cont / port + 1e-9)
    return {"answer": str(k), "work": f"picture it: {n} x {_fmt(cont)} / {_fmt(port)} (same base unit) = {_fmt(n * cont / port)}, full ones {k}"}


ENT = r"(?:the |a |an )?([A-Z][a-z]+ [A-Z]\b|[A-Z]\b|[a-z]+(?: [a-z]+)?)"
CMP = {"longer": ("len", 1), "taller": ("len", 1), "shorter": ("len", -1), "heavier": ("mass", 1), "lighter": ("mass", -1),
       "more": (None, 1), "less": (None, -1), "bigger": (None, 1), "larger": (None, 1), "smaller": (None, -1)}


def _ekey(e):
    e = re.sub(r"^(?:the|a|an)\s+", "", e.strip(), flags=re.I).strip()
    return e.lower()


def _bounds(q, E):
    ents, rels = {}, []
    for cl in re.split(r"(?<=[.;?])\s+|,\s*(?:and\s+)?|\s+and\s+(?=(?:the |a |an )?[A-Za-z]+ (?:[A-Z] )?(?:is|weighs|holds|measures|has))", q):
        cl = cl.strip(" .;")
        if not cl or cl.lower().startswith(("is ", "which ", "who ", "what ", "does ", "do ")):
            continue
        m = re.match(r"^(?:the |a |an )?(.+?) (?:is |are )?(?:weighs |holds |measures |carries )?(longer|taller|shorter|heavier|lighter|more|less|bigger|larger|smaller) than (.+)$", cl, re.I)
        if m:
            e, c, rhs = _ekey(m.group(1)), m.group(2).lower(), m.group(3)
            a = _amt(rhs, E)
            if a and re.fullmatch(r"\s*" + NUM + r"[\s-]*" + UNITW + r"\s*", rhs):
                ents.setdefault(e, [None, None, a[1]])
                ents[e][2] = ents[e][2] or a[1]
                if CMP[c][1] > 0:
                    ents[e][0] = a[0] if ents[e][0] is None else max(ents[e][0], a[0])
                else:
                    ents[e][1] = a[0] if ents[e][1] is None else min(ents[e][1], a[0])
            elif not re.search(r"\d", rhs):
                rels.append((e, CMP[c][1], _ekey(rhs)))
            else:
                return None
            continue
        m = re.match(r"^(?:the |a |an )?(.+?) (?:holds|weighs|is|measures|contains|has a capacity of) (" + NUM + r"[\s-]*" + UNITW + r")$", cl, re.I)
        if m:
            a = _amt(m.group(2), E)
            if not a:
                return None
            ents[_ekey(m.group(1))] = [a[0], a[0], a[1]]
    for e, s, f in rels:
        ents.setdefault(e, [None, None, None]); ents.setdefault(f, [None, None, None])
    for _ in range(4):
        for e, s, f in rels:
            big, small = (e, f) if s > 0 else (f, e)
            if ents[small][0] is not None and (ents[big][0] is None or ents[big][0] < ents[small][0]):
                ents[big][0] = ents[small][0]
            if ents[big][1] is not None and (ents[small][1] is None or ents[small][1] > ents[big][1]):
                ents[small][1] = ents[big][1]
    return ents, rels


def _gt(ents, rels, a, b):
    for e, s, f in rels:
        if (e, f) == (a, b):
            return s > 0
        if (e, f) == (b, a):
            return s < 0
    la, ha = ents[a][0], ents[a][1]
    lb, hb = ents[b][0], ents[b][1]
    if la is not None and hb is not None and la >= hb and not (la == hb and ents[a][1] == la and ents[b][0] == hb):
        return True
    if ha is not None and lb is not None and ha <= lb:
        return False
    return None


def _short(e, q):
    m = re.fullmatch(r"([a-z]+) ([a-z])", e)
    if m:
        return m.group(2).upper()
    return re.search(re.escape(e), q, re.I).group(0) if re.search(re.escape(e), q, re.I) else e


def _compare(q, E):
    b = _bounds(q, E)
    if not b:
        return None
    ents, rels = b
    if len(ents) < 2 or not any(v[0] is not None or v[1] is not None for v in ents.values()):
        return None
    ql = q.lower()
    ask = [x for x in re.split(r"(?<=[.!])\s+", q) if "?" in x]
    m = re.match(r"^\s*(?:is|are) (?:the |a |an )?(.+?) (longer|taller|shorter|heavier|lighter|more|less|bigger|larger|smaller) than (.+?)\?", ask[0], re.I) if ask else None
    if m and re.search(r"yes or no", ql):
        e, c, rhs = _ekey(m.group(1)), m.group(2).lower(), m.group(3)
        if e not in ents:
            return None
        s = CMP[c][1]
        a = _amt(rhs, E)
        if a:
            lo, hi = ents[e][0], ents[e][1]
            if s > 0:
                res = True if lo is not None and lo >= a[0] else (False if hi is not None and hi <= a[0] else None)
            else:
                res = True if hi is not None and hi <= a[0] else (False if lo is not None and lo >= a[0] else None)
        else:
            f = _ekey(rhs)
            if f not in ents:
                return None
            g = _gt(ents, rels, e, f)
            res = None if g is None else (g if s > 0 else not g)
        if res is None:
            return None
        return {"answer": "yes" if res else "no", "work": f"picture it: bounds in base units {ents}"}
    m = re.search(r"\bwhich\b.*?\b(lightest|heaviest|longest|shortest|tallest|smallest|largest|biggest|most|least|more|less|heavier|lighter|longer|shorter|bigger|larger|smaller)\b", ql)
    if not m:
        return None
    w = m.group(1)
    s = 1 if w in ("heaviest", "longest", "tallest", "largest", "biggest", "most", "more", "heavier", "longer", "bigger", "larger") else -1
    names = list(ents)
    best = [x for x in names if all(y == x or _gt(ents, rels, x, y) is (s > 0) for y in names)]
    if len(best) != 1:
        return None
    return {"answer": _short(best[0], q), "work": f"picture it: bounds in base units {ents}"}


def _speed(q, E):
    ql = q.lower()
    m = re.search(r"\b(who|which)\b[^?]*\b(faster|slower|higher (?:average )?speed|lower (?:average )?speed|quicker)\b", ql)
    if not m:
        return None
    fast = m.group(2) in ("faster", "quicker") or m.group(2).startswith("higher")
    pairs = re.findall(r"(?:the )?([A-Z]?[a-z]+) (?:takes|took|needs|goes|went|travels|travelled|traveled|covers|covered|walks|runs|drives) " + NUM + r"[\s-]*" + UNITW, q)
    vals = []
    for name, n, u in pairs:
        uu = E._unit(u)
        if not uu or E._UNITS[uu][1] is None:
            return None
        vals.append((name, E._UNITS[uu][0], _num(n) * E._UNITS[uu][1]))
    if len(vals) != 2 or vals[0][1] != vals[1][1]:
        return None
    dim = vals[0][1]
    if dim == "time" and re.search(r"same (distance|route|track|way)", ql):
        pick = min(vals, key=lambda v: v[2]) if fast else max(vals, key=lambda v: v[2])
    elif dim == "len" and re.search(r"same (time|amount of time)|for (?:exactly )?(?:one|1|the same) (?:hour|minute)|in (?:one|1) hour", ql):
        pick = max(vals, key=lambda v: v[2]) if fast else min(vals, key=lambda v: v[2])
    else:
        return None
    if vals[0][2] == vals[1][2]:
        return None
    return {"answer": pick[0], "work": f"picture it: same {'distance' if dim == 'time' else 'time'}, {vals}"}


def _unit_number(q, E):
    ql = q.lower()
    m = re.search(r"measured in ([a-z]+) and (?:then )?in ([a-z]+)", ql)
    if not m or not re.search(r"which unit gives the (larger|bigger|smaller) number", ql):
        return None
    u1, u2 = E._unit(m.group(1)), E._unit(m.group(2))
    if not u1 or not u2 or E._UNITS[u1][0] != E._UNITS[u2][0] or E._UNITS[u1][1] is None:
        return None
    big = re.search(r"gives the (larger|bigger)", ql) is not None
    small_unit = m.group(1) if E._UNITS[u1][1] < E._UNITS[u2][1] else m.group(2)
    large_unit = m.group(2) if small_unit == m.group(1) else m.group(1)
    return {"answer": small_unit if big else large_unit, "work": "picture it: the smaller unit fits more times into the same amount"}


def _typical_compare(q, E):
    ql = q.lower().strip()
    m = re.search(r"which is (heavier|lighter|longer|shorter|taller|faster|slower)[,:]? (.+?) or (.+?)\?", ql)
    if m:
        dim, s = DIM_WORDS[m.group(1)]
        a, b = m.group(2), m.group(3)
        ta, tb = typical(a, dim), typical(b, dim)
        if not ta or not tb:
            return None
        if ta[2] > tb[3]:
            win = a if s > 0 else b
        elif tb[2] > ta[3]:
            win = b if s > 0 else a
        else:
            return None
        win = re.sub(r"^(?:an?|the)\s+", "", win)
        return {"answer": win, "work": f"typical sizes ({SRC}): {a} {ta[1:]} vs {b} {tb[1:]}"}
    m = re.search(r"(?:do|does|would|could|is|are) (\d+|a|an|one) (.+?) (?:weigh |together )?(more|less|heavier|lighter) than (\d+|a|an|one) (.+?)\?", ql)
    if m:
        n1 = 1 if m.group(1) in ("a", "an", "one") else int(m.group(1))
        n2 = 1 if m.group(4) in ("a", "an", "one") else int(m.group(4))
        ta, tb = typical(m.group(2), "mass"), typical(m.group(5), "mass")
        if not ta or not tb:
            return None
        s = 1 if m.group(3) in ("more", "heavier") else -1
        lo_a, hi_a, lo_b, hi_b = n1 * ta[2], n1 * ta[3], n2 * tb[2], n2 * tb[3]
        if lo_a > hi_b:
            res = s > 0
        elif hi_a < lo_b:
            res = s < 0
        else:
            return None
        return {"answer": "yes" if res else "no",
                "work": f"picture it: {n1} x {ta[1]} kg = {_fmt(n1 * ta[1])} kg vs {n2} x {tb[1]} kg = {_fmt(n2 * tb[1])} kg (typical sizes, {SRC})"}
    return None


SHAPES = [("fill", _fill), ("compare", _compare), ("speed", _speed), ("unitnum", _unit_number), ("typical", _typical_compare)]


def solve(q, E):
    for name, f in SHAPES:
        try:
            g = f(q, E)
        except Exception:
            g = None
        if g:
            return dict(g, solver=name)
    return None


def _agrees(math_ans, reply):
    r = str(reply).strip().lower()
    a = math_ans.strip().lower()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", a):
        nums = re.findall(r"-?\d+(?:\.\d+)?", r.replace(",", ""))
        return bool(nums) and abs(float(nums[0]) - float(a)) < 1e-6
    head = re.sub(r"^(?:the|tank|box|rope)\s+", "", r)
    return head.startswith(a) or re.match(r"^\W*" + re.escape(a) + r"\b", head) is not None


def check(q, reply, E):
    g = solve(q, E)
    if not g or _agrees(g["answer"], reply):
        return None
    return g
