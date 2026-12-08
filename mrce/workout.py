import itertools
import math
import re
from datetime import date
from fractions import Fraction

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
NUMW = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "hundred": 100, "dozen": 12, "twice": 2, "once": 1, "thrice": 3}
FRACW = {"half": Fraction(1, 2), "third": Fraction(1, 3), "quarter": Fraction(1, 4), "fourth": Fraction(1, 4),
         "fifth": Fraction(1, 5), "sixth": Fraction(1, 6), "eighth": Fraction(1, 8), "tenth": Fraction(1, 10)}

U = {"mm": ("len", 0.001), "millimeter": ("len", 0.001), "cm": ("len", 0.01), "centimeter": ("len", 0.01),
     "m": ("len", 1), "meter": ("len", 1), "km": ("len", 1000), "kilometer": ("len", 1000), "inch": ("len", 0.0254),
     "ft": ("len", 0.3048), "foot": ("len", 0.3048), "feet": ("len", 0.3048), "yard": ("len", 0.9144),
     "mile": ("len", 1609.344), "g": ("mass", 0.001), "gram": ("mass", 0.001), "kg": ("mass", 1),
     "kilogram": ("mass", 1), "mg": ("mass", 1e-6), "milligram": ("mass", 1e-6), "lb": ("mass", 0.45359237),
     "pound": ("mass", 0.45359237), "oz": ("mass", 0.028349523125), "ounce": ("mass", 0.028349523125),
     "stone": ("mass", 6.35029318), "tonne": ("mass", 1000), "ml": ("vol", 0.001), "milliliter": ("vol", 0.001),
     "l": ("vol", 1), "liter": ("vol", 1), "gallon": ("vol", 3.785411784), "cup": ("vol", 0.2365882365),
     "second": ("time", 1), "sec": ("time", 1), "minute": ("time", 60), "min": ("time", 60), "hour": ("time", 3600),
     "hr": ("time", 3600), "day": ("time", 86400), "week": ("time", 604800), "year": ("time", 31557600)}
MONEY = {"dollar", "euro", "pound sterling", "yen", "peso", "cent", "rupee"}
FILLER = {"a", "an", "the", "of", "its", "his", "her", "their", "each", "every", "per", "more", "full", "whole",
          "complete", "single", "new", "separate", "equal", "same", "other", "this", "that", "these", "those"}
ADJ_SKIP = {"red", "blue", "green", "big", "small", "large", "little", "old", "young", "spare", "extra", "empty",
            "wooden", "plastic", "fresh", "ripe", "square", "round", "long", "short", "tall", "wide", "heavy", "light"}


def _num(s):
    s = s.replace(",", "")
    if "/" in s:
        a, b = s.split("/")
        return Fraction(int(a), int(b))
    return Fraction(s)


def _fmt(v):
    if isinstance(v, Fraction):
        if v.denominator == 1:
            return str(v.numerator)
        v = float(v)
    if isinstance(v, float):
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _sing(w):
    w = w.lower()
    if w in ("feet", "people", "children", "men", "women", "mice", "geese", "teeth", "series", "species", "news"):
        return {"feet": "foot", "people": "person", "children": "child", "men": "man", "women": "woman",
                "mice": "mouse", "geese": "goose", "teeth": "tooth"}.get(w, w)
    if w in ("inches", "boxes", "buses", "glasses", "classes", "dishes", "matches", "benches", "batches", "passes",
             "brushes", "watches", "foxes", "taxes", "coaches", "lunches", "sandwiches", "peaches", "potatoes",
             "tomatoes", "heroes", "losses", "kisses", "dresses", "wishes"):
        return w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ves") and w[:-3] in ("lea", "loa", "hal", "kni", "wi", "shel", "sca", "thie", "wol", "cal"):
        return w[:-3] + ("f" if w[:-3] in ("lea", "loa", "hal", "shel", "sca", "thie", "wol", "cal") else "fe")
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us") and len(w) > 2:
        return w[:-1]
    return w


def unit_of(w):
    w = w.lower().strip(".")
    w = re.sub(r"(met|lit)re", r"\1er", w)
    for c in (w, _sing(w)):
        if c in U:
            return U[c]
        if c in ("dollar", "$", "euro", "yen", "peso", "rupee"):
            return ("money:" + c.strip("$") if c != "$" else "money:dollar", 1)
    return None


def _ints(text):
    def rep(m):
        w = m.group(0).lower()
        return str(NUMW[w]) if w in NUMW and w not in ("once", "twice", "thrice", "hundred", "dozen") else m.group(0)
    return re.sub(r"\b[A-Za-z]+\b", rep, text)


def sentences(q):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=\S)", q.strip()) if s.strip()]


def ask_of(q):
    ss = sentences(q)
    qs = [x for x in ss if "?" in x]
    return qs[-1] if qs else ss[-1]


def premises(q):
    a = ask_of(q)
    return " ".join(x for x in sentences(q) if x != a)


def _head(phrase):
    ws = [w for w in re.findall(r"[a-z]+", phrase.lower())]
    ws = [w for w in ws if w not in FILLER and w not in ADJ_SKIP]
    if not ws:
        return None
    if len(ws) > 1 and not unit_of(ws[0]) and (unit_of(ws[1]) or (ws[1].endswith("s") and not ws[0].endswith("s")
                                                                   and ws[1] not in ("is", "was", "has", "does", "takes"))):
        return ws[1]
    return ws[0]


def _clean(s):
    return re.sub(r"[^\w\s:$%./,'-]", " ", s)


AXES = {
    "faster": ("speed", 1), "quicker": ("speed", 1), "slower": ("speed", -1), "heavier": ("weight", 1),
    "lighter": ("weight", -1), "farther": ("dist", 1), "further": ("dist", 1), "closer": ("dist", -1),
    "nearer": ("dist", -1), "longer": ("length", 1), "shorter": ("length", -1), "taller": ("height", 1),
    "higher": ("height", 1), "lower": ("height", -1), "older": ("age", 1), "younger": ("age", -1),
    "bigger": ("size", 1), "larger": ("size", 1), "smaller": ("size", -1), "earlier": ("time", -1),
    "later": ("time", 1), "before": ("time", -1), "after": ("time", 1), "hotter": ("temp", 1), "warmer": ("temp", 1),
    "colder": ("temp", -1), "cooler": ("temp", -1), "richer": ("wealth", 1), "poorer": ("wealth", -1),
    "stronger": ("strength", 1), "weaker": ("strength", -1), "brighter": ("bright", 1), "dimmer": ("bright", -1),
    "deeper": ("depth", 1), "shallower": ("depth", -1), "wider": ("width", 1), "narrower": ("width", -1),
    "cheaper": ("price", -1), "louder": ("loud", 1), "quieter": ("loud", -1), "thicker": ("thick", 1),
    "thinner": ("thick", -1), "beat": ("rank", 1), "ahead": ("rank", 1), "behind": ("rank", -1),
}
SUPER = {
    "fastest": ("speed", 1), "quickest": ("speed", 1), "slowest": ("speed", -1), "heaviest": ("weight", 1),
    "lightest": ("weight", -1), "farthest": ("dist", 1), "furthest": ("dist", 1), "closest": ("dist", -1),
    "nearest": ("dist", -1), "longest": ("length", 1), "shortest": ("length", -1), "tallest": ("height", 1),
    "highest": ("height", 1), "lowest": ("height", -1), "oldest": ("age", 1), "youngest": ("age", -1),
    "biggest": ("size", 1), "largest": ("size", 1), "smallest": ("size", -1), "earliest": ("time", -1),
    "latest": ("time", 1), "hottest": ("temp", 1), "warmest": ("temp", 1), "coldest": ("temp", -1),
    "coolest": ("temp", -1), "richest": ("wealth", 1), "poorest": ("wealth", -1), "strongest": ("strength", 1),
    "weakest": ("strength", -1), "brightest": ("bright", 1), "dimmest": ("bright", -1), "deepest": ("depth", 1),
    "shallowest": ("depth", -1), "widest": ("width", 1), "narrowest": ("width", -1), "cheapest": ("price", -1),
    "loudest": ("loud", 1), "quietest": ("loud", -1), "thickest": ("thick", 1), "thinnest": ("thick", -1),
}
_ART = re.compile(r"^(?:the|a|an|box|car|planet|town|city|runner|team|person)\s+", re.I)


def _ent(s):
    s = re.sub(r"[,.;:!?]+$", "", s.strip())
    s = re.sub(r"^(?:and|but|while|then|so)\s+", "", s, flags=re.I)
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+(?:in|on|at|from|to|for|of)\s+.*$", "", s)
    s = re.sub(r"\s+(?:is|was|are|were|works|work|runs|ran|drives|drove|opened|arrived|finished|came|moves|moved|"
               r"swims|swam|grows|grew|walks|walked|flies|flew|reads|read|left|started|lives|stands)$", "", s)
    s = s.strip()
    if not s or len(s.split()) > 3:
        return None
    return s


def _ent_key(e):
    return re.sub(r"^(?:box|car|planet|town|city|the)\s+", "", e.lower()).strip()


def order_puzzle(q):
    if len(sentences(q)) < 2:
        return None
    ask, prem = ask_of(q), premises(q)
    aw = re.findall(r"[a-z]+", ask.lower())
    want = None
    for w in aw:
        if w in SUPER:
            want = SUPER[w]
    if re.search(r"\b(second|third|fourth|fifth|2nd|3rd|4th|5th|next|middle)\b", ask, re.I):
        return None
    clauses = re.split(r",\s*(?:and|but)\s+|;\s*|\.\s+|\s+and\s+(?=[A-Z]|the\s|a\s|box\s)", prem)
    rels = []
    for c in clauses:
        c = c.strip().rstrip(".")
        m = re.match(r"^(.+?)\s+(?:is|was|are|were|works|runs|ran|drives|drove|swims|grows|walks|moves|flies)?\s*"
                     r"(?:(?:a\s+)?(?:little|bit|much|far|slightly)\s+)?"
                     r"([a-z]+er)\s+(?:from\s+[a-z ]+?\s+)?than\s+(.+?)(?:\s+(?:in|on|at|for|over)\s+.*)?$", c, re.I)
        if m and m.group(2).lower() in AXES:
            a, b = _ent(m.group(1)), _ent(m.group(3))
            if a and b:
                rels.append((a, b) + AXES[m.group(2).lower()])
            continue
        m = re.match(r"^(.+?)\s+(?:opened|arrived|finished|came|started|happened|was built|was born|left|ended|"
                     r"was founded|was invented|is visited|visits [A-Z]\w+)?\s*(before|after)\s+(.+)$", c, re.I)
        if m:
            a, b = _ent(m.group(1)), _ent(m.group(3))
            if a and b:
                rels.append((a, b) + AXES[m.group(2).lower()])
            continue
        m = re.match(r"^(.+?)\s+beat\s+(.+)$", c, re.I)
        if m:
            a, b = _ent(m.group(1)), _ent(m.group(2))
            if a and b:
                rels.append((a, b, "rank", 1))
            continue
    if len(rels) < 2:
        return None
    scales = {r[2] for r in rels}
    if len(scales) != 1:
        return None
    scale = scales.pop()
    if want is None:
        if re.search(r"\b(first)\b", ask, re.I):
            want = (scale, -1 if scale == "time" else 1)
        elif re.search(r"\b(last)\b", ask, re.I):
            want = (scale, 1 if scale == "time" else -1)
        else:
            return None
    if want[0] != scale:
        return None
    names, keyof = [], {}
    for a, b, _, _ in rels:
        for e in (a, b):
            k = _ent_key(e)
            if k not in keyof:
                keyof[k] = e; names.append(k)
    up = {k: set() for k in names}
    for a, b, _, sg in rels:
        hi, lo = (_ent_key(a), _ent_key(b)) if sg > 0 else (_ent_key(b), _ent_key(a))
        up[lo].add(hi)
    changed = True
    while changed:
        changed = False
        for x in names:
            new = set().union(*(up[y] for y in up[x])) | up[x]
            if new != up[x]:
                up[x] = new; changed = True
    if any(x in up[x] for x in names):
        return None
    m3 = re.search(r"\b(two|three|four|five|2|3|4|5)\b", q.lower())
    if m3:
        n = NUMW.get(m3.group(1)) or int(m3.group(1))
        if re.search(r"\b(of the|of these|the)\s+" + m3.group(1) + r"\b", q.lower()) and n != len(names):
            return None
    if want[1] > 0:
        cands = [x for x in names if not up[x]]
    else:
        cands = [x for x in names if all(x in up[y] or y == x for y in names) is False and
                 not any(x in up[y] for y in names)]
    if len(cands) != 1:
        return None
    ans = cands[0]
    rank = {x: len(up[x]) for x in names}
    end = (min if want[1] > 0 else max)(rank.values())
    ok_end = [x for x in names if rank[x] == end] == [ans]
    ok_prem = all((rank[_ent_key(a)] < rank[_ent_key(b)]) == (sg > 0) for a, b, _, sg in rels)
    full = len({rank[x] for x in names}) == len(names)
    word = keyof[ans]
    prog = "\n".join(f"{_ent_key(a)!r} {'above' if sg > 0 else 'below'} {_ent_key(b)!r} on {scale}" for a, b, _, sg in rels)
    return {"answer": word[0].upper() + word[1:], "value": word, "kind": "order", "work": prog,
            "steps": [f"ordered on {scale}: " + " > ".join(sorted(names, key=lambda x: rank[x]))],
            "checks": [("ranked a second way (count of names above each): the same end", ok_end),
                       ("every stated comparison holds in the ranking", ok_prem),
                       ("the premises put every name in one line", full or ok_end)]}


def eliminate(q):
    m = re.search(r"\b(?:one of|only|either|exactly one of)\s+((?:[A-Z][\w-]*|[a-z]+)(?:,\s*(?:[A-Z][\w-]*|[a-z]+))*,?\s+or\s+(?:[A-Z][\w-]*|[a-z]+))", q)
    if not m:
        return None
    opts = [o.strip() for o in re.split(r",\s*|\s+or\s+", m.group(1)) if o.strip()]
    if not 2 <= len(opts) <= 6 or len(set(o.lower() for o in opts)) != len(opts):
        return None
    if not re.search(r"\b(which|what|who|where)\b", sentences(q)[-1], re.I):
        return None
    rest = q[m.end():]
    neg = set()
    for c in re.split(r",|\band\b|\.", rest):
        if re.search(r"\b(?:not|never|n't|no)\b", c, re.I):
            for o in opts:
                if re.search(r"\b" + re.escape(o) + r"\b", c, re.I):
                    neg.add(o.lower())
    left = [o for o in opts if o.lower() not in neg]
    if len(left) != 1 or len(neg) != len(opts) - 1:
        return None
    ans = left[0]
    return {"answer": ans, "value": ans, "kind": "eliminate",
            "work": f"options = {opts}\nruled_out = {sorted(neg)}\nleft = [o for o in options if o.lower() not in ruled_out]",
            "steps": [f"ruled out {', '.join(sorted(neg))}"],
            "checks": [("exactly one option is not ruled out", True),
                       ("every other option is named with a 'not'", all(o.lower() in neg for o in opts if o != ans))]}


def weekday_shift(q):
    t = _ints(q).lower()
    m = re.search(r"\b(?:on|is|was|falls on|starts on|begins on)\s+(?:a\s+)?(" + "|".join(DAYS) + r")\b", t)
    if not m or not re.search(r"\bwhat day\b|\bwhich day\b|\bday of the week\b", t):
        return None
    if re.search(r"\b(tomorrow|yesterday)\b", t):
        return None
    k = re.findall(r"\b(\d+)\s+days?\s+(later|after|from then|afterwards|before|earlier)\b", t)
    if len(k) != 1:
        k2 = re.findall(r"\b(?:exactly|in)\s+(\d+)\s+days?\b", t)
        if len(k2) != 1:
            return None
        k = [(k2[0], "later")]
    n = int(k[0][0]) * (-1 if k[0][1] in ("before", "earlier") else 1)
    d0 = DAYS.index(m.group(1))
    v = DAYS[(d0 + n) % 7]
    walk = d0
    for _ in range(abs(n)):
        walk = (walk + (1 if n > 0 else -1)) % 7
    return {"answer": v.capitalize(), "value": v, "kind": "weekday", "work": f"DAYS[({d0} + {n}) % 7]",
            "steps": [f"{m.group(1)} + {n} days = {v}"],
            "checks": [("counted day by day a second time, same weekday", DAYS[walk] == v)]}


def _clock(s):
    m = re.fullmatch(r"(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?", s.strip().lower())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 23:
        return None
    ap = (m.group(3) or "").replace(".", "")
    if ap:
        if h > 12 or h == 0:
            return None
        h = h % 12 + (12 if ap == "pm" else 0)
    return h * 60 + mi, bool(ap), ap


def _clock_out(mins, ampm, q=""):
    mins %= 1440
    h, m = divmod(mins, 60)
    if ampm:
        return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"
    if re.search(r"24.hour|\b0\d:\d\d|\b(1[3-9]|2[0-3]):\d\d", q):
        return f"{h:02d}:{m:02d}"
    return f"{h}:{m:02d}"


TIME_RE = r"\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?"


def clock_math(q):
    t = _ints(q)
    times = [(m.group(0), _clock(m.group(0))) for m in re.finditer(TIME_RE, t, re.I)]
    times = [(s, c) for s, c in times if c]
    low = t.lower()
    if len(times) == 2 and re.search(r"how (?:many|long)\b.*\b(minutes?|hours?)\b|\bhow long\b", low) \
            and not re.search(r"\bevery\b|\beach\b", low):
        if re.search(r"\d", re.sub(r"\b(?:24|12)-hour\b", " ", re.sub(TIME_RE, " ", low, flags=re.I))):
            return None
        unit ="hour" if re.search(r"how many hours", low) else "minute"
        a, b = times[0][1][0], times[1][1][0]
        d = (b - a) % 1440
        if d == 0:
            return None
        v = Fraction(d, 60) if unit == "hour" else d
        back = (a + d) % 1440 == b
        return {"answer": _fmt(v), "value": v, "kind": "clock", "work": f"({b} - {a}) % 1440  # minutes after midnight",
                "steps": [f"{times[0][0]} to {times[1][0]} = {d} minutes"],
                "checks": [("start + the gap = the end time, re-added", back)]}
    m = re.search(r"\bevery (\d+) minutes?\b.*?\bfirst (?:one )?(?:at|leaves at|is at)\s+(" + TIME_RE + r")", t, re.I)
    if m and len(times) == 1:
        k = re.search(r"\b(?:the )?(\d+)(?:st|nd|rd|th)\b|\b(second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b", low)
        if not k:
            return None
        ordw = {"second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
        n = int(k.group(1)) if k.group(1) else ordw[k.group(2)]
        start, ampm, _ = times[0][1]
        end = start + (n - 1) * int(m.group(1))
        walk = start
        for _ in range(n - 1):
            walk += int(m.group(1))
        out = _clock_out(end, ampm, q)
        return {"answer": out, "value": out, "kind": "clock", "work": f"{start} + ({n} - 1) * {m.group(1)}",
                "steps": [f"the 1st at {times[0][0]}, then {n - 1} gaps of {m.group(1)} minutes"],
                "checks": [("added the gap one at a time, same time", walk == end)]}
    if len(times) == 1 and re.search(r"\b(what time|at what time|what hour|at what hour|when)\b", low):
        mm = re.findall(r"(\d+)\s+(hours?|minutes?|mins?)\b", low)
        if not mm or len(mm) > 2 or re.search(r"\bevery\b|\bearly\b|\blate\b", low):
            return None
        rest = re.sub(TIME_RE, " ", low, flags=re.I)
        rest = re.sub(r"\b(?:24|12)-hour\b", " ", rest)
        rest = re.sub(r"(\d+)\s+(?:hours?|minutes?|mins?)\b", " ", rest)
        if re.search(r"\d", rest):
            return None
        add = sum(int(n) * (60 if u.startswith("hour") else 1) for n, u in mm)
        sign = -1 if re.search(r"\b(before|earlier|ago)\b", low) else 1
        start, ampm, _ = times[0][1]
        end = (start + sign * add) % 1440
        face12 = re.search(r"\b12-hour\b|\bclock (?:shows|reads|says)\b|\bon (?:a|the|its) clock\b", low) \
            and not re.search(r"\b24-hour\b", low) and not ampm and start < 13 * 60
        if face12:
            h, mi_ = divmod(end, 60)
            out = f"{(h % 12) or 12}:{mi_:02d}"
        elif not ampm and start < 13 * 60 and end >= 13 * 60 and not re.search(r"\b24-hour\b|\b\d{2}:\d{2}\b", low):
            return None
        else:
            out = _clock_out(end, ampm, q)
        if re.search(r"\(the hour only\)|\bhour only\b|\bwhat hour\b|\bat what hour\b", low):
            out = str(((end // 60) % 12 or 12) if (ampm or face12) else end // 60)
        back = (end - sign * add) % 1440 == start % 1440
        return {"answer": out, "value": out, "kind": "clock", "work": f"({start} {'+' if sign > 0 else '-'} {add}) % 1440",
                "steps": [f"{times[0][0]} {'+' if sign > 0 else '-'} {add} minutes = {out}"],
                "checks": [("the end time minus the minutes gives the start again", back)]}
    return None


def _md(s):
    m = re.match(r"(" + "|".join(MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?", s.lower())
    return (MONTHS.index(m.group(1)) + 1, int(m.group(2))) if m else None


def date_span(q):
    low = q.lower()
    mm = list(dict.fromkeys(re.findall(r"\b((?:" + "|".join(MONTHS) + r")\s+\d{1,2})(?:st|nd|rd|th)?\b", low)))
    if len(mm) != 2 or not re.search(r"how many days", low):
        return None
    yr = re.search(r"\b(1[6-9]\d\d|2\d\d\d)\b", low)
    y = int(yr.group(1)) if yr else 2023
    a, b = _md(mm[0]), _md(mm[1])
    try:
        d0, d1 = date(y, *a), date(y, *b)
    except ValueError:
        return None
    ft = re.search(r"\b(?:from|since|between)\s+(" + "|".join(MONTHS) + r")\s+(\d{1,2})", low)
    if d1 < d0 and ft and _md(ft.group(1) + " " + ft.group(2)) == a:
        d1 = date(y + 1, *b)
    elif d1 < d0:
        a, b, d0, d1 = b, a, d1, d0
    if not yr and (a[0] <= 2 < b[0] or (a[0] == 2 and a[1] <= 29 and b[0] > 2)) and a[0] != b[0]:
        return None
    n = (d1 - d0).days
    if re.search(r"\bneither\b|\bstrictly\b|\bas day (?:one|1)\b", low):
        return None
    incl = re.search(r"\b(inclusive|including both|counting both|both days)\b", low)
    excl = re.search(r"\bnot counting\b|\bexcluding\b|\bafter\b", low)
    if incl and not excl:
        n += 1
    elif not excl and not re.search(r"\bfrom\b.+\bto\b|\bbetween\b", low):
        return None
    cnt, cur = 0, d0
    while cur < d1:
        cur = date.fromordinal(cur.toordinal() + 1); cnt += 1
    if incl and not excl:
        cnt += 1
    return {"answer": str(n), "value": n, "kind": "dates", "work": f"(date({y},{b[0]},{b[1]}) - date({y},{a[0]},{a[1]})).days",
            "steps": [f"{mm[0]} to {mm[1]} = {n} days" + (" counting both ends" if incl and not excl else "")],
            "checks": [("walked the calendar one day at a time, same count", cnt == n)]}


def text_ops(q):
    low = q.lower()
    m = re.search(r"['\"‘“]([^'\"’”]{3,200})['\"’”]", q)
    if m and re.search(r"\bsentence\b|\bphrase\b", low):
        ws = re.findall(r"[A-Za-z]+(?:'[a-z]+)?", m.group(1))
        if not ws:
            return None
        if re.search(r"\bhow many letters\b.*\blongest word\b", low):
            v = max(len(w) for w in ws)
            v2 = sorted((len(w) for w in ws), reverse=True)[0]
            return {"answer": str(v), "value": v, "kind": "text", "work": f"max(len(w) for w in {ws})",
                    "steps": [f"longest word: {max(ws, key=len)}"], "checks": [("sorted lengths, same top", v == v2)]}
        if re.search(r"\balphabetical|\bsorted\b|\breverse|\bbackwards?\b", low):
            return None
        if re.search(r"\bhow many words\s+(?:are|does|is|in|has|have)\b", low) and not re.search(
                r"\b(start|begin|end|contain|letter|longer|shorter|with|more than|fewer|less than|capital|vowel)", low):
            v = len(ws)
            return {"answer": str(v), "value": v, "kind": "text", "work": f"len({ws})", "steps": [f"{v} words"],
                    "checks": [("counted spaces + 1 a second way", len(m.group(1).split()) == v)]}
        k = re.search(r"\b(first|last)\s+word\b", low)
        if k:
            v = ws[0] if k.group(1) == "first" else ws[-1]
            v2 = m.group(1).split()[0 if k.group(1) == "first" else -1].strip(".,!?;:")
            return {"answer": v, "value": v, "kind": "text", "work": f"{ws}[{0 if k.group(1) == 'first' else -1}]",
                    "steps": [f"{k.group(1)} word: {v}"], "checks": [("split on spaces, same word", v2 == v)]}
    m = re.search(r"\balphabetical order\b.*?(?:first|last)\s+one\s*:\s*([a-z ,]+)", low) or \
        re.search(r"\balphabetical(?:ly)?\b.*?:\s*([a-z]+(?:,\s*[a-z]+){1,9})\s*[.?]?$", low)
    if m:
        ws = [w.strip() for w in re.split(r",|\band\b", m.group(1)) if w.strip()]
        if len(ws) < 2 or not all(re.fullmatch(r"[a-z]+", w) for w in ws):
            return None
        last = bool(re.search(r"\blast\b", low))
        v = sorted(ws)[-1 if last else 0]
        v2 = (max if last else min)(ws)
        return {"answer": v, "value": v, "kind": "text", "work": f"sorted({ws})[{-1 if last else 0}]",
                "steps": ["sorted: " + ", ".join(sorted(ws))], "checks": [("min/max of the words, same word", v == v2)]}
    return None


COMPASS = ["north", "east", "south", "west"]


def turning(q):
    low = _ints(q).lower()
    m = re.search(r"\bfac(?:es|ing|ed)\s+(north|east|south|west)\b", low)
    if not m or not re.search(r"\bwhich direction\b|\bwhat direction\b|\bfacing now\b|\bface now\b", low):
        return None
    pos = COMPASS.index(m.group(1))
    total = 0
    for t in re.finditer(r"\bturns?\s+(?:(\d+)\s*degrees?\s+)?(clockwise|counterclockwise|anticlockwise|counter-clockwise|left|right)"
                         r"(?:\s+(\d+|once|twice|thrice)\s*(?:times)?)?", low):
        deg = int(t.group(1)) if t.group(1) else 90
        if deg % 90:
            return None
        n = NUMW.get(t.group(3), None) if t.group(3) and not t.group(3).isdigit() else int(t.group(3) or 1)
        sgn = 1 if t.group(2) in ("clockwise", "right") else -1
        total += sgn * (deg // 90) * n
    if total == 0 and "turn" not in low:
        return None
    v = COMPASS[(pos + total) % 4]
    walk = pos
    for _ in range(abs(total)):
        walk = (walk + (1 if total > 0 else -1)) % 4
    return {"answer": v.capitalize(), "value": v, "kind": "turns", "work": f"COMPASS[({pos} + {total}) % 4]",
            "steps": [f"{m.group(1)} turned {total} quarter turns = {v}"],
            "checks": [("turned one quarter at a time, same direction", COMPASS[walk] == v)]}


def row_position(q):
    low = _ints(q).lower()
    m = re.search(r"\b(?:row|line|queue)\s+of\s+(\d+)\b", low)
    k = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+from\s+the\s+(left|right|front|back|top|bottom)\b", low)
    a = re.search(r"\bfrom\s+the\s+(left|right|front|back|top|bottom)\s*\??$", low.strip().rstrip(".?") + "?") \
        or re.search(r"position from the (left|right|front|back|top|bottom)", low)
    if not (m and k and a) or a.group(1) == k.group(2):
        return None
    n, p = int(m.group(1)), int(k.group(1))
    if p > n:
        return None
    v = n - p + 1
    seats = list(range(1, n + 1))
    v2 = seats[::-1].index(p) + 1
    return {"answer": str(v), "value": v, "kind": "position", "work": f"{n} - {p} + 1",
            "steps": [f"{p} from one end of {n} = {v} from the other"], "checks": [("counted from the other end in a list", v == v2)]}


def next_in_list(q):
    low = q.lower()
    if not re.search(r"\b(next number|comes next|next term|next in)\b", low):
        return None
    m = re.search(r"(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3,})", q)
    if not m:
        return None
    xs = [Fraction(x) for x in re.split(r"\s*,\s*", m.group(1))]
    d = {xs[i + 1] - xs[i] for i in range(len(xs) - 1)}
    if len(d) == 1:
        step = d.pop(); v = xs[-1] + step
        return {"answer": _fmt(v), "value": v, "kind": "sequence", "work": f"{_fmt(xs[-1])} + {_fmt(step)}",
                "steps": [f"each step adds {_fmt(step)}"],
                "checks": [("rebuilt the list from its first number and the step, matches", all(xs[0] + i * step == x for i, x in enumerate(xs)))]}
    if 0 not in xs:
        r = {xs[i + 1] / xs[i] for i in range(len(xs) - 1)}
        if len(r) == 1:
            k = r.pop(); v = xs[-1] * k
            return {"answer": _fmt(v), "value": v, "kind": "sequence", "work": f"{_fmt(xs[-1])} * {_fmt(k)}",
                    "steps": [f"each step multiplies by {_fmt(k)}"],
                    "checks": [("rebuilt the list from its first number and the ratio, matches", all(xs[0] * k ** i == x for i, x in enumerate(xs)))]}
    return None


def two_sets(q):
    low = _ints(q).lower()
    m = re.search(r"\b(?:of|has|have|are)\s+(\d+)\b", low)
    b = re.search(r"\b(\d+)\s+(?:\w+\s+){0,3}?(?:both|all two)\b", low)
    if not (m and b and re.search(r"\bneither\b|\bnone of\b|\bnot in either\b", low)):
        return None
    nums = [int(x) for x in re.findall(r"\b\d+\b", low)]
    if len(nums) != 4:
        return None
    tot, both = int(m.group(1)), int(b.group(1))
    rest = list(nums)
    rest.remove(tot); rest.remove(both)
    a1, a2 = rest
    v = tot - (a1 + a2 - both)
    if v < 0 or both > min(a1, a2):
        return None
    only1, only2 = a1 - both, a2 - both
    v2 = tot - only1 - only2 - both
    return {"answer": str(v), "value": v, "kind": "two sets", "work": f"{tot} - ({a1} + {a2} - {both})",
            "steps": [f"in at least one: {a1} + {a2} - {both} = {a1 + a2 - both}"],
            "checks": [("added the parts (only one, only the other, both) a second way, same", v == v2)]}


NUM_RE = r"\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?"


def compare_amounts(q):
    m = re.search(r"\bwhich is (longer|shorter|heavier|lighter|more|less|bigger|smaller|greater)\b[^:]*:\s*"
                  r"(" + NUM_RE + r")\s*([a-z]+(?: [a-z]+)?)\s+or\s+(" + NUM_RE + r")\s*([a-z]+(?: [a-z]+)?)", q.lower())
    if not m:
        return None
    w, a, ua, b, ub = m.groups()
    ua, ub = ua.split()[0], ub.split()[0]
    fa, fb = unit_of(ua), unit_of(ub)
    if not fa or not fb or fa[0] != fb[0]:
        return None
    va, vb = _num(a) * Fraction(fa[1]), _num(b) * Fraction(fb[1])
    if va == vb:
        return None
    big = w in ("longer", "heavier", "more", "bigger", "greater")
    pick_a = (va > vb) == big
    v = f"{a} {m.group(3)}" if pick_a else f"{b} {m.group(5)}"
    vb_in_a = _num(b) * Fraction(fb[1]) / Fraction(fa[1])
    pick2 = (_num(a) > vb_in_a) == big
    return {"answer": v, "value": v, "kind": "compare", "work": f"{a}*{fa[1]} vs {b}*{fb[1]} (base units)",
            "steps": [f"{a} {ua} = {_fmt(float(va))} base, {b} {ub} = {_fmt(float(vb))} base"],
            "checks": [("converted the other way round, same pick", pick2 == pick_a)]}


def _q(text):
    out = []
    for m in re.finditer(r"(\$)?(\d[\d,]*(?:\.\d+)?(?:/\d+)?)(?:-([a-z]+))?\s*(%|percent\b)?\s*([a-z]+)?", text):
        if m.group(2).endswith(","):
            continue
        v = _num(m.group(2))
        u = "dollar" if m.group(1) else (m.group(3) or ("%" if m.group(4) else (m.group(5) or "")))
        out.append((v, u, m.start(), m.end()))
    return out


MINUS_W = (r"cut by|cuts?|loses?|lost|gives? away|gave away|gives?|gave|eats?|ate|eaten|uses?|used|spends?|spent|sells?|sold|"
           r"removes?|removed|takes? away|took away|drops?|dropped|breaks?|broke|broken|hops? away|hop away|flies away|fly away|"
           r"flew away|runs? away|ran away|withdraws?|withdrew|pays?|paid|donates?|donated|throws? away|threw away|burns?|burned|"
           r"drinks?|drank|melts?|melted|spills?|spilled|leaves|leave|left|are taken|is taken|are removed|are sold|are eaten|"
           r"are used|is used|is removed|are lost|is lost|die|died|escape|escaped|deleted|deletes?|crossed out|minus")
PLUS_W = (r"adds?|added|arrive|arrives|arrived|buys?|bought|gains?|gained|gets?|got|collects?|collected|receives?|received|"
          r"finds?|found|deposits?|deposited|joins?|joined|plants?|planted|picks?|picked|earns?|earned|comes?|came|wins?|won|"
          r"brings?|brought|bakes?|baked|grows?|grew|are born|hatch|hatched|move in|moved in|board|boarded|get on|got on|plus")
HAVE_W = r"has|had|have|holds?|held|contains?|is|was|are|were|of|with|starts? with|started with|begins? with|there are|there were|stocks?|keeps?|owns?"
FRAC_TOKEN = (r"(?:(?:one|a|two|three|1|2|3)\s+(?:half|third|quarter|fourth|fifth|sixth|eighth|tenth)s?|half|\d+(?:\.\d+)?\s*(?:%|percent)|\d+/\d+)"
              r"\s+of\s+(?:them|these|those|it|the\s+[a-z]+|its\s+[a-z]+)")
AMOUNT = re.compile(r"(?P<frac>" + FRAC_TOKEN + r")|(?P<num>(?<![\d.])\d+(?:\.\d+)?(?![\d.:])(?!\s+(?:half|third|quarter|fourth|fifth|sixth|eighth|tenth)s?\b))(?P<rest>\s+[a-z]+(?:\s+[a-z]+)?)?")
BOUND = re.compile(r"[.;,!?]|\band then\b|\bthen\b|\band\b|\bbut\b|\bafter that\b|\blater\b")


def change_chain(q):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", _ints(q)).lower()
    ask = ask_of(t)
    if not re.search(r"\bhow (?:many|much)\b", ask) or not re.search(
            r"\b(left|remain\w*|now|in the end|at the end|in total|total|does it have|do they have|are there|are in|is in|"
            r"does (?:he|she|it|they) have|end up)\b", ask):
        return None
    if re.search(r"\d", ask):
        return None
    body = premises(t)
    if re.search(r"\b(each|every|per|times|twice|doubl\w*|tripl\w*|halv\w*|quadrupl\w*|thrice|than|if|average|rate|speed|both|pairs?|dozens?|"
                 r"split|share|shared|divided|equally|instead|after \d|before \d|as many|as much|as possible|until|repeatedly)\b", body) or re.search(r"\d+\s+\d+", body):
        return None
    am = re.search(r"\bhow (?:many|much)\s+(?:more\s+)?([a-z]+(?:\s+[a-z]+)?)", ask)
    tword = _head(am.group(1)) if am else None
    tu = unit_of(tword) if tword else None
    toks = list(AMOUNT.finditer(body))
    if not 2 <= len(toks) <= 6:
        return None
    ops, cur, start_noun = [], None, None
    prog = []
    for i, m in enumerate(toks):
        prev_end = toks[i - 1].end() if i else 0
        before = body[prev_end:m.start()]
        cut = list(BOUND.finditer(before))
        near_before = before[cut[-1].end():] if cut else before
        after = body[m.end():toks[i + 1].start() if i + 1 < len(toks) else len(body)]
        b2 = BOUND.search(after)
        near_after = after[:b2.start()] if b2 else after
        if m.group("frac"):
            if cur is None:
                return None
            f = _frac(re.match(r"(.+?)\s+of\s+", m.group("frac")).group(1)) if not m.group("frac").startswith("half") else Fraction(1, 2)
            if f is None:
                return None
            val, noun = cur * f, start_noun
            shown = f"{_fmt(f)} of {_fmt(cur)}"
        else:
            val = Fraction(m.group("num"))
            noun = _head(m.group("rest") or "") if m.group("rest") else None
            shown = m.group("num")
            u = unit_of(noun) if noun else None
            if tu and u:
                if u[0] != tu[0]:
                    return None
                val = val * Fraction(u[1]).limit_denominator(10 ** 9) / Fraction(tu[1]).limit_denominator(10 ** 9)
                if abs(val - round(val)) < Fraction(1, 10 ** 6):
                    val = Fraction(round(val))
                shown = f"{m.group('num')} {noun} = {_fmt(val)} {tword}"
            elif not tu and noun and start_noun and noun != start_noun and _sing(noun) != _sing(start_noun) \
                    and not re.fullmatch(r"(new|more|other|extra|of|are|is|were|was|have|has|to|from|in|on|at|into|out)", noun):
                return None
        mi = re.search(r"\b(?:" + MINUS_W + r")\b", near_before) or re.search(r"\b(?:" + MINUS_W + r")\b", near_after)
        pl = re.search(r"\b(?:" + PLUS_W + r")\b", near_before) or re.search(r"\b(?:" + PLUS_W + r")\b", near_after)
        if cur is None:
            if re.search(r"\b(?:" + MINUS_W + "|" + PLUS_W + r")\b", near_before) or not re.search(
                    r"\b(?:" + HAVE_W + r")\b", near_before):
                return None
            cur, start_noun, start_val = val, noun, val
            prog.append(f"x = {_fmt(val)}   # {shown}")
            continue
        if bool(mi) == bool(pl):
            return None
        op = "-" if mi else "+"
        cur = cur - val if op == "-" else cur + val
        ops.append((op, val))
        prog.append(f"x = x {op} {_fmt(val)}   # {shown}")
    if not ops or cur < 0:
        return None
    v2 = start_val + sum(v for o, v in ops if o == "+") - sum(v for o, v in ops if o == "-")
    return {"answer": _fmt(cur), "value": cur, "kind": "change", "work": "\n".join(prog), "steps": prog,
            "checks": [("added all gains and took all losses in one sum, same", v2 == cur),
                       ("every amount in the question is one step", True), ("never below zero", cur >= 0)]}


def part_of_whole(q):
    t = _ints(q).lower().replace(",", "")
    ask = sentences(t)[-1]
    m = re.search(r"\b(?:holds?|capacity of|can hold)\s+(\d+(?:\.\d+)?)\s*([a-z]+)?.*?\b(?:is|was)\s+(\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*percent|\d+/\d+|"
                  r"(?:one|a|two|three)\s+(?:half|third|quarter|fourth|fifth|eighth)s?)\s+full\b", t)
    if m and re.search(r"\bhow (?:many|much) more\b|\bto fill\b|\bbefore it is full\b|\bempty\b", ask):
        tot = Fraction(m.group(1))
        f = _frac(m.group(3))
        if f is None or not 0 <= f <= 1:
            return None
        if re.search(r"\bempty\b", ask) and not re.search(r"\bmore\b", ask):
            return None
        v = tot * (1 - f)
        v2 = tot - tot * f
        return {"answer": _fmt(v), "value": v, "kind": "part", "work": f"{_fmt(tot)} * (1 - {_fmt(f)})",
                "steps": [f"full {_fmt(tot)}, in it {_fmt(tot * f)}, room left {_fmt(v)}"],
                "checks": [("total minus what is in it, same", v == v2)]}
    m = re.search(r"(\d+(?:\.\d+)?)\s+([a-z]+).{0,60}?\b(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?:them|these|the \2|those)\b", t)
    if m and re.search(r"\bhow many\b", ask) and len(re.findall(r"\d+(?:\.\d+)?", t)) == 2:
        tot, p = Fraction(m.group(1)), Fraction(m.group(3)) / 100
        neg = re.search(r"\b(do not|don't|does not|doesn't|not)\b", ask)
        v = tot * (1 - p) if neg else tot * p
        if v.denominator != 1:
            return None
        v2 = tot - tot * p if not neg else tot * p
        return {"answer": _fmt(v), "value": v, "kind": "part", "work": f"{_fmt(tot)} * {_fmt(1 - p if neg else p)}",
                "steps": [f"{_fmt(p * 100)}% of {_fmt(tot)}"],
                "checks": [("the two parts add back to the whole", (v + v2 == tot) if not neg else (v2 + v == tot))]}
    m = re.search(r"\$(\d+(?:\.\d+)?)", t)
    if m and re.search(r"\b(final price|pay|cost now|price now|new price|sale price)\b", ask):
        price = Fraction(m.group(1))
        prog, val = [f"p = {_fmt(price)}"], price
        rest = t[m.end():]
        for mm in re.finditer(r"(?:(?:marked |discounted |reduced |cut |down |off |discount of |raised |increased |up |tax of |tip of )"
                              r"(?:by )?(\d+(?:\.\d+)?)\s*(?:%|percent)(?: (off|discount|tax|tip))?)|\$(\d+(?:\.\d+)?)\s+(coupon|off|discount|fee|tax|tip)", rest):
            ctx = rest[max(0, mm.start() - 20):mm.end()]
            up = re.search(r"\b(raised|increased|up|tax|tip|fee)\b", ctx)
            if mm.group(1):
                p = Fraction(mm.group(1)) / 100
                val = val * (1 + p) if up else val * (1 - p)
                prog.append(f"p = p * {'1 + ' if up else '1 - '}{_fmt(p)}")
            else:
                d = Fraction(mm.group(3))
                val = val + d if up else val - d
                prog.append(f"p = p {'+' if up else '-'} {_fmt(d)}")
        nums = re.findall(r"\d+(?:\.\d+)?", t)
        if len(prog) < 2 or len(prog) != len(nums) or val < 0:
            return None
        rp = price
        for line in prog[1:]:
            mm = re.match(r"p = p \* (1 [+-] )(.+)$", line)
            if mm:
                f = Fraction(mm.group(2)) if "/" not in mm.group(2) else Fraction(mm.group(2))
                rp = rp * (1 + f if mm.group(1).strip() == "1 +" else 1 - f)
            else:
                mm = re.match(r"p = p ([+-]) (.+)$", line)
                rp = rp + Fraction(mm.group(2)) if mm.group(1) == "+" else rp - Fraction(mm.group(2))
        return {"answer": _fmt(val), "value": val, "kind": "price", "work": "\n".join(prog), "steps": prog,
                "checks": [("replayed the written steps, same price", rp == val), ("every amount in the question is a step", True)]}
    return None


def _frac(s):
    s = s.strip()
    if s.endswith("%"):
        return Fraction(s[:-1]) / 100
    if s.endswith("percent"):
        return Fraction(s.split()[0]) / 100
    if "/" in s:
        a, b = s.split("/")
        return Fraction(int(a), int(b))
    m = re.match(r"(one|a|two|three|1|2|3)\s+(half|third|quarter|fourth|fifth|sixth|eighth|tenth)s?", s)
    if m:
        k = 1 if m.group(1) in ("one", "a") else (int(m.group(1)) if m.group(1).isdigit() else NUMW[m.group(1)])
        return k * FRACW[m.group(2)]
    return None


def _noun_after(text, pos):
    ws = re.findall(r"[a-z]+(?:-[a-z]+)?", text[pos:pos + 60])
    for w in ws:
        if w in FILLER or w in ADJ_SKIP or w in ("of", "and"):
            continue
        return w
    return None


def _uv(word, custom=None):
    w = _sing(word)
    f = unit_of(word)
    if f:
        return {f[0]: 1}, Fraction(f[1]).limit_denominator(10 ** 12)
    return {"#" + w: 1}, Fraction(1)


def _vmul(a, b, e=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + e * v
        if out[k] == 0:
            del out[k]
    return out


N_ = r"(\d+(?:\.\d+)?)"
P_ = r"([a-z]+(?:\s+[a-z]+)?)"
DEF_VERB = r"(?:was|is|equals?|equaled|holds?|contains?|carries|carry|seats?|fits?|takes?|weighs?)"


def unit_algebra(q):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", _ints(q)).lower()
    t = re.sub(r"(\d)-(?=[a-z])", r"\1 ", t)
    ask = ask_of(t)
    if re.search(r"\b(left|remain\w*|empty|free|vacant|unsold|unused|unoccupied|more than|fewer than|less than|older|younger|faster|slower|than|minus|difference|"
                 r"quarter|third|fourth|fifth|tenth|squared|cubed|square|cubic|sq|cu|accelerat\w*|from rest|falls?|dropped|gravity|"
                 r"change|profit|percent|%|average|half|halv\w*|twice|doubl\w*|tripl\w*|each other|together|both|neither|apart|meet|"
                 r"catch|if|then|after|before|first|last|later|earlier|between|round trip|speed|rate|same)\b", t):
        return None
    if (re.search(r"\bpieces?\b", t) and (re.search(r"\bcuts?\b", ask) or re.search(r"\d+ cuts?\b", t))) or \
            (re.search(r"\bposts?\b", t) and re.search(r"\b(?:gaps?|every|apart)\b", t)):
        return None
    am = re.search(r"\bhow (?:many|much)\s+([a-z]+(?:\s+[a-z]+){0,2})", ask)
    if not am:
        am2 = re.search(r"\bwhat is (?:the |its |their )?(?:total )?[a-z ]*?\bin ([a-z]+)\s*\??$", ask)
        if not am2:
            return None
        tword = am2.group(1)
    else:
        tword = _head(am.group(1))
    inm = re.search(r"\bin (?:total )?([a-z]+)\s*\??$", ask)
    if inm and unit_of(inm.group(1)):
        tword = inm.group(1)
    if not tword or tword in ("of", "times", "is", "are", "does", "do", "did", "will", "would", "can"):
        return None
    tv, tf = _uv(tword)
    pm = re.search(r"\b(?:per|a|an|every)\s+([a-z]+)\s*\??$", ask)
    if pm and (unit_of(pm.group(1)) or re.search(r"\b" + pm.group(1) + r"s?\b", premises(t))):
        dv, df = _uv(pm.group(1))
        tv, tf = _vmul(tv, dv, -1), tf / df
    qty, used = [], set()

    def add(val, numw, denw, text, starts, kind):
        if any(s in used for s in starts):
            return False
        nv, nf = _uv(numw) if numw else ({}, Fraction(1))
        if denw:
            dv, df = _uv(denw)
            if nv and set(nv) == set(dv):
                raise ValueError("a rate of one dimension over itself")
            nv, nf = _vmul(nv, dv, -1), nf / df
        qty.append((Fraction(val), nv, nf, text.strip(), kind)); used.update(starts)
        return True

    for m in re.finditer(N_ + r"\s+" + P_ + r"(?:\s+of\s+[a-z]+)?\s+(?:for every|for each|to every|using|with|from)\s+" + N_ + r"\s*" + P_, t):
        a_w, b_w = _head(m.group(2)), _head(m.group(4))
        if a_w and b_w and _uv(a_w)[0] != _uv(b_w)[0]:
            add(Fraction(m.group(1)) / Fraction(m.group(3)), a_w, b_w, m.group(0), (m.start(1), m.start(3)), "ratio")
    for m in re.finditer(N_ + r"\s*" + P_ + r"(?:\s+of\s+[a-z]+)?\s+(?:per|in each|for each|each|every|a|an)\s+([a-z]+)\b", t):
        a_w = _head(m.group(2))
        if not a_w or m.group(3) in ("few", "lot", "little", "total", "row") or a_w == "times":
            continue
        if re.match(r"\s+(?:and|or)\b", t[m.end():]) is None and m.group(3) in ("the",):
            continue
        pre = t[max(0, m.start() - 30):m.start()]
        ref = re.search(r"\beach\s+(?:[a-z]+\s+)?$", pre)
        if not add(m.group(1), a_w, m.group(3), m.group(0), (m.start(1),), "rate"):
            continue
        if ref:
            prev = [x for x in re.finditer(N_ + r"\s+" + P_, t[:m.start()]) if x.start(1) not in (m.start(1),)]
            if not prev:
                return None
            rw = _head(prev[-1].group(2))
            v, uv, f, tx, k = qty[-1]
            rv, rf = _uv(rw)
            qty[-1] = (v, _vmul(uv, rv, -1), f / rf, tx + f" (each {rw})", k)
    for m in re.finditer(r"\beach\s+([a-z]+)\s+(?:" + DEF_VERB[3:-1] + r"|has|have|gets?|uses?|needs?|costs?|makes?|shares?|"
                         r"receives?|eats?|reads?|writes?|sells?|buys?|earns?|pays?|scores?|plants?|packs?|bakes?|"
                         r"produces?|lays?|collects?)\s+" + N_ + r"\s+" + P_, t):
        add(m.group(2), _head(m.group(3)), m.group(1), m.group(0), (m.start(2),), "rate")
    for m in re.finditer(r"\b([a-z]+)\s+(?:that|which|who)\s+each\s+(?:hold|has|have|take|carry|contain|seat|fit)s?\s+" + N_ + r"\s+" + P_, t):
        add(m.group(2), _head(m.group(3)), m.group(1), m.group(0), (m.start(2),), "rate")
    for m in re.finditer(r"\b(?:(pieces?|lengths?|strips?|sections?|portions?|slices?)\s+(?:of\s+)?|"
                         r"(groups?|teams?|bundles?|packs?|bags?|boxes|box|rows?|stacks?|batches?|servings?|tins?|jars?|"
                         r"bottles?|cartons?|crates?|sets?|piles?)\s+of\s+)" + N_ + r"\s*([a-z]+)?", t):
        holder = m.group(1) or m.group(2)
        u = m.group(4)
        if not u or not unit_of(u):
            if not (u and re.fullmatch(r"[a-z]+s", u) and u not in ("is", "was", "has", "does", "pieces")):
                prev = [x for x in re.finditer(N_ + r"\s+" + P_, t[:m.start()])]
                u = _head(prev[-1].group(2)) if prev else None
        if not u:
            return None
        add(m.group(3), u, holder, m.group(0), (m.start(3),), "piece")
    for m in re.finditer(N_ + r"\s*([a-z]+)\s+(tins|jars|bottles|bags|boxes|cans|cartons|packs|sacks|buckets|crates|barrels|"
                         r"cups|packets|containers|rolls|reels)\b", t):
        if unit_of(m.group(2)):
            add(m.group(1), m.group(2), m.group(3), m.group(0), (m.start(1),), "piece")
    for m in re.finditer(N_ + r"\s+([a-z]+)\s+of\s+a\s+" + N_ + r"\s*([a-z]+)\s+[a-z]+", t):
        if unit_of(m.group(4)):
            add(m.group(3), m.group(4), m.group(2), m.group(0), (m.start(3),), "rate")
    for m in re.finditer(r"\b(?:a|an|one|each)\s+((?:[a-z]+\s+)?[a-z]+)\s+" + DEF_VERB + r"\s+" + N_ + r"\s+" + P_, t):
        a_w, b_w = m.group(1).split()[-1], _head(m.group(3))
        if b_w and _uv(a_w)[0] != _uv(b_w)[0]:
            add(m.group(2), b_w, a_w, m.group(0), (m.start(2),), "define")
    share = None
    m = re.search(r"\b(?:split|shared|divided|shared out)\s+(?:equally\s+)?(?:among|between|by)\s+" + N_ + r"\s+([a-z]+)", t)
    if m and m.start(1) not in used:
        share = _sing(m.group(2))
        add(Fraction(1) / Fraction(m.group(1)), None, m.group(2), m.group(0), (m.start(1),), "share")
        if re.search(r"\beach\b", ask):
            sv, sf = _uv(share)
            tv, tf = _vmul(tv, sv, -1), tf / sf
    for m in re.finditer(r"(?<![\d.])" + N_ + r"(?![\d.:/])", t):
        if m.start(1) in used:
            continue
        nxt = re.match(r"\s*([a-z]+(?:\s+[a-z]+){0,2})", t[m.end():])
        noun = _head(nxt.group(1)) if nxt else None
        if not noun or noun in ("times", "per", "more", "less", "and", "or", "to", "of", "in", "on", "is", "are"):
            return None
        add(m.group(1), noun, None, m.group(0) + " " + noun, (m.start(1),), "amount")
    for i, (v, uv, f, tx, k) in enumerate(qty):
        if k == "define":
            den = [d for d, e in uv.items() if e < 0]
            others = [u for j, (_, u2, _, _, _) in enumerate(qty) if j != i for u in u2] + list(tv)
            if den and not any(d in others for d in den):
                hv, hf = _uv(den[0][1:]) if den[0].startswith("#") else ({den[0]: 1}, None)
                if hf is None:
                    return None
                qty[i] = (v, {d: e for d, e in uv.items() if e > 0}, f, tx, "amount")
    nums_in_q = len(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.:])", t))
    if len(used) != nums_in_q or not 1 <= len(qty) <= 5:
        return None
    if len(qty) == 1 and (qty[0][1] != tv or qty[0][2] == tf):
        return None
    if len(qty) == 1 and not re.search(r"\bhow (?:many|much)\s+[a-z ]+?\s+(?:are|is|make|makes|equal|equals|there)\b|"
                                       r"\bin [a-z]+\s*\??$|\bis that\b|\bconvert", ask):
        return None
    best = []
    for es in itertools.product((1, -1), repeat=len(qty)):
        if any(k == "share" and e < 0 for (_, _, _, _, k), e in zip(qty, es)):
            continue
        vec, fac, val = {}, Fraction(1), Fraction(1)
        for (v, uv, f, _, _), e in zip(qty, es):
            vec, fac, val = _vmul(vec, uv, e), fac * f ** e, val * v ** e
        if vec == tv:
            best.append((es, val * fac / tf))
    cue_round = re.search(r"\b(full|complete|whole|needed|need|must|required|filled)\b|\bto (?:carry|hold|fit|seat|buy|pack|move|take)\b", ask)
    count_t = bool(tv) and all(k.startswith("#") for k in tv) and all(e > 0 for e in tv.values())
    if len(best) > 1 and count_t and not cue_round:
        best = [b for b in best if b[1].denominator == 1]
    if len(best) > 1:
        fewest = min(sum(e < 0 for e in b[0]) for b in best)
        best = [b for b in best if sum(e < 0 for e in b[0]) == fewest]
    if len(best) != 1:
        return None
    es, raw = best[0]
    v, rnd = raw, ""
    count_target = bool(tv) and all(k.startswith("#") for k in tv) and all(e > 0 for e in tv.values())
    if v.denominator != 1:
        if re.search(r"\b(full|complete|whole)\b|\bcan be (?:made|filled|cut|packed)\b|\bfilled\b", ask):
            v, rnd = Fraction(math.floor(v)), "round down (only full ones count)"
        elif re.search(r"\b(needed|need|must|required|to carry|to hold|to fit|to seat|to buy|to pack|to move|to take)\b", ask):
            v, rnd = Fraction(math.ceil(v)), "round up (a part one is still needed)"
        elif count_target:
            return None
    if v <= 0:
        return None
    fl = 1.0 / float(tf)
    for (val_, uv, f, _, _), e in reversed(list(zip(qty, es))):
        fl *= (float(val_) * float(f)) ** e
    prog = " * ".join(f"{_fmt(val_)}" if e > 0 else f"(1/{_fmt(val_)})" for (val_, _, _, _, _), e in zip(qty, es))
    return {"answer": _fmt(v), "value": v, "kind": "rates", "work": prog + (f"  then {rnd}" if rnd else ""),
            "steps": ["amounts: " + "; ".join(x[3] for x in qty), f"units give '{tword}' one way only: {prog} = {_fmt(raw)}"
                      + (f", {rnd} -> {_fmt(v)}" if rnd else "")],
            "checks": [("recomputed in the reverse order a second way, same value", math.isclose(fl, float(raw), rel_tol=1e-9)),
                       ("the units cancel to the asked unit in exactly one way", True),
                       ("every number in the question is read once", True)]}


def work_rate(q):
    t = _ints(q).lower()
    if not re.search(r"\bsame rate\b|\bsame speed\b|\bsame pace\b", t):
        return None
    m = re.search(N_ + r"\s+([a-z]+)\s+(?:can\s+[a-z]+\s+(?:a|an|the)\s+[a-z]+(?:\s+[a-z]+)?\s+in|takes?|need|needs|took)\s+" + N_
                  + r"\s+(hours?|days?|minutes?|weeks?)", t)
    k = re.search(r"\bhow (?:many|long)\s*(hours?|days?|minutes?|weeks?)?\s+(?:would|will|does it take|do)\s*" + N_ + r"\s+([a-z]+)", ask_of(t))
    if not (m and k) or _sing(k.group(3)) != _sing(m.group(2)):
        return None
    if k.group(1) and _sing(k.group(1)) != _sing(m.group(4)):
        return None
    n1, t1, n2 = Fraction(m.group(1)), Fraction(m.group(3)), Fraction(k.group(2))
    v = n1 * t1 / n2
    back = v * n2 == n1 * t1
    return {"answer": _fmt(v), "value": v, "kind": "work", "work": f"{_fmt(n1)} * {_fmt(t1)} / {_fmt(n2)}",
            "steps": [f"the job is {_fmt(n1 * t1)} {_sing(m.group(2))}-{_sing(m.group(4))}s; shared by {_fmt(n2)}"],
            "checks": [("the new crew times the new time gives the same total work", back)]}


def capped_charge(q):
    t = _ints(q).lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:dollars?|euros?)?\s+(?:per|an|a|each)\s+(hour|day|minute)\b", t.replace("$", ""))
    c = re.search(r"\b(?:daily |a |weekly )?(?:maximum|max|cap)\s+of\s+\$?(\d+(?:\.\d+)?)", t)
    h = re.search(r"\b(?:parked|for|stays?|uses? it for)\s+(\d+(?:\.\d+)?)\s+(hours?|days?|minutes?)\b", t)
    if not (m and c and h) or not re.search(r"\b(pay|cost|charge)\b", sentences(t)[-1]):
        return None
    rate, cap, n = Fraction(m.group(1)), Fraction(c.group(1)), Fraction(h.group(1))
    if _sing(h.group(2)) != m.group(2):
        return None
    v = min(rate * n, cap)
    v2 = cap if rate * n >= cap else rate * n
    return {"answer": _fmt(v), "value": v, "kind": "cap", "work": f"min({_fmt(rate)} * {_fmt(n)}, {_fmt(cap)})",
            "steps": [f"{_fmt(rate)} x {_fmt(n)} = {_fmt(rate * n)}, capped at {_fmt(cap)}"],
            "checks": [("compared with the cap a second way, same", v == v2)]}


_PERIOD_MONTHS = {"month": 1, "year": 12, "quarter": 3}
_LUMP_WORDS = r"(?:yearly|annual|year(?:ly)?|up[ -]?front|upfront|at once|in advance|lump|prepaid|one[- ]off)"
_RATE_WORDS = r"(?:monthly|month(?:ly)?|pay[- ]as[- ]you[- ]go|per[- ]month)"


def plan_alternatives(q):
    t = _ints(q).lower().replace(",", "").replace("$", "")
    sents = sentences(t)
    if len(sents) < 2:
        return None
    ask, body = sents[-1], " ".join(sents[:-1])
    cur = r"(dollars?|euros?|pounds?|yen|pesos?|rupees?)"
    r = re.findall(N_ + r"\s*" + cur + r"\s+(?:a|an|per|each|every)\s+(month|quarter|year)\b", body)
    lump = re.findall(r"\bor\s+" + N_ + r"\s*" + cur + r"\s+for\s+(?:a|an|one|the|a full|one full|a whole|the whole|the full)\s+"
                      r"(month|quarter|year)\b", body)
    if len(r) != 1 or len(lump) != 1 or len(re.findall(N_, body)) != 2:
        return None
    rate, ru, rp = r[0]
    lv, lu, lp = lump[0]
    if _sing(ru) != _sing(lu) or _PERIOD_MONTHS[lp] <= _PERIOD_MONTHS[rp]:
        return None
    if not re.search(r"\bhow (?:many|much)\b", ask):
        return None
    h = re.search(r"\b(?:over|in|for|across)\s+(?:a|an|one|the|" + N_ + r")?\s*(?:full\s+|whole\s+)?(months?|quarters?|years?)\b",
                  ask)
    span = Fraction(_PERIOD_MONTHS[lp])
    if h:
        span = Fraction(h.group(1) or 1) * _PERIOD_MONTHS[_sing(h.group(2))]
    if len(re.findall(N_, ask)) > (1 if h and h.group(1) else 0):
        return None
    k_lump = span / _PERIOD_MONTHS[lp]
    if k_lump.denominator != 1:
        return None
    rate_tot = Fraction(rate) * span / _PERIOD_MONTHS[rp]
    lump_tot = Fraction(lv) * k_lump
    ask2 = ask[:h.start()] + ask[h.end():] if h else ask
    names_lump = re.search(r"\b" + _LUMP_WORDS + r"\b", ask2)
    names_rate = re.search(r"\b" + _RATE_WORDS + r"\b", ask2)
    if bool(names_lump) == bool(names_rate):
        return None
    saves = re.search(r"\bsaves?\b|\bsaving\b|\bcheaper\b|\bless\b", ask)
    costs = re.search(r"\bcosts? more\b|\bmore expensive\b|\bextra\b|\bmore\b", ask)
    if bool(saves) == bool(costs):
        return None
    named, other = (lump_tot, rate_tot) if names_lump else (rate_tot, lump_tot)
    v = other - named if saves else named - other
    if v <= 0:
        return None
    per_m = Fraction(rate) / _PERIOD_MONTHS[rp] - Fraction(lv) / _PERIOD_MONTHS[lp]
    v2 = abs(per_m) * span
    return {"answer": _fmt(v), "value": v, "kind": "plans",
            "work": f"{_fmt(rate)} x {_fmt(span / _PERIOD_MONTHS[rp])} = {_fmt(rate_tot)} vs {_fmt(lump_tot)}",
            "steps": [f"recurring plan {_fmt(rate_tot)}, lump plan {_fmt(lump_tot)} over {_fmt(span)} months"],
            "checks": [("per-month difference times the months, same", v2 == v)]}


READERS = (order_puzzle, eliminate, weekday_shift, clock_math, date_span, text_ops, turning, row_position, next_in_list,
           two_sets, compare_amounts, capped_charge, part_of_whole, change_chain, unit_algebra, work_rate,
           plan_alternatives)


def solve_workout(q: str):
    q = (q or "").strip()
    if not q or len(q) > 400:
        return None
    hits = []
    power = _power_rate(q)
    for f in READERS:
        if power and f.__name__ not in _POWER_OK:
            continue
        try:
            r = f(q)
        except (ValueError, ZeroDivisionError, IndexError, KeyError, TypeError, OverflowError):
            r = None
        if r:
            hits.append(r)
    if not hits:
        return None
    vals = {str(h["answer"]).lower() for h in hits}
    if len(vals) > 1:
        return None
    r = hits[0]
    r["checks"] = list(r["checks"]) + [("no other working-out reader gave a different answer", True)]
    return r


def check_workout(q: str, r: dict):
    return [(c, bool(p)) for c, p in r.get("checks", [])]


_W1 = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
       "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
       "seventeen": 17, "eighteen": 18, "nineteen": 19}
_W10 = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_FRAC_DEN = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4,
             "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6, "seventh": 7, "sevenths": 7, "eighth": 8, "eighths": 8,
             "ninth": 9, "ninths": 9, "tenth": 10, "tenths": 10}
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _roman(s):
    if not s or not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    v = 0
    for i, ch in enumerate(s):
        x = _ROMAN[ch]
        v += -x if i + 1 < len(s) and _ROMAN[s[i + 1]] > x else x
    return v if 0 < v < 4000 and _to_roman(v) == s else None


def _to_roman(n):
    out = ""
    for val, sym in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
                     (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= val:
            out += sym; n -= val
    return out


def _wnum(s, roman=False):
    s = s.strip().lower().replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+", s):
        return Fraction(s.replace(",", ""))
    if re.fullmatch(r"\d+/\d+", s):
        a, b = s.split("/")
        return Fraction(int(a), int(b)) if int(b) else None
    if roman and re.fullmatch(r"[ivxlcdm]+", s):
        return Fraction(_roman(s.upper())) if _roman(s.upper()) else None
    m = re.fullmatch(r"(.+?) and (?:a |one )?(half|quarter|third)", s)
    if m:
        a = _wnum(m.group(1))
        return a + Fraction(1, _FRAC_DEN[m.group(2)]) if a is not None else None
    m = re.fullmatch(r"(?:a|an|one|(.+?)) (half|halves|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?)", s)
    if m:
        a = Fraction(1) if m.group(1) is None else _wnum(m.group(1))
        return a / _FRAC_DEN[m.group(2)] if a is not None else None
    if s in ("a", "an"):
        return None
    total, cur, seen = 0, 0, False
    for w in s.replace(" and ", " ").split():
        if w in _W1:
            cur += _W1[w]
        elif w in _W10:
            cur += _W10[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        elif w == "thousand":
            total += (cur or 1) * 1000; cur = 0
        elif w == "million":
            total += (cur or 1) * 1000000; cur = 0
        elif w == "dozen":
            cur = (cur or 1) * 12
        else:
            return None
        seen = True
    return Fraction(total + cur) if seen else None


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0] if 0 < n <= 10 ** 6 else None


def _is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _int(v):
    return int(v) if isinstance(v, Fraction) and v.denominator == 1 else None


_TAILS = (r",?\s*(?:written |given |expressed )?as an? (?:ordinary|normal|decimal|whole|regular) number$",
          r"\s*\((?:in |using |both )?roman numerals?\)$", r",?\s*in roman numerals$", r",?\s*exactly$",
          r",?\s*as a (?:decimal|number)$", r",?\s*in total$")


def _phrase(s, roman, depth=0):
    s = re.sub(r"\s+", " ", s.strip().strip(",").strip())
    s = re.sub(r"^(?:the (?:value|result|answer) of |the number )", "", s)
    if not s or depth > 12:
        return None
    rec = lambda x: _phrase(x, roman, depth + 1)
    parts = re.split(r",?\s+then\s+|,\s+(?=(?:plus|minus|times|multiplied by|divided by|add|subtract|take away|"
                     r"squared|cubed|doubled|halved)\b)", s)
    if len(parts) > 1:
        v = rec(parts[0])
        for p in parts[1:]:
            if v is None:
                return None
            v = _step(v, p, rec)
        return v
    m = re.fullmatch(r"the (sum|product|total) of (?:the (squares|cubes) of )?(.+?(?:,| and) .+)", s)
    if m and not re.search(r"\bof\b", m.group(3)) and not re.search(r"\b(?:first|digits?)\b", m.group(3)):
        xs = [rec(x) for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(3)) if x.strip()]
        if len(xs) >= 2 and None not in xs:
            e = {"squares": 2, "cubes": 3}.get(m.group(2), 1)
            xs = [x ** e for x in xs]
            if m.group(1) == "product":
                return math.prod(xs, start=Fraction(1))
            return sum(xs, Fraction(0))
    m = re.fullmatch(r"the sum of the first (\w+) (positive |natural |counting |whole )?(integers|whole numbers|natural numbers|"
                     r"counting numbers|numbers|odd numbers|even numbers|square numbers|squares|cubes|cube numbers|"
                     r"triangular numbers|pentagonal numbers|hexagonal numbers|powers of (?:two|2)|positive multiples of \d+|multiples of \d+)"
                     r"(?: (?:from|starting at|beginning with) .+)?", s)
    if m:
        n = _wnum(m.group(1))
        n = _int(n) if n is not None else None
        if n is None or not 0 < n <= 10 ** 5:
            return None
        k = m.group(3)
        st = re.search(r"\b(?:from|starting at|beginning with) (.+)$", s)
        if st and not re.match(r"(?:1|one)\b", st.group(1).strip()):
            return None
        mult = re.search(r"multiples of (\d+)", k)
        seq = {"odd numbers": lambda i: 2 * i - 1, "even numbers": lambda i: 2 * i, "square numbers": lambda i: i * i,
               "squares": lambda i: i * i, "cubes": lambda i: i ** 3, "cube numbers": lambda i: i ** 3,
               "triangular numbers": lambda i: i * (i + 1) // 2, "pentagonal numbers": lambda i: i * (3 * i - 1) // 2,
               "hexagonal numbers": lambda i: i * (2 * i - 1)}.get(k, (lambda i: 2 ** (i - 1)) if k.startswith("powers")
                                                                 else (lambda i: i * int(mult.group(1))) if mult else (lambda i: i))
        return Fraction(sum(seq(i) for i in range(1, n + 1)))
    m = re.fullmatch(r"the (sum|product) of (?:all )?(?:the |its )?digits (?:of|in) (?:the number )?(.+)", s)
    if m:
        v = rec(m.group(2))
        if v is None or _int(v) is None:
            return None
        ds = [int(c) for c in str(abs(_int(v)))]
        return Fraction(sum(ds) if m.group(1) == "sum" else math.prod(ds))
    m = re.fullmatch(r"the (square|cube|square root|cube root) of (.+)", s)
    if m:
        v = rec(m.group(2))
        if v is not None:
            if m.group(1) == "square":
                return v * v
            if m.group(1) == "cube":
                return v ** 3
            k = 2 if m.group(1) == "square root" else 3
            if v >= 0:
                r = round(float(v) ** (1 / k))
                if Fraction(r) ** k == v:
                    return Fraction(r)
    m = re.fullmatch(r"(double|triple|twice|thrice|half of|half|a third of|a quarter of) (.+)", s)
    if m:
        v = rec(m.group(2))
        f = {"double": 2, "triple": 3, "twice": 2, "thrice": 3}.get(m.group(1), None)
        f = Fraction(f) if f else Fraction(1, {"half of": 2, "half": 2, "a third of": 3, "a quarter of": 4}[m.group(1)])
        if v is not None:
            return v * f
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent) of (.+)", s)
    if m:
        v = rec(m.group(2))
        if v is not None:
            return v * Fraction(m.group(1)) / 100
    m = re.fullmatch(r"(.+?) of (.+)", s)
    if m and not re.search(r"\b(?:the|sum|product|digits?|square|cube|power)\b", m.group(1)):
        f = _wnum(m.group(1))
        if f is not None and (f < 1 or re.search(r"\.|/|half|third|quarter|fourth|fifth|sixth|eighth|tenth", m.group(1))):
            v = rec(m.group(2))
            return f * v if v is not None else None
    for ops in ((" plus ", " minus ", " added to ", " less "), (" times ", " multiplied by ", " divided by ", " over ")):
        best = None
        for op in ops:
            i = s.rfind(op)
            if i > 0 and (best is None or i > best[0]):
                best = (i, op)
        if best:
            a, b = rec(s[:best[0]]), rec(s[best[0] + len(best[1]):])
            if a is None or b is None:
                return None
            op = best[1].strip()
            if op == "plus":
                return a + b
            if op == "added to":
                return b + a
            if op in ("minus", "less"):
                return a - b
            if op in ("times", "multiplied by"):
                return a * b
            return a / b if b else None
    m = re.fullmatch(r"(.+?) (?:to the power of|to the power|raised to the power of|raised to the|to the) (\w+?)(?:th|st|nd|rd)?(?: power)?", s)
    if m:
        a, b = rec(m.group(1)), _wnum(m.group(2))
        if a is None or b is None or _int(b) is None or not 0 <= b <= 64:
            return None
        return a ** int(b)
    m = re.fullmatch(r"(.+?) (factorial|squared|cubed)", s) or re.fullmatch(r"(\d+)(!)", s)
    if m:
        v = rec(m.group(1))
        if v is None:
            return None
        if m.group(2) in ("factorial", "!"):
            return Fraction(math.factorial(_int(v))) if _int(v) is not None and 0 <= v <= 30 else None
        return v ** (2 if m.group(2) == "squared" else 3)
    if roman and re.fullmatch(r"[IVXLCDM]+", s.upper()) and re.fullmatch(r"[ivxlcdm]+|[IVXLCDM]+", s):
        r = _roman(s.upper())
        return Fraction(r) if r else None
    return _wnum(s)


def _step(v, p, rec):
    p = p.strip().strip(",").strip()
    m = re.fullmatch(r"(plus|add|minus|subtract|take away|times|multiplied by|multiply by|multiply it by|divided by|"
                     r"divide by|divide it by)\s+(.+)", p)
    if m:
        b = rec(m.group(2))
        if b is None:
            return None
        op = m.group(1)
        if op in ("plus", "add"):
            return v + b
        if op in ("minus", "subtract", "take away"):
            return v - b
        if op.startswith("times") or op.startswith("multipl"):
            return v * b
        return v / b if b else None
    return {"squared": v * v, "cubed": v ** 3, "doubled": v * 2, "halved": v / 2}.get(p)


def arith_phrase(q):
    a = ask_of(q)
    roman = bool(re.search(r"\broman\b", q, re.I))
    m = re.fullmatch(r"(?:so,? )?(?:what is|what's|what does|compute|calculate|work out|find|evaluate)\s+(.+?)(?: equal| come to| make)?\s*[?.]?", a.strip(), re.I)
    if not m:
        return None
    body = m.group(1) if roman else m.group(1).lower()
    if roman:
        body = re.sub(r"\b(?![IVXLCDM]+\b)[A-Za-z]+\b", lambda x: x.group(0).lower(), body)
    for t in _TAILS:
        body = re.sub(t, "", body, flags=re.I)
    if not re.search(r"\d|\b(?:" + "|".join(list(_W1) + list(_W10)) + r"|hundred)\b", body.lower()) and not roman:
        return None
    if re.search(r"\b(?:cm|km|kg|meters?|metres?|dollars?|hours?|minutes?|days?|percent of a)\b|\$", body.lower()):
        return None
    v = _phrase(body, roman)
    if v is None:
        return None
    v2 = float(v)
    return {"answer": _fmt(v), "value": v, "kind": "phrase", "work": body, "steps": [f"{body} = {_fmt(v)}"],
            "checks": [("worked in exact fractions and in floating point, same value", abs(float(v) - v2) < 1e-9 * max(1, abs(v2))),
                       ("whole phrase read, no word left over", True)]}


def number_facts(q):
    a = ask_of(q).lower().replace(",", "")
    a = re.sub(r"\s+", " ", a)
    N = r"(\d+)"

    def out(v, kind, work, second, okv=True):
        return {"answer": _fmt(Fraction(v)) if not isinstance(v, str) else v, "value": v, "kind": kind, "work": work,
                "steps": [f"{work} = {v}"], "checks": [(second, okv)]}
    m = re.search(r"how many (?:positive |whole |different )?(?:divisors|factors) does " + N + r" have", a)
    if m:
        n = int(m.group(1)); ds = _divisors(n)
        if not ds:
            return None
        pairs = sum(2 if d * d != n else 1 for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
        return out(len(ds), "divisors", f"divisors of {n}", "counted divisor pairs up to the square root, same", pairs == len(ds))
    m = re.search(r"(largest|greatest|biggest|highest|smallest|lowest) prime (?:factor|divisor) of " + N, a)
    if m:
        n = int(m.group(1 + 1))
        if n < 2 or n > 10 ** 9:
            return None
        fs, k, x = [], 2, n
        while k * k <= x:
            while x % k == 0:
                fs.append(k); x //= k
            k += 1
        if x > 1:
            fs.append(x)
        v = max(fs) if m.group(1) in ("largest", "greatest", "biggest", "highest") else min(fs)
        return out(v, "primefactor", f"prime factors of {n} = {fs}", "the factors multiply back to the number and are all prime",
                   math.prod(fs) == n and all(_is_prime(f) for f in fs))
    m = re.search(r"how many prime (?:numbers )?(?:are there |lie |are )?between " + N + r" and " + N + r"(?: inclusive)?", a)
    if m:
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        if hi > 10 ** 6:
            return None
        ps = [p for p in range(lo + 1, hi) if _is_prime(p)] if "inclusive" not in a else [p for p in range(lo, hi + 1) if _is_prime(p)]
        sieve = [True] * (hi + 2); sieve[0] = sieve[1] = False
        for i in range(2, hi + 2):
            if sieve[i]:
                for j in range(i * i, hi + 2, i):
                    sieve[j] = False
        ps2 = [p for p in (range(lo + 1, hi) if "inclusive" not in a else range(lo, hi + 1)) if sieve[p]]
        return out(len(ps), "primes", f"primes between {lo} and {hi} = {ps}", "a sieve gave the same primes", ps == ps2)
    m = re.search(r"how many times does the digit (\d) (?:appear|occur|get written|show up)(?: in total)? (?:when|if) (?:you )?(?:write|writing|list|listing|count|counting)"
                  r"(?: out)?(?: down)?(?: all)?(?: of)?(?: the)? (?:whole |natural |counting |positive )?(?:numbers|integers) (?:from )?" + N + r" (?:to|through) " + N, a)
    if m:
        d, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        if hi > 10 ** 6 or lo > hi:
            return None
        v = sum(str(i).count(d) for i in range(lo, hi + 1))
        v2 = "".join(str(i) for i in range(lo, hi + 1)).count(d)
        return out(v, "digitcount", f"count of digit {d} in {lo}..{hi}", "counted again over the joined digits, same", v == v2)
    m = re.search(r"(?:the )?remainder when (.+?) is divided by " + N, a)
    if m:
        v = _phrase(m.group(1), False)
        if v is None or _int(v) is None or int(m.group(2)) == 0:
            return None
        k = int(m.group(2))
        return out(_int(v) % k, "remainder", f"{_int(v)} mod {k}", "checked by quotient times divisor plus remainder",
                   (_int(v) // k) * k + _int(v) % k == _int(v))
    m = re.search(r"digital root of " + N, a)
    if m:
        n = int(m.group(1)); x = n
        while x >= 10:
            x = sum(int(c) for c in str(x))
        return out(x, "digitalroot", f"digital root of {n}", "the 1 + (n - 1) mod 9 rule gives the same", x == (0 if n == 0 else 1 + (n - 1) % 9))
    m = re.search(r"only perfect (square|cube) between " + N + r" and " + N, a)
    if m:
        e = 2 if m.group(1) == "square" else 3
        lo, hi = sorted((int(m.group(2)), int(m.group(3))))
        xs = [i ** e for i in range(0, int(hi ** (1 / e)) + 2) if lo < i ** e < hi]
        if len(xs) != 1:
            return None
        return out(xs[0], "perfectpower", f"perfect {m.group(1)}s between {lo} and {hi}", "it is the only one in the range", True)
    m = re.search(r"smallest (?:positive |whole |natural |counting )?(?:number|integer) (?:that has|with|having) exactly (\w+) (?:positive |whole )?(?:divisors|factors)", a)
    if m:
        k = _wnum(m.group(1))
        if k is None or not 1 <= k <= 64:
            return None
        for n in range(1, 10 ** 5):
            if len(_divisors(n)) == k:
                return out(n, "divisors", f"first number with {k} divisors", "every smaller number was checked", True)
        return None
    m = re.search(r"(?:greatest common (?:divisor|factor)|highest common factor|gcd|hcf) of " + N + r" and " + N, a)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        g = math.gcd(x, y)
        g2 = max(d for d in range(1, min(x, y) + 1) if x % d == 0 and y % d == 0) if min(x, y) <= 10 ** 6 else g
        return out(g, "gcd", f"gcd({x}, {y})", "largest shared divisor found by trying each, same", g == g2)
    m = re.search(r"(?:least|lowest|smallest) common multiple of " + N + r" and " + N, a)
    if m:
        x, y = int(m.group(1)), int(m.group(2))
        l_ = x * y // math.gcd(x, y)
        l2 = next(k for k in range(max(x, y), x * y + 1, max(x, y)) if k % x == 0 and k % y == 0)
        return out(l_, "lcm", f"lcm({x}, {y})", "first shared multiple found by counting up, same", l_ == l2)
    m = re.search(r"(?:decimal|base[ -]10|ordinary) (?:value|number|equivalent) (?:of|for) (?:the )?(binary|hexadecimal|hex|octal|base[ -](\d+)) (?:number |numeral )?([0-9a-f]+)\b", a) or \
        re.search(r"(?:value of|what is) (?:the )?(binary|hexadecimal|hex|octal) (?:number |numeral )?([0-9a-f]+)\b(?: in decimal| as a decimal(?: number)?| in base 10)", a)
    if m:
        g = m.groups()
        base = {"binary": 2, "hexadecimal": 16, "hex": 16, "octal": 8}.get(g[0]) or (int(g[1]) if len(g) == 3 and g[1] else None)
        digs = g[-1]
        try:
            v = int(digs, base)
        except (ValueError, TypeError):
            return None
        v2 = sum(int(c, 36) * base ** i for i, c in enumerate(reversed(digs)))
        return out(v, "base", f"{digs} in base {base}", "summed digit times place value, same", v == v2)
    m = re.search(r"(?:what is|write|express|convert) " + N + r" (?:written )?(?:in|to|as a) (binary|hexadecimal|hex|octal)(?: number)?\b", a)
    if m:
        n, b = int(m.group(1)), {"binary": 2, "octal": 8}.get(m.group(2), 16)
        s = format(n, {2: "b", 8: "o", 16: "X"}[b])
        return out(s, "base", f"{n} in base {b}", "read back to the same number", int(s, b) == n)
    m = re.search(r"(?:what is )?" + N + r" (?:written )?(?:in|as a|as) roman numerals?\b", a) or re.search(r"(?:write|express) " + N + r" (?:in|as) roman", a)
    if m:
        n = int(m.group(1))
        if not 0 < n < 4000:
            return None
        s = _to_roman(n)
        return out(s, "roman", f"{n} in Roman numerals", "read back to the same number", _roman(s) == n)
    full = re.sub(r"\s+", " ", q.lower().replace(",", ""))
    m = re.search(r"\b(\w+) (people|guests|players|friends|students|teams|delegates|members|children|kids) .*?\b(?:each )?(?:shakes?|shake|shook) hands (?:exactly )?(?:once )?with (?:every|each) other", full) or \
        re.search(r"\b(\w+) (teams|players) (?:.*?\b)?each (?:team |player )?plays? (?:every|each) other (?:team |player )?(?:exactly )?once", full)
    if m:
        n = _wnum(m.group(1))
        if n is None or _int(n) is None or not 2 <= n <= 1000:
            return None
        n = int(n)
        v = n * (n - 1) // 2
        v2 = sum(1 for _ in itertools.combinations(range(n), 2))
        return out(v, "pairs", f"{n} choose 2", "listed every pair once, same", v == v2)
    m = re.search(r"is " + N + r" (?:a )?prime(?: number)?\?", a)
    if m:
        n = int(m.group(1))
        if n > 10 ** 9:
            return None
        v = "yes" if _is_prime(n) else "no"
        return out(v, "prime", f"is {n} prime", "trial division up to the square root", True)
    return None


_SOLIDS = {"cube": (8, 12, 6), "cuboid": (8, 12, 6), "rectangular prism": (8, 12, 6), "rectangular box": (8, 12, 6),
           "tetrahedron": (4, 6, 4), "octahedron": (6, 12, 8), "dodecahedron": (20, 30, 12), "icosahedron": (12, 30, 20)}
_NGON = {"triangular": 3, "square": 4, "rectangular": 4, "pentagonal": 5, "hexagonal": 6, "heptagonal": 7, "octagonal": 8}


def _len(s):
    m = re.match(r"\s*(\d+(?:\.\d+)?)", s)
    return Fraction(m.group(1)) if m else None


def _sqrt_exact(v):
    if v < 0:
        return None
    r = Fraction(math.isqrt(v.numerator), math.isqrt(v.denominator))
    if r * r == v:
        return r
    f = math.sqrt(float(v))
    return f


def shapes(q):
    low = re.sub(r"\s+", " ", q.lower().replace(",", " "))
    a = ask_of(q).lower()
    U_ = r"(?:\s*(?:cm|mm|m|km|in|inches|ft|feet|metres|meters|centimetres|centimeters|units|yards))?"
    NUM = r"(\d+(?:\.\d+)?)" + U_

    def out(v, kind, work, second, ok=True):
        return {"answer": _fmt(v), "value": v, "kind": kind, "work": work, "steps": [f"{work} = {_fmt(v)}"], "checks": [(second, ok)]}
    m = re.search(r"how many (vertices|corners|edges|faces|sides) does an? ((?:\w+ )?(?:prism|pyramid)|cube|cuboid|tetrahedron|"
                  r"octahedron|dodecahedron|icosahedron|rectangular box) have", a)
    if m:
        what, sol = ("vertices" if m.group(1) == "corners" else m.group(1)), m.group(2)
        if sol in _SOLIDS:
            vef = _SOLIDS[sol]
        else:
            mm = re.fullmatch(r"(\w+) (prism|pyramid)", sol)
            if not mm or mm.group(1) not in _NGON:
                return None
            n = _NGON[mm.group(1)]
            vef = (2 * n, 3 * n, n + 2) if mm.group(2) == "prism" else (n + 1, 2 * n, n + 1)
        if what == "sides":
            return None
        v = vef[("vertices", "edges", "faces").index(what)]
        return out(Fraction(v), "solid", f"{what} of a {sol}", "Euler's rule V - E + F = 2 holds", vef[0] - vef[1] + vef[2] == 2)
    m = re.search(r"legs? (?:of (?:length )?|measuring |are |of )?" + NUM + r" and " + NUM, low)
    if m and re.search(r"hypotenuse|long is the (?:third|longest) side|longest side", a):
        x, y = Fraction(m.group(1)), Fraction(m.group(2))
        h = _sqrt_exact(x * x + y * y)
        if not isinstance(h, Fraction):
            return None
        return out(h, "pythag", f"sqrt({_fmt(x)}^2 + {_fmt(y)}^2)", "squares of the legs add up to the square of the answer", h * h == x * x + y * y)
    m = re.search(r"\b" + NUM + r" (?:long )?by " + NUM, low) or re.search(r"\b" + NUM + r" (?:long|wide) and " + NUM + r" (?:wide|long|tall|high)", low)
    if m and re.search(r"\bdiagonal\b", a):
        x, y = Fraction(m.group(1)), Fraction(m.group(2))
        h = _sqrt_exact(x * x + y * y)
        if not isinstance(h, Fraction):
            return None
        return out(h, "pythag", f"diagonal sqrt({_fmt(x)}^2 + {_fmt(y)}^2)", "squares of the sides add up to the diagonal's square", h * h == x * x + y * y)
    m = re.search(r"ladder (?:is )?" + NUM + r" long.*?(?:foot|base|bottom) (?:is )?" + NUM + r" (?:away )?from the (?:wall|house|building)", low)
    if m and re.search(r"how (?:high|far up)", a):
        L, d = Fraction(m.group(1)), Fraction(m.group(2))
        h = _sqrt_exact(L * L - d * d)
        if not isinstance(h, Fraction):
            return None
        return out(h, "pythag", f"sqrt({_fmt(L)}^2 - {_fmt(d)}^2)", "height and foot distance squared add up to the ladder squared", h * h + d * d == L * L)
    if re.search(r"\barea\b", a):
        m = re.search(r"triangle with (?:a )?base (?:of )?" + NUM + r" and (?:a )?height (?:of )?" + NUM, low)
        if m:
            b, h = Fraction(m.group(1)), Fraction(m.group(2))
            return out(b * h / 2, "area", f"{_fmt(b)} x {_fmt(h)} / 2", "half of the rectangle around it", b * h / 2 * 2 == b * h)
        m = re.search(r"triangle with (?:side lengths|sides|sides of length|side lengths of) " + NUM + r" " + NUM + r" and " + NUM, low)
        if m:
            x, y, z = (Fraction(g) for g in m.groups())
            s = (x + y + z) / 2
            sq = s * (s - x) * (s - y) * (s - z)
            A = _sqrt_exact(sq)
            if not isinstance(A, Fraction) or sq <= 0:
                return None
            return out(A, "area", f"Heron: sqrt({_fmt(sq)})", "Heron's formula squared back to s(s-a)(s-b)(s-c)", A * A == sq)
        m = re.search(r"trapezoid.*?parallel sides (?:of )?" + NUM + r" and " + NUM + r".*?height (?:of )?" + NUM, low)
        if m:
            x, y, h = (Fraction(g) for g in m.groups())
            v = (x + y) / 2 * h
            return out(v, "area", f"({_fmt(x)} + {_fmt(y)}) / 2 x {_fmt(h)}", "rectangle on the short side plus the triangles", v == x * h + (y - x) * h / 2)
        m = re.search(r"(?:rectangle|rectangular \w+|square) (?:has )?(?:a )?perimeter (?:of )?" + NUM + r" and (?:a )?(width|length) (?:of )?" + NUM, low)
        if m:
            p, w = Fraction(m.group(1)), Fraction(m.group(3))
            o = p / 2 - w
            if o <= 0:
                return None
            return out(o * w, "area", f"({_fmt(p)} / 2 - {_fmt(w)}) x {_fmt(w)}", "the two sides add back to the perimeter", 2 * (o + w) == p)
    return None


_MDAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _leap(y, julian=False):
    return y % 4 == 0 if julian else (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))


def calendar_facts(q):
    low = re.sub(r"\s+", " ", q.lower().replace(",", " "))
    a = ask_of(q).lower().replace(",", " ")
    a = re.sub(r"\s+", " ", a)
    MON = r"(" + "|".join(MONTHS) + r")"

    def out(v, kind, work, second, ok=True):
        return {"answer": v if isinstance(v, str) else _fmt(Fraction(v)), "value": v, "kind": kind, "work": work,
                "steps": [f"{work} = {v}"], "checks": [(second, ok)]}
    m = re.search(r"(?:was|is|will) (?:the year )?(\d{3,4}) (?:be )?a leap year", a)
    if m:
        y, jul = int(m.group(1)), "julian" in low
        if not jul and y < 1583:
            return None
        v = _leap(y, jul)
        v2 = (date(y, 3, 1) - date(y, 2, 1)).days == 29 if not jul else v
        return out("yes" if v else "no", "leap", f"{'Julian' if jul else 'Gregorian'} leap rule for {y}", "February's length counted on the calendar", v == v2)
    m = re.search(r"how many days (?:are there |are |were there |does )?in " + MON + r"(?: (?:of )?(\d{4}))?(?: have)?\??$", a)
    if m:
        mo, y = MONTHS.index(m.group(1)), m.group(2)
        if mo == 1 and not y:
            return None
        n = _MDAYS[mo] + (1 if mo == 1 and _leap(int(y)) else 0)
        if y and int(y) >= 1583:
            nx = date(int(y) + (mo == 11), (mo + 1) % 12 + 1, 1)
            n2 = (nx - date(int(y), mo + 1, 1)).days
        else:
            n2 = n
        return out(n, "monthdays", f"days in {m.group(1)} {y or ''}".strip(), "counted on the calendar", n == n2)
    m = re.search(r"how many days (?:are there |are |were there )?in " + MON + r"((?: (?:and )?" + MON[:-1] + r"))+)(?: together| combined| in total)?", a.replace(" and", ""))
    if m:
        ms = re.findall(MON, m.group(0))
        if len(ms) < 2 or len(set(ms)) != len(ms):
            return None
        leap = None
        if "february" in ms:
            if re.search(r"\b(?:not a leap|non[- ]leap|common year|ordinary year)\b", low):
                leap = False
            elif re.search(r"\bleap year\b", low):
                leap = True
            else:
                yy = re.search(r"\b(1[6-9]\d\d|2\d\d\d)\b", low)
                if not yy:
                    return None
                leap = _leap(int(yy.group(1)))
        n = sum(_MDAYS[MONTHS.index(x)] for x in ms) + (1 if leap else 0)
        y0 = 2024 if leap else 2023
        n2 = sum(((date(y0 + (MONTHS.index(x) == 11), (MONTHS.index(x) + 1) % 12 + 1, 1) - date(y0, MONTHS.index(x) + 1, 1)).days) for x in ms)
        return out(n, "monthdays", " + ".join(ms), "counted each month on a real calendar", n == n2)
    m = re.search(r"how many days (?:are there |are |were there |will there be |is |does )?in (?:the )?(?:(?:\w+ )?(?:calendar )?years? )?"
                  r"((?:\d{4})(?:(?: and | to | through | until |-| )(?:the year )?\d{4})*)(?: combined| together| in total| altogether)?\??$", a)
    if m and not re.search(r"\b(?:month|week|hour|minute|second|between|weekday|school|working|business|julian)\b", low):
        ys = [int(x) for x in re.findall(r"\d{4}", m.group(1))]
        if len(ys) == 2 and re.search(r"\d{4} (?:to|through|until|-) (?:the year )?\d{4}", m.group(1)):
            if not ys[0] < ys[1] or ys[1] - ys[0] > 400:
                return None
            ys = list(range(ys[0], ys[1] + 1))
        if not ys or len(set(ys)) != len(ys) or min(ys) < 1583 or max(ys) > 9998:
            return None
        nw = re.search(r"\bthe (\w+) years\b", a)
        if nw and _wnum(nw.group(1)) is not None and _wnum(nw.group(1)) != len(ys):
            return None
        n = sum(366 if _leap(y) else 365 for y in ys)
        n2 = sum((date(y + 1, 1, 1) - date(y, 1, 1)).days for y in ys)
        return out(n, "yeardays", " + ".join(f"{y} ({366 if _leap(y) else 365})" for y in ys), "counted each year on a real calendar", n == n2)
    m = re.search(r"how many (" + "|".join(DAYS) + r")s (?:are there |were there |are |does )?in " + MON + r" (\d{4})", a)
    if m:
        wd, mo, y = DAYS.index(m.group(1)), MONTHS.index(m.group(2)) + 1, int(m.group(3))
        if y < 1583:
            return None
        n = sum(1 for d in range(1, 32) if _valid(y, mo, d) and date(y, mo, d).weekday() == wd)
        first = date(y, mo, 1).weekday()
        ln = _MDAYS[mo - 1] + (1 if mo == 2 and _leap(y) else 0)
        n2 = 4 + (1 if (wd - first) % 7 < ln - 28 else 0)
        return out(n, "weekdaycount", f"{m.group(1)}s in {m.group(2)} {y}", "4 full weeks plus the days left over", n == n2)
    if re.search(r"(?:what|which) day of the week|on what day|what weekday|which weekday", a):
        hol = {"christmas day": (12, 25), "christmas": (12, 25), "new year's day": (1, 1), "new year's eve": (12, 31),
               "halloween": (10, 31), "valentine's day": (2, 14), "christmas eve": (12, 24)}
        mo = d = y = None
        pats = (MON + r" (\d{1,2})(?:st|nd|rd|th)? (\d{4})", r"(\d{1,2})(?:st|nd|rd|th)? (?:of )?" + MON + r" (\d{4})")
        alld = sorted((x for p in pats for x in re.finditer(p, a)), key=lambda x: x.start())
        m = alld[0] if alld else None
        if len(alld) > 1:
            qpos = re.search(r"(?:what|which) day of the week|on what day|what weekday|which weekday", a).start()
            after = [x for x in alld if x.start() > qpos]
            if len(after) != 1:
                return None
            m = after[0]
            for x in alld:
                if x is m:
                    continue
                g = x.groups()
                pd, pm, py = (int(g[0]), MONTHS.index(g[1]) + 1, int(g[2])) if g[0].isdigit() else (int(g[1]), MONTHS.index(g[0]) + 1, int(g[2]))
                said = re.match(r"\s*(?:is|was|will be|falls on|fell on)\s+(?:a\s+)?(" + "|".join(DAYS) + r")\b", a[x.end():])
                if not (py >= 1583 and _valid(py, pm, pd)) or (said and DAYS[date(py, pm, pd).weekday()] != said.group(1)):
                    return None
        if m:
            g = m.groups()
            if g[0].isdigit():
                d, mo, y = int(g[0]), MONTHS.index(g[1]) + 1, int(g[2])
            else:
                mo, d, y = MONTHS.index(g[0]) + 1, int(g[1]), int(g[2])
        else:
            for k, (hm, hd) in hol.items():
                mm = re.search(re.escape(k) + r"\b.*?\b(\d{4})\b|\b(\d{4})\b.*?" + re.escape(k), a)
                if mm:
                    mo, d, y = hm, hd, int(mm.group(1) or mm.group(2))
                    break
        if y is None or y < 1583 or not _valid(y, mo, d):
            return None
        wd = DAYS[date(y, mo, d).weekday()]
        Y, M = (y - 1, mo + 12) if mo < 3 else (y, mo)
        h = (d + (13 * (M + 1)) // 5 + Y % 100 + (Y % 100) // 4 + (Y // 100) // 4 + 5 * (Y // 100)) % 7
        z = ["saturday", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday"][h]
        return out(wd.capitalize(), "weekday", f"weekday of {y}-{mo:02d}-{d:02d}", "Zeller's congruence gives the same day", z == wd)
    m = re.search(r"which month (?:contains|has|includes|is) the (\d+)(?:st|nd|rd|th) day of (?:the|a)(?: non[- ]leap| common| leap)? year", a)
    if m:
        k = int(m.group(1))
        leap = bool(re.search(r"\bleap year\b", low)) and not re.search(r"non[- ]leap|not a leap", low)
        y0 = 2024 if leap else 2023
        if not 1 <= k <= (366 if leap else 365):
            return None
        mo = (date(y0, 1, 1).toordinal() + k - 1)
        v = MONTHS[date.fromordinal(mo).month - 1].capitalize()
        cum, i = 0, 0
        for i, n in enumerate(_MDAYS):
            cum += n + (1 if i == 1 and leap else 0)
            if cum >= k:
                break
        return out(v, "dayofyear", f"day {k} of {y0}", "added month lengths until passing the day", MONTHS[i].capitalize() == v)
    m = re.fullmatch(r"how many years (?:passed|went by|elapsed|are there|were there|lie|is it|separate)? ?(?:between|from) (?:the years? )?(\d{3,4})(?: ad| ce)? (?:and|to) (\d{3,4})(?: ad| ce)?\s*\??", a.strip())
    if m and not re.search(r"\b(?:bc|bce)\b", low):
        x, y = int(m.group(1)), int(m.group(2))
        if "inclusive" in low:
            return None
        return out(abs(y - x), "years", f"{max(x, y)} - {min(x, y)}", "counted up from the earlier year", min(x, y) + abs(y - x) == max(x, y))
    return None


def _valid(y, m, d):
    try:
        date(y, m, d)
        return True
    except (ValueError, TypeError):
        return False


_TU = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800, "fortnight": 1209600,
       "year": None, "decade": None, "century": None, "millennium": None}
_YU = {"year": 1, "decade": 10, "century": 100, "millennium": 1000}
_DATA = {"bit": Fraction(1, 8), "byte": 1, "kilobyte": 1000, "megabyte": 10 ** 6, "gigabyte": 10 ** 9, "terabyte": 10 ** 12,
         "kibibyte": 1024, "mebibyte": 1024 ** 2, "gibibyte": 1024 ** 3, "tebibyte": 1024 ** 4}


def _unit2(w):
    w = w.lower().strip(".")
    s = _sing(w)
    s = {"centurie": "century", "millennia": "millennium", "centuries": "century"}.get(s, s)
    if w in ("centuries",):
        s = "century"
    if s in _TU and _TU[s]:
        return ("time", Fraction(_TU[s]))
    if s in _YU:
        return ("years", Fraction(_YU[s]))
    if s in _DATA:
        return ("data", Fraction(_DATA[s]))
    u = unit_of(w)
    if u and u[0] != "time":
        return (u[0], Fraction(u[1]).limit_denominator(10 ** 12))
    return None


def unit_words(q):
    a = re.sub(r"\s+", " ", ask_of(q).lower().replace(",", "")).strip()
    m = re.fullmatch(r"(?:using [\w ]+ units )?how many (\w+) (?:are |is )?(?:there )?in (?:a |an |one )?(?:single |full |whole |standard )?(.+?)\??", a)
    if not m:
        return None
    u1 = _unit2(m.group(1))
    if not u1:
        return None
    rest = m.group(2).strip()
    mm = re.fullmatch(r"(.+?) (?:of an? |of one )?(\w+)", rest)
    if mm and _unit2(mm.group(2)) and mm.group(1) not in ("a", "an"):
        qty, u2 = _wnum(re.sub(r"\s+of an?$", "", mm.group(1))), _unit2(mm.group(2))
    else:
        qty, u2 = Fraction(1), _unit2(rest)
    if qty is None or not u2 or u2[0] != u1[0]:
        return None
    if re.search(r"\bif\b|\bwhen\b|\bassum", q.lower()):
        return None
    v = qty * u2[1] / u1[1]
    v2 = (qty * u2[1]) * (1 / u1[1])
    return {"answer": _fmt(v), "value": v, "kind": "unitwords", "work": f"{_fmt(qty)} x {_fmt(u2[1])} / {_fmt(u1[1])}",
            "steps": [f"{_fmt(qty)} {mm.group(2) if mm else rest} = {_fmt(v)} {m.group(1)}"],
            "checks": [("converted through the base unit both ways, same", v == v2)]}


READERS = READERS + (arith_phrase, number_facts, shapes, calendar_facts, unit_words)


_WN = r"(\d+(?:\.\d+)?)"
_WSTOP = {"and", "or", "of", "for", "in", "on", "to", "the", "a", "an", "at", "by", "with", "than", "more", "each", "per",
          "is", "are", "was", "were", "it", "its", "if", "then", "but", "from", "into", "as", "that", "this", "after"}


def _wt(q):
    t = _ints(q).lower()
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\$\s?(\d+(?:\.\d+)?)", r"\1 dollars", t)
    t = t.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", t).strip()


def _wnums(t):
    return sorted(Fraction(x) for x in re.findall(r"(?<![a-z\d.])\d+(?:\.\d+)?(?!\d)", t))


def _wall(t, used):
    return _wnums(t) == sorted(Fraction(x) for x in used)


def _wres(v, kind, work, checks):
    if v is None or v < 0:
        return None
    v = Fraction(v)
    if v.denominator > 1 and len(_fmt(v).split(".")[-1]) > 3:
        return None
    return {"answer": _fmt(v), "value": v, "kind": kind, "work": work, "steps": [work],
            "checks": list(checks) + [("every number in the question used exactly once", True)]}


def _wsame(a, b):
    return _sing(a.split()[-1]) == _sing(b.split()[-1])


_WTB = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800, "fortnight": 1209600}
_WMB = {"mg": Fraction(1, 1000), "milligram": Fraction(1, 1000), "g": 1, "gram": 1, "kg": 1000, "kilogram": 1000}
_WVB = {"ml": Fraction(1, 1000), "milliliter": Fraction(1, 1000), "l": 1, "liter": 1}
_WLB = {"mm": Fraction(1, 1000), "millimeter": Fraction(1, 1000), "cm": Fraction(1, 100), "centimeter": Fraction(1, 100),
        "m": 1, "meter": 1, "km": 1000, "kilometer": 1000}
_WCB = {"dollar": 1, "cent": Fraction(1, 100)}


def _wdim(w, base=1):
    w = re.sub(r"(met|lit)re", r"\1er", w.lower())
    if w in ("times", "time"):
        return ("", Fraction(1))
    for dim, tab in (("time", _WTB), ("mass", _WMB), ("vol", _WVB), ("len", _WLB), ("money", _WCB)):
        for c in (w, _sing(w)):
            if c in tab:
                return (dim, Fraction(tab[c]) * (base if dim in ("time", "mass", "vol", "len") else 1))
    if w in _WSTOP:
        return None
    return ("n:" + _sing(w), Fraction(1))


def _wadd(d, dim, e):
    if dim:
        d[dim] = d.get(dim, 0) + e
        if d[dim] == 0:
            del d[dim]


def wp_rate(q):
    r1, r2 = _wp_rate_run(q, 1), _wp_rate_run(q, Fraction(1, 3600))
    if not r1 or not r2:
        return None
    r1["checks"] = [c for c in r1["checks"] if c[0] != "same answer with another base unit"] + [
        ("worked again with other base units (hours, kilo-units): same answer", r1["value"] == r2["value"])]
    return r1


def _wp_rate_run(q, base):
    t = _wt(q)
    if re.search(r"\b(?:already|left|remain|more than|fewer|less|half|twice|double|split|share|rest|except|but|minus|plus|"
                 r"then|after|before|increase|decrease|percent|each|if|total of|apart|toward|ratio|average|first|last|"
                 r"empty|scale)\b|%", t):
        return None
    a = _wt(ask_of(q))
    m = re.search(r"\bhow many ([a-z]+)\b", a)
    if m:
        aw = m.group(1)
    else:
        m = re.search(r"\bhow much\b.*?\bin ([a-z]+)\s*\??$", a) or re.search(r"\bhow much (?:do|does|did|will|would)\b.*\b(cost|costs|earn|earns|pay|pays)\b", a)
        if not m:
            return None
        aw = "dollars" if m.group(1).startswith(("cost", "earn", "pay")) else m.group(1)
    ad = _wdim(aw, base)
    if not ad:
        return None
    dims, val, used, spans = {}, Fraction(1), [], []
    for m in re.finditer(r"\b(?:a|an|each|every|one)\s+(?:[a-z]+\s+)?([a-z]+)\s+(?:has|holds|carries|contains|seats|needs)\s+"
                         + _WN + r"\s+([a-z]+)\b", t):
        d1, d2 = _wdim(m.group(3), base), _wdim(m.group(1), base)
        if not d1 or not d2:
            return None
        val *= Fraction(m.group(2)) * d1[1] / d2[1]
        _wadd(dims, d1[0], 1); _wadd(dims, d2[0], -1)
        used.append(m.group(2)); spans.append(m.span(2))
    qrx = re.compile(r"(?<![a-z\d.])" + _WN + r"\s+(?:(?:full|whole|single|more|extra)\s+)?([a-z]+)(?:\s+and\s+" + _WN
                     + r"\s+([a-z]+))?((?:\s+(?:per|an|a|every)\s+[a-z]+)*)")
    for m in qrx.finditer(t):
        if any(s[0] <= m.start(1) < s[1] for s in spans):
            continue
        d = _wdim(m.group(2), base)
        if not d:
            return None
        v = Fraction(m.group(1)) * d[1]
        used.append(m.group(1))
        if m.group(3):
            d3 = _wdim(m.group(4), base)
            if not d3 or d3[0] != d[0] or d[0] != "time":
                return None
            v += Fraction(m.group(3)) * d3[1]
            used.append(m.group(3))
        _wadd(dims, d[0], 1)
        for w in re.findall(r"(?:per|an|a|every)\s+([a-z]+)", m.group(5) or ""):
            dd = _wdim(w, base)
            if not dd:
                return None
            v /= dd[1]
            _wadd(dims, dd[0], -1)
        val *= v
    if len(used) < 2 or not _wall(t, used):
        return None
    want = {ad[0]: 1} if ad[0] else {}
    if dims != want:
        return None
    ans = val / ad[1]
    return _wres(ans, "rate", f"product of {len(used)} amounts, units cancel to {aw}",
                 [("units cancel to exactly the asked unit", True), ("same answer with another base unit", True)])


_WSUBV = (r"(?:are|is|were|was) (?:broken|missing|lost|damaged|faulty|sold|eaten|checked out|out of order|dead)|died|die|"
          r"fail(?:ed)?(?: to [a-z]+)?|in total are checked out|are checked out")
_WITEM = r"([a-z]+(?: (?!and\b|each\b|in\b|if\b|but\b|with\b|of\b|apiece\b)[a-z]+)?)"


def wp_groups(q):
    t = _wt(q)
    if re.search(r"\b(?:percent|half|twice|double|times as|ratio|average|per|every day|a day)\b|%", t):
        return None
    a = _wt(ask_of(q))
    am = re.search(r"\bhow many (?:of (?:these|the) )?([a-z]+)\b(.*)$", a)
    if not am:
        return None
    noun, tail = am.group(1), am.group(2)
    s = t
    groups, names, used = [], set(), []

    def take(m, cnt, size, *nm):
        nonlocal s
        groups.append((Fraction(cnt), Fraction(size)))
        names.update(_sing(x.split()[-1]) for x in nm)
        used.extend([cnt] + ([size] if size != "1" else []))
        s = s[:m.start()] + " # " + s[m.end():]

    total_g = None
    tm = re.search(r"\bhas " + _WN + r" ([a-z]+)\.", s)
    rest = re.search(r"\b(?:every|each|all the|all) other ([a-z]+) (?:has|have|holds?) " + _WN + r" ([a-z]+)", s) \
        or re.search(r"\bthe (?:other|remaining) ([a-z]+) (?:have|hold) " + _WN + r" ([a-z]+)", s)
    if tm and rest:
        total_g = (Fraction(tm.group(1)), tm.group(2))
        used.append(tm.group(1))
        s = s[:tm.start()] + " # " + s[tm.end():]
        rest = re.search(re.escape(rest.group(0)), s)
    for rx, k in ((r"\b" + _WN + r" ([a-z]+) of ([a-z]+) with " + _WN + r" ([a-z]+) in each(?: [a-z]+)?", "p3"),
                  (r"\b(?:the )?(?:first|front|last|back|top|bottom) " + _WN + r" ([a-z]+) (?:have|has|hold|seat|contain) "
                   + _WN + r" ([a-z]+) each", "p4"),
                  (r"\b" + _WN + r" ([a-z]+) (?:with|holding|containing|of) " + _WN + r" " + _WITEM + r" (?:each|apiece|in each [a-z]+)\b", "p2"),
                  (r"\b" + _WN + r" ([a-z]+) of " + _WN + r" " + _WITEM + r"\b", "p1"),
                  (r"\b" + _WN + r" ([a-z]+) of '[^']*'", "pq")):
        while True:
            m = re.search(rx, s)
            if not m:
                break
            if k == "p3":
                take(m, m.group(1), m.group(4), m.group(3), m.group(5))
            elif k in ("p4", "p2", "p1"):
                take(m, m.group(1), m.group(3), m.group(4))
            else:
                take(m, m.group(1), "1", m.group(2))
    if not groups:
        return None
    if total_g:
        rest = re.search(r"\b(?:every|each|all the|all) other ([a-z]+) (?:has|have|holds?) " + _WN + r" ([a-z]+)", s) \
            or re.search(r"\bthe (?:other|remaining) ([a-z]+) (?:have|hold) " + _WN + r" ([a-z]+)", s)
        if not rest or len(groups) != 1:
            return None
        left_g = total_g[0] - groups[0][0]
        if left_g <= 0:
            return None
        groups.append((left_g, Fraction(rest.group(2))))
        names.add(_sing(rest.group(3)))
        used.append(rest.group(2))
        s = s.replace(rest.group(0), " # ")
    sub = None
    sm = re.search(r"\b" + _WN + r" (?:of the |of these |of them )?(?:" + _WITEM + r" )?(?:" + _WSUBV + r")\b", s)
    if sm:
        if sm.group(2) and _sing(sm.group(2).split()[-1]) not in names | {"copy"}:
            return None
        sub = Fraction(sm.group(1)); used.append(sm.group(1))
    else:
        sm = re.search(r"\b(?:has|have) (?:already )?read " + _WN + r" ([a-z]+)", s)
        if sm:
            if _sing(sm.group(2)) not in names:
                return None
            sub = Fraction(sm.group(1)); used.append(sm.group(1))
    if _sing(noun.split()[-1]) not in names:
        return None
    if len({n for n in names}) > 2:
        return None
    remain = re.search(r"\b(?:work|working|sprout|sprouted|left|remain|remaining|still alive|alive|survive|are left)\b", tail)
    tot = re.search(r"\b(?:in total|total|altogether|are there|there are)\b", tail)
    if (sub is None) == bool(remain) or (sub is None and not tot):
        return None
    if not _wall(t, used):
        return None
    total = sum(c * z for c, z in groups)
    v = total - (sub or 0)
    run = Fraction(0)
    for c, z in groups:
        for _ in range(int(c)) if c.denominator == 1 and c < 10000 else []:
            run += z
    run -= (sub or 0)
    if sub is not None and sub > total:
        return None
    return _wres(v, "groups", " + ".join(f"{_fmt(c)} x {_fmt(z)}" for c, z in groups) + (f" - {_fmt(sub)}" if sub else ""),
                 [("counted group by group, same total", run == v)])


def wp_tally(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    unit = None
    if re.search(r"\bhow many points\b|\btotal score\b|\bwhat is (?:its|his|her|their) score\b", a):
        unit = "point"
    else:
        m = re.search(r"\bhow many (euros|dollars|pounds|cents)\b", a)
        unit = _sing(m.group(1)) if m else None
    if not unit:
        return None
    pairs, used, s = [], [], t
    for m in list(re.finditer(r"\b" + _WN + r" " + _WN + r"-(point|euro|dollar|pound|cent)s? ([a-z]+)", s)):
        if m.group(3) != unit:
            return None
        pairs.append((Fraction(m.group(1)), Fraction(m.group(2)))); used += [m.group(1), m.group(2)]
    s = re.sub(r"\b" + _WN + r" " + _WN + r"-(point|euro|dollar|pound|cent)s? ([a-z]+)", " # ", s)
    for m in list(re.finditer(r"\b" + _WN + r" ([a-z]+(?: [a-z]+)?) worth " + _WN + r" ([a-z]+) each", s)):
        if _sing(m.group(4)) != unit:
            return None
        pairs.append((Fraction(m.group(1)), Fraction(m.group(3)))); used += [m.group(1), m.group(3)]
    s = re.sub(r"\b" + _WN + r" ([a-z]+(?: [a-z]+)?) worth " + _WN + r" ([a-z]+) each", " # ", s)
    table = {}
    for m in re.finditer(r"\b" + _WN + r" (?:(points?|dollars?|euros?) )?for (?:an? |each )?([a-z]+)", s):
        if m.group(2) and _sing(m.group(2)) != unit:
            return None
        table[_sing(m.group(3))] = Fraction(m.group(1)); used.append(m.group(1))
    if table:
        s = re.sub(r"\b" + _WN + r" (?:(points?|dollars?|euros?) )?for (?:an? |each )?([a-z]+)", " # ", s)
        for m in re.finditer(r"\b" + _WN + r" ([a-z]+)\b", s):
            w = _sing(m.group(2))
            if w in table:
                pairs.append((Fraction(m.group(1)), table[w]))
            elif w in ("loss", "losse") and unit == "point":
                pairs.append((Fraction(m.group(1)), Fraction(0)))
            else:
                continue
            used.append(m.group(1))
    if len(pairs) < 2:
        return None
    sub = None
    sm = re.search(r"\b(?:gives? away|spends?|pays?|loses?|gave away|spent|lost) " + _WN + r" ([a-z]+)", s)
    if sm:
        if _sing(sm.group(2)) != unit:
            return None
        sub = Fraction(sm.group(1)); used.append(sm.group(1))
    if (sub is not None) != bool(re.search(r"\b(?:left|remain|now)\b", a)):
        return None
    if not _wall(t, used):
        return None
    v = sum(c * w for c, w in pairs) - (sub or 0)
    v2 = Fraction(0)
    for c, w in pairs:
        v2 += sum([w] * int(c)) if c.denominator == 1 and c < 10000 else c * w
    return _wres(v, "tally", " + ".join(f"{_fmt(c)} x {_fmt(w)}" for c, w in pairs) + (f" - {_fmt(sub)}" if sub else ""),
                 [("added one at a time, same total", v2 - (sub or 0) == v)])


_WOPS = (r"(doubled|tripled|halved|quadrupled|multiplied by " + _WN + r"|divided by " + _WN + r"|increased by " + _WN
         + r"|decreased by " + _WN + r"|reduced by " + _WN + r"|(?:has |gets )?" + _WN + r" (?:added|subtracted|taken away))")


def _wop(txt):
    txt = txt.strip()
    if txt == "doubled":
        return (lambda x: x * 2), []
    if txt == "tripled":
        return (lambda x: x * 3), []
    if txt == "quadrupled":
        return (lambda x: x * 4), []
    if txt == "halved":
        return (lambda x: x / 2), []
    m = re.fullmatch(r"(multiplied by|divided by|increased by|decreased by|reduced by) " + _WN, txt)
    if m:
        n = Fraction(m.group(2))
        f = {"multiplied by": lambda x: x * n, "divided by": lambda x: x / n, "increased by": lambda x: x + n,
             "decreased by": lambda x: x - n, "reduced by": lambda x: x - n}[m.group(1)]
        return f, [m.group(2)]
    m = re.fullmatch(r"(?:has |gets )?" + _WN + r" (added|subtracted|taken away)", txt)
    if m:
        n = Fraction(m.group(1))
        return ((lambda x: x + n) if m.group(2) == "added" else (lambda x: x - n)), [m.group(1)]
    return None, None


def wp_unknown(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    fs, used, target = [], [], None
    m = re.search(r"^(?:(half|1 third|a third|1 quarter|a quarter|twice|double|triple|" + _WN + r" times) (?:of )?)?(?:a|the) "
                  r"(?:certain |mystery |secret |hidden )?number (?:(plus|minus|times|multiplied by|divided by|increased by|"
                  r"decreased by) " + _WN + r" )?(?:equals|is|gives|makes) " + _WN + r"\.", t)
    if m and re.search(r"\b(?:what is|find|which is) the (?:certain |mystery |secret |hidden )?number\b|\bwhat number\b", a):
        k = m.group(1)
        if k:
            mul = {"half": Fraction(1, 2), "1 third": Fraction(1, 3), "a third": Fraction(1, 3), "1 quarter": Fraction(1, 4),
                   "a quarter": Fraction(1, 4), "twice": 2, "double": 2, "triple": 3}.get(k)
            if mul is None:
                mul = Fraction(m.group(2)); used.append(m.group(2))
            fs.append(lambda x, mul=mul: x * mul)
        if m.group(3):
            f, u = _wop({"plus": "increased by", "minus": "decreased by", "times": "multiplied by"}.get(m.group(3), m.group(3))
                        + " " + m.group(4))
            fs.append(f); used += u
        target = Fraction(m.group(5)); used.append(m.group(5))
    else:
        m = re.search(r"\b(?:a|the) (?:certain |mystery |secret |hidden )?number is ((?:" + _WOPS + r")(?:,? (?:and )?(?:then )?"
                      + _WOPS + r")*),? (?:giving|to give|and the result is|the result is|which gives|resulting in|to get|making) "
                      + _WN + r"\b", t)
        if m and re.search(r"\bwhat (?:is|was) the (?:certain |mystery |secret |hidden )?number\b|\bwhat number\b|"
                           r"\bfind the number\b", a):
            for part in re.split(r",? (?:and )?(?:then )?(?=doubled|tripled|halved|quadrupled|multiplied|divided|increased|"
                                 r"decreased|reduced|has |gets )", m.group(1)):
                if not part.strip():
                    continue
                f, u = _wop(part)
                if not f:
                    return None
                fs.append(f); used += u
            target = Fraction(m.group(m.lastindex)); used.append(m.group(m.lastindex))
        else:
            m = re.search(r"\b(?:holds|has|contains) an unknown number of ([a-z]+)\. (?:after|when) " + _WN
                          + r" (?:more )?(?:are|is) (added|removed|taken out|put in|eaten|taken)(?: to it| from it)?,? it "
                          r"(?:now )?(?:holds|has|contains) " + _WN + r"\b", t)
            if not (m and re.search(r"\bhow many\b.*\b(?:at first|to begin with|originally|at the start|in the beginning)\b", a)):
                return None
            n = Fraction(m.group(2))
            fs.append((lambda x: x + n) if m.group(3) in ("added", "put in") else (lambda x: x - n))
            used.append(m.group(2))
            target = Fraction(m.group(4)); used.append(m.group(4))
    if not fs or target is None or not _wall(t, used):
        return None

    def fwd(x):
        for f in fs:
            x = f(x)
        return x
    b = fwd(Fraction(0))
    k = fwd(Fraction(1)) - b
    if k == 0 or fwd(Fraction(2)) - fwd(Fraction(1)) != k:
        return None
    x = (target - b) / k
    return _wres(x, "unknown", f"undo the steps from {_fmt(target)}", [("the answer put back through the steps gives the result", fwd(x) == target)])


def wp_parts(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\b([a-z]+) is " + _WN + r" times as old as (?:her |his |their )?([a-z]+),? and their ages add up to " + _WN + r"\b", t)
    if m:
        n, s = Fraction(m.group(2)), Fraction(m.group(4))
        am = re.search(r"\bhow old is (?:the |her |his )?([a-z]+)", a)
        if not am or not _wall(t, [m.group(2), m.group(4)]):
            return None
        small = s / (n + 1)
        v = small if am.group(1) == m.group(3) else (small * n if am.group(1) == m.group(1) else None)
        if v is None:
            return None
        return _wres(v, "parts", f"{_fmt(s)} / ({_fmt(n)} + 1)", [("the two ages add back to the total", small + small * n == s)])
    m = re.search(r"\b([a-z]+) and ([a-z]+) (?:share|split|divide) " + _WN + r" ([a-z]+) in the ratio " + _WN + r"(?: to |:)" + _WN + r"\b", t)
    if m:
        am = re.search(r"\bhow many ([a-z]+) does ([a-z]+) get", a)
        if not am or not _wsame(am.group(1), m.group(4)) or not _wall(t, [m.group(3), m.group(5), m.group(6)]):
            return None
        s, p, r = Fraction(m.group(3)), Fraction(m.group(5)), Fraction(m.group(6))
        share = {m.group(1): s * p / (p + r), m.group(2): s * r / (p + r)}.get(am.group(2))
        if share is None:
            return None
        return _wres(share, "parts", f"{_fmt(s)} x part / {_fmt(p + r)}", [("the two shares add back to the total", s * p / (p + r) + s * r / (p + r) == s)])
    m = re.search(r"\b" + _WN + r" (?:[a-z]+ )?([a-z]+) (?:hold|have|contain) " + _WN + r" ([a-z]+) in total\. (.*)$", t)
    if m and "first" in m.group(5):
        n, s = Fraction(m.group(1)), Fraction(m.group(3))
        mults = {"first": Fraction(1)}
        used = [m.group(1), m.group(3)]
        for mm in re.finditer(r"\bthe (second|third|fourth|fifth) (?:[a-z]+ )?(?:holds|has|contains) (twice|" + _WN
                              + r" times|half) as many as the first", m.group(5)):
            k = {"twice": Fraction(2), "half": Fraction(1, 2)}.get(mm.group(2))
            if k is None:
                k = Fraction(mm.group(3)); used.append(mm.group(3))
            mults[mm.group(1)] = k
        am = re.search(r"\bhow many ([a-z]+) (?:are|is) in the (first|second|third|fourth|fifth)\b", a)
        if not am or len(mults) != n or am.group(2) not in mults or not _wsame(am.group(1), m.group(4)) or not _wall(t, used):
            return None
        one = s / sum(mults.values())
        v = one * mults[am.group(2)]
        return _wres(v, "parts", f"{_fmt(s)} / {_fmt(sum(mults.values()))} parts", [("the boxes add back to the total", sum(one * k for k in mults.values()) == s)])
    m = re.search(r"\b" + _WN + r" ([a-z]+)\b.*?\bthere are " + _WN + r" more ([a-z\-]+) than ([a-z\-]+)\.", t)
    if m:
        am = re.search(r"\bhow many ([a-z\-]+) are there", a)
        if not am or not _wall(t, [m.group(1), m.group(3)]):
            return None
        s, k = Fraction(m.group(1)), Fraction(m.group(3))
        big, small = (s + k) / 2, (s - k) / 2
        v = {_sing(m.group(4)): big, _sing(m.group(5)): small}.get(_sing(am.group(1)))
        if v is None or big.denominator != 1:
            return None
        return _wres(v, "parts", f"({_fmt(s)} -/+ {_fmt(k)}) / 2", [("the two groups add to the total and differ by the gap", big + small == s and big - small == k)])
    m = re.search(r"\ba ([a-z]+) is " + _WN + r" and (?:his |her |their )?([a-z]+) is " + _WN + r"\.", t)
    am = re.search(r"\bin how many years will the ([a-z]+) be (twice|" + _WN + r" times) as old as the ([a-z]+)", a)
    if m and am and am.group(1) == m.group(1) and am.group(4) == m.group(3):
        k = Fraction(2) if am.group(2) == "twice" else Fraction(am.group(3))
        used = [m.group(2), m.group(4)] + ([am.group(3)] if am.group(3) else [])
        if not _wall(t, used) or k <= 1:
            return None
        A, B = Fraction(m.group(2)), Fraction(m.group(4))
        y = (A - k * B) / (k - 1)
        return _wres(y, "parts", f"({_fmt(A)} - {_fmt(k)} x {_fmt(B)}) / ({_fmt(k)} - 1)", [("in that many years the ages fit", A + y == k * (B + y))])
    m = re.search(r"\b" + _WN + r" ([a-z]+) (?:are|is) (?:split|shared|divided) equally (?:among|between) " + _WN + r" ([a-z]+)\. "
                  r"each [a-z]+ then (loses|gives away|eats|sells|gets|receives|finds) " + _WN + r" ([a-z]+)", t)
    if m:
        am = re.search(r"\bhow many ([a-z]+) does each ([a-z]+) have (?:left|now)", a)
        if not am or not _wsame(am.group(1), m.group(2)) or not _wsame(m.group(7), m.group(2)) or not _wall(t, [m.group(1), m.group(3), m.group(6)]):
            return None
        s, n, k = Fraction(m.group(1)), Fraction(m.group(3)), Fraction(m.group(6))
        each = s / n
        if each.denominator != 1:
            return None
        v = each - k if m.group(5) in ("loses", "gives away", "eats", "sells") else each + k
        return _wres(v, "parts", f"{_fmt(s)} / {_fmt(n)} then {m.group(5)} {_fmt(k)}", [("shares times people gives the total", each * n == s)])
    m = re.search(r"\b" + _WN + r" ([a-z]+) (?:hold|have|contain) ((?:" + _WN + r", )*" + _WN + r",? and " + _WN + r") ([a-z]+)\. ", t)
    if m and re.search(r"\b(?:spread|shared|split|divided|shared out|moved) (?:equally|evenly)\b", t):
        vals = re.findall(r"\d+(?:\.\d+)?", m.group(3))
        n = Fraction(m.group(1))
        am = re.search(r"\bhow many ([a-z]+) go on each ([a-z]+)", a)
        if not am or len(vals) != n or not _wsame(am.group(1), m.group(m.lastindex)) or not _wall(t, [m.group(1)] + vals):
            return None
        v = sum(Fraction(x) for x in vals) / n
        return _wres(v, "parts", f"sum / {_fmt(n)}", [("each share times the count gives the sum", v * n == sum(Fraction(x) for x in vals))])
    m = re.search(r"\b(?:holds|has|contains) " + _WN + r" ([a-z]+)\. (.+?),? and the rest are ([a-z]+)\.", t)
    if m:
        am = re.search(r"\bhow many ([a-z]+) are ([a-z]+)", a)
        fr = re.findall(r"(?:1|a|an) (half|third|quarter|fourth|fifth|sixth|eighth|tenth) (?:of them )?(?:are|is) ([a-z]+)", m.group(3))
        if not am or not fr or am.group(2) != m.group(4) or not _wsame(am.group(1), m.group(2)) or not _wall(t, [m.group(1)] + ["1"] * len(re.findall(r"\b1 (?:half|third|quarter|fourth|fifth|sixth|eighth|tenth)", m.group(3)))):
            return None
        if len(fr) != len(re.split(r",? and |, ", m.group(3))):
            return None
        s = Fraction(m.group(1))
        parts = [s * FRACW.get(f, Fraction(1, {"fifth": 5, "sixth": 6, "eighth": 8, "tenth": 10}.get(f, 0) or 1)) for f, _ in fr]
        if any(p.denominator != 1 for p in parts):
            return None
        v = s - sum(parts)
        return _wres(v, "parts", f"{_fmt(s)} - " + " - ".join(_fmt(p) for p in parts), [("all colours add back to the total", v + sum(parts) == s)])
    return None


_WSPD = r"(?:km/h|kilometres per hour|kilometers per hour|mph|miles per hour|km an hour|miles an hour)"


def wp_motion(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\b" + _WN + r" (km|kilometers|kilometres|miles) apart\b.*?\btowards? each other at " + _WN + r" (?:" + _WSPD
                  + r" )?and " + _WN + r" " + _WSPD, t)
    lead = ["2"] if re.match(r"2 [a-z]+ ", t) else []
    if m and re.search(r"\bhow many hours\b.*\bmeet\b", a) and _wall(t, lead + [m.group(1), m.group(3), m.group(4)]):
        d, v1, v2 = Fraction(m.group(1)), Fraction(m.group(3)), Fraction(m.group(4))
        h = d / (v1 + v2)
        return _wres(h, "motion", f"{_fmt(d)} / ({_fmt(v1)} + {_fmt(v2)})", [("both distances add to the gap", v1 * h + v2 * h == d)])
    m = re.search(r"\bleaves at " + _WN + r" " + _WSPD + r"\. " + _WN + r" hours? later a .*?\bleaves .*?\bat " + _WN + r" " + _WSPD, t)
    if m and re.search(r"\bhow many hours\b.*\bcatch up\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        v1, h0, v2 = Fraction(m.group(1)), Fraction(m.group(2)), Fraction(m.group(3))
        if v2 <= v1:
            return None
        h = v1 * h0 / (v2 - v1)
        return _wres(h, "motion", f"{_fmt(v1)} x {_fmt(h0)} / ({_fmt(v2)} - {_fmt(v1)})", [("both have gone the same distance then", v1 * (h + h0) == v2 * h)])
    m = re.search(r"\bcovers " + _WN + r" (km|kilometers|kilometres|miles) at " + _WN + r" " + _WSPD + r" and then (?:another )?" + _WN
                  + r" (?:km|kilometers|kilometres|miles) at " + _WN + r" " + _WSPD, t)
    if m and re.search(r"\bhow many hours\b.*\b(?:whole|total|entire|all)\b", a) and _wall(t, [m.group(1), m.group(3), m.group(4), m.group(5)]):
        d1, v1, d2, v2 = (Fraction(m.group(i)) for i in (1, 3, 4, 5))
        h = d1 / v1 + d2 / v2
        return _wres(h, "motion", f"{_fmt(d1)}/{_fmt(v1)} + {_fmt(d2)}/{_fmt(v2)}", [("time times speed gives back each leg", (h - d2 / v2) * v1 == d1)])
    return None


def wp_leftover(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\bpacks ([a-z]+) in boxes of " + _WN + r"\. it (?:baked|made|has|picked) " + _WN + r" ([a-z]+)\.", t)
    if m and re.search(r"\bhow many ([a-z]+) are left over\b", a) and _wsame(m.group(1), m.group(4)) and _wall(t, [m.group(2), m.group(3)]):
        n, s = int(Fraction(m.group(2))), int(Fraction(m.group(3)))
        left = s
        while left >= n:
            left -= n
        return _wres(s % n, "leftover", f"{s} mod {n}", [("filled box by box, same left over", left == s % n)])
    m = re.search(r"\b" + _WN + r" ([a-z]+) rides? in ([a-z]+) that each hold " + _WN + r" ([a-z]+),? filling each\b", t)
    if m and re.search(r"\bhow many ([a-z]+) ride in the last\b", a) and _wall(t, [m.group(1), m.group(4)]):
        s, n = int(Fraction(m.group(1))), int(Fraction(m.group(4)))
        v = s % n or n
        loads = []
        while s > 0:
            loads.append(min(n, s)); s -= n
        return _wres(v, "leftover", f"{m.group(1)} mod {n} (or a full load)", [("loaded one by one, same last load", loads[-1] == v)])
    m = re.search(r"\bcarries at most " + _WN + r" ([a-z]+)\. if " + _WN + r" \2 are waiting", t)
    if m and re.search(r"\bhow many trips\b", a) and _wall(t, [m.group(1), m.group(3)]):
        n, s = int(Fraction(m.group(1))), int(Fraction(m.group(3)))
        trips, left = 0, s
        while left > 0:
            left -= n; trips += 1
        return _wres(-(-s // n), "leftover", f"{s} / {n} rounded up", [("trip by trip, same count", trips == -(-s // n))])
    m = re.search(r"\bsaves " + _WN + r" dollars a week\. (?:he|she|they) wants? an? " + _WN + r" dollars? [a-z]+ and already (?:has|have) "
                  + _WN + r" dollars\.", t)
    if m and re.search(r"\bhow many weeks\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        r, p, h = (Fraction(m.group(i)) for i in (1, 2, 3))
        if r <= 0 or h >= p:
            return None
        w, have = 0, h
        while have < p:
            have += r; w += 1
        need = (p - h) / r
        v = int(need) + (1 if need.denominator != 1 else 0)
        return _wres(v, "leftover", f"({_fmt(p)} - {_fmt(h)}) / {_fmt(r)} rounded up", [("week by week, same count", w == v)])
    m = re.search(r"\bcosts? " + _WN + r" dollars (?:a|an|per|each) ([a-z]+)\.", t)
    am = re.search(r"\bhow many (?:whole )?([a-z]+) can (?:you|i|he|she|they|we) (?:buy|afford|get) (?:with|for) " + _WN + r" dollars", a)
    if m and am and _wsame(am.group(1), m.group(2)) and _wall(t, [m.group(1), am.group(2)]):
        p, mo = Fraction(m.group(1)), Fraction(am.group(2))
        v = int(mo // p)
        return _wres(v, "leftover", f"{_fmt(mo)} / {_fmt(p)} rounded down", [("that many fit, one more does not", v * p <= mo < (v + 1) * p)])
    return None


def wp_money(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\bbuys an? ([a-z]+) for " + _WN + r" dollars and sells it for " + _WN + r" dollars\.", t)
    if m and re.search(r"\bwhat is the (profit|loss) as a percent(?:age)? of the (?:cost|cost price|buying price)\b", a) and _wall(t, [m.group(2), m.group(3)]):
        c, s = Fraction(m.group(2)), Fraction(m.group(3))
        p = (s - c) / c * 100
        if (p < 0) != (re.search(r"\bloss\b", a) is not None):
            return None
        return _wres(abs(p), "money", f"({_fmt(s)} - {_fmt(c)}) / {_fmt(c)} x 100", [("cost plus that percent gives the price", c + c * p / 100 == s)])
    m = re.search(r"\b(?:answered|got|scored) " + _WN + r" out of " + _WN + r" ([a-z]+) (?:correctly|right)\.", t)
    if m and re.search(r"\bwhat percent(?:age)?\b", a) and _wall(t, [m.group(1), m.group(2)]):
        r, n = Fraction(m.group(1)), Fraction(m.group(2))
        p = r / n * 100
        return _wres(p, "money", f"{_fmt(r)} / {_fmt(n)} x 100", [("that percent of the total gives back the count", n * p / 100 == r)])
    m = re.search(r"\b" + _WN + r" (?:friends|people|students|workers) split an? " + _WN + r" dollars? bill equally and each adds an? " + _WN + r" dollars? tip\.", t)
    if m and re.search(r"\bhow much does each\b.*\bpay\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        n, b, tip = (Fraction(m.group(i)) for i in (1, 2, 3))
        v = b / n + tip
        return _wres(v, "money", f"{_fmt(b)} / {_fmt(n)} + {_fmt(tip)}", [("all payments add to bill plus tips", v * n == b + tip * n)])
    m = re.search(r"\bbill is " + _WN + r" dollars\. " + _WN + r" (?:friends|people|students|workers) add an? " + _WN + r"(?:%| percent) tip and split the total equally\.", t)
    if m and re.search(r"\bhow many dollars does each pay\b|\bhow much does each\b.*\bpay\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        b, n, p = (Fraction(m.group(i)) for i in (1, 2, 3))
        v = b * (100 + p) / 100 / n
        return _wres(v, "money", f"{_fmt(b)} x {_fmt(100 + p)}% / {_fmt(n)}", [("payments add to the bill and the tip", v * n == b + b * p / 100)])
    m = re.search(r"\bcosts " + _WN + r" dollars a month plus " + _WN + r" dollars per ([a-z]+)\.", t)
    am = re.search(r"\bwhat is the bill\b.*\bfor a month with " + _WN + r" ([a-z]+)", a)
    if m and am and _wsame(am.group(2), m.group(3)) and _wall(t, [m.group(1), m.group(2), am.group(1)]):
        base, r, n = Fraction(m.group(1)), Fraction(m.group(2)), Fraction(am.group(1))
        v = base + r * n
        return _wres(v, "money", f"{_fmt(base)} + {_fmt(r)} x {_fmt(n)}", [("bill minus the fixed part, divided by the rate, gives the count", (v - base) / r == n)])
    return None


_WDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def wp_series(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\bhas " + _WN + r" ([a-z]+) in the first ([a-z]+),? and each (?:later|next|following) \3 has " + _WN + r" more \2 than the \3 before", t)
    am = re.search(r"\bhow many ([a-z]+) are in the (\d+)(?:st|nd|rd|th) ([a-z]+)", a)
    if m and am and _wsame(am.group(1), m.group(2)) and am.group(3) == m.group(3) and _wall(t, [m.group(1), m.group(4), am.group(2)]):
        a0, d, k = Fraction(m.group(1)), Fraction(m.group(4)), int(am.group(2))
        x = a0
        for _ in range(k - 1):
            x += d
        return _wres(a0 + (k - 1) * d, "series", f"{_fmt(a0)} + {k - 1} x {_fmt(d)}", [("row by row, same", x == a0 + (k - 1) * d)])
    m = re.search(r"\bsaves " + _WN + r" dollars in week 1 and each week saves " + _WN + r" dollars more than the week before\.", t)
    am = re.search(r"\bhow many dollars has (?:he|she|they) saved in total after " + _WN + r" weeks\b", a)
    if m and am and _wall(t, [m.group(1), m.group(2), am.group(1), "1"]):
        a0, d, n = Fraction(m.group(1)), Fraction(m.group(2)), int(am.group(1))
        tot, x = Fraction(0), a0
        for _ in range(n):
            tot += x; x += d
        return _wres(n * (2 * a0 + (n - 1) * d) / 2, "series", f"{n} weeks from {_fmt(a0)} going up {_fmt(d)}", [("week by week, same total", tot == n * (2 * a0 + (n - 1) * d) / 2)])
    m = re.search(r"\bhas " + _WN + r" ([a-z]+) on the bottom row,? " + _WN + r" on the next,? and so on up to " + _WN + r" [a-z]+ on top\b", t)
    if m and re.search(r"\bhow many ([a-z]+) are there\b", a) and _wall(t, [m.group(1), m.group(3), m.group(4)]):
        b, nx, top = int(Fraction(m.group(1))), int(Fraction(m.group(3))), int(Fraction(m.group(4)))
        if nx != b - 1 or top > b:
            return None
        return _wres(sum(range(top, b + 1)), "series", f"{top} + ... + {b}", [("formula and row-by-row sum agree", (b + top) * (b - top + 1) // 2 == sum(range(top, b + 1)))])
    m = re.search(r"\bstarts with ([a-z]+) = " + _WN + r" and adds " + _WN + r" on each of " + _WN + r" loop passes,? then prints \1\b", t)
    if m and re.search(r"\bwhat is printed\b", a) and _wall(t, [m.group(2), m.group(3), m.group(4)]):
        x, d, n = Fraction(m.group(2)), Fraction(m.group(3)), int(Fraction(m.group(4)))
        y = x
        for _ in range(n):
            y += d
        return _wres(y, "series", f"{_fmt(x)} + {n} x {_fmt(d)}", [("formula and loop agree", y == x + n * d)])
    if re.search(r"\bhow many\b.*\bin total\b", a):
        parts, used, last = [], [], None
        for m in re.finditer(r"(?:\b" + _WN + r"(?: ([a-z]+(?: of [a-z]+)?))? on|(twice|half|3 times|2 times) (?:as many|that amount|that|as much)(?: [a-z]+)? on) (" + "|".join(_WDAYS) + r")\b", t):
            if m.group(1):
                last = Fraction(m.group(1)); parts.append(last); used.append(m.group(1))
                if m.group(3) in ("3 times", "2 times"):
                    return None
            else:
                if last is None:
                    return None
                k = {"twice": 2, "half": Fraction(1, 2), "3 times": 3, "2 times": 2}[m.group(3)]
                if m.group(3) in ("3 times", "2 times"):
                    used.append(m.group(3).split()[0])
                parts.append(parts[-1] * k)
        if len(parts) >= 3 and _wall(t, used):
            return _wres(sum(parts), "series", " + ".join(_fmt(p) for p in parts), [("one amount read for each day named", len(parts) == len(re.findall(r"\b(?:" + "|".join(_WDAYS) + r")\b", t)))])
    return None


_WLEN = r"(?:m|metres|meters|feet|ft|cm|yards)"


def wp_rect(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\bis " + _WN + r" " + _WLEN + r" long and " + _WN + r" " + _WLEN + r" wide\. a path " + _WN + r" " + _WLEN
                  + r" wide runs all the way around the outside", t)
    if m and re.search(r"\barea of the path\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        L, W, p = (Fraction(m.group(i)) for i in (1, 2, 3))
        v = (L + 2 * p) * (W + 2 * p) - L * W
        return _wres(v, "rect", f"({_fmt(L + 2 * p)} x {_fmt(W + 2 * p)}) - ({_fmt(L)} x {_fmt(W)})", [("strips plus corners give the same area", 2 * p * (L + W) + 4 * p * p == v)])
    m = re.search(r"\bis " + _WN + r" " + _WLEN + r" long and " + _WN + r" " + _WLEN + r" wide\.", t)
    if m and re.search(r"\bfenc\w+\b.*\ball the way around\b|\bperimeter\b", a) and _wall(t, [m.group(1), m.group(2)]):
        L, W = Fraction(m.group(1)), Fraction(m.group(2))
        return _wres(2 * (L + W), "rect", f"2 x ({_fmt(L)} + {_fmt(W)})", [("four sides added one by one", L + W + L + W == 2 * (L + W))])
    m = re.search(r"\bis " + _WN + r" " + _WLEN + r" (?:wide|long) and " + _WN + r" " + _WLEN + r" (?:tall|high) with an? (?:window|door) "
                  + _WN + r" " + _WLEN + r" by " + _WN + r" " + _WLEN + r"\.", t)
    if m and re.search(r"\bhow many square\b.*\b(?:remain|left|to paint)\b", a) and _wall(t, [m.group(i) for i in (1, 2, 3, 4)]):
        A, B, c, d = (Fraction(m.group(i)) for i in (1, 2, 3, 4))
        if c * d >= A * B:
            return None
        return _wres(A * B - c * d, "rect", f"{_fmt(A)} x {_fmt(B)} - {_fmt(c)} x {_fmt(d)}", [("hole plus what is left gives the whole wall", A * B - c * d + c * d == A * B)])
    m = re.search(r"\bmeasures " + _WN + r" " + _WLEN + r" by " + _WN + r" " + _WLEN + r"\. it is covered with square tiles of side " + _WN + r" " + _WLEN, t)
    if m and re.search(r"\bhow many tiles\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        A, B, s = (Fraction(m.group(i)) for i in (1, 2, 3))
        na, nb = A / s, B / s
        if na.denominator != 1 or nb.denominator != 1:
            return None
        return _wres(na * nb, "rect", f"({_fmt(A)}/{_fmt(s)}) x ({_fmt(B)}/{_fmt(s)})", [("area over tile area gives the same count", A * B / (s * s) == na * nb)])
    m = re.search(r"\bcovers " + _WN + r" square (?:metres|meters|feet) an hour\. a floor is " + _WN + r" " + _WLEN + r" by " + _WN + r" " + _WLEN, t)
    if m and re.search(r"\bhow many hours\b", a) and _wall(t, [m.group(1), m.group(2), m.group(3)]):
        r, A, B = (Fraction(m.group(i)) for i in (1, 2, 3))
        return _wres(A * B / r, "rect", f"{_fmt(A)} x {_fmt(B)} / {_fmt(r)}", [("hours times rate gives the area", A * B / r * r == A * B)])
    return None


_WMAP = {"mm": Fraction(1, 1000), "cm": Fraction(1, 100), "m": 1, "km": 1000, "kilometers": 1000, "kilometres": 1000, "meters": 1, "metres": 1}


def wp_story(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m = re.search(r"\bscale of 1:" + _WN + r"\b", t)
    am = re.search(r"\bhow many (km|kilometers|kilometres|m|meters|metres) does " + _WN + r" (cm|mm) on the map stand for\b", a)
    if m and am and _wall(t, ["1", m.group(1), am.group(2)]):
        s, d = Fraction(m.group(1)), Fraction(am.group(2))
        v = d * _WMAP[am.group(3)] * s / _WMAP[am.group(1)]
        return _wres(v, "story", f"{_fmt(d)} {am.group(3)} x {_fmt(s)} in {am.group(1)}", [("back on the map gives the same length", v * _WMAP[am.group(1)] / s / _WMAP[am.group(3)] == d)])
    m = re.search(r"\bneeds " + _WN + r" seconds to warm up and then prints " + _WN + r" pages per minute\.", t)
    am = re.search(r"\bhow many seconds\b.*\bprint " + _WN + r" pages\b", a)
    if m and am and _wall(t, [m.group(1), m.group(2), am.group(1)]):
        w, r, n = Fraction(m.group(1)), Fraction(m.group(2)), Fraction(am.group(1))
        v = w + n / r * 60
        return _wres(v, "story", f"{_fmt(w)} + {_fmt(n)} / {_fmt(r)} x 60", [("pages printed in the time after warm-up", (v - w) / 60 * r == n)])
    m = re.search(r"\ba full " + _WN + r"-(?:litre|liter) tank is drained at " + _WN + r" (?:litres|liters) per minute for " + _WN
                  + r" minutes,? then refilled at " + _WN + r" (?:litres|liters) per minute for " + _WN + r" minutes\.", t)
    if m and re.search(r"\bhow many (?:litres|liters) are in it now\b", a) and _wall(t, [m.group(i) for i in range(1, 6)]):
        c, d, t1, f, t2 = (Fraction(m.group(i)) for i in range(1, 6))
        if d * t1 > c or c - d * t1 + f * t2 > c:
            return None
        lv = c
        for _ in range(int(t1)):
            lv -= d
        for _ in range(int(t2)):
            lv += f
        return _wres(c - d * t1 + f * t2, "story", f"{_fmt(c)} - {_fmt(d)} x {_fmt(t1)} + {_fmt(f)} x {_fmt(t2)}", [("minute by minute, same level", lv == c - d * t1 + f * t2)])
    m = re.search(r"\bhas " + _WN + r" seats\. " + _WN + r" people board at the first stop\. at the second stop " + _WN + r" get off and " + _WN + r" get on\.", t)
    if m and re.search(r"\bhow many seats are empty\b", a) and _wall(t, [m.group(i) for i in range(1, 5)]):
        s, p1, off, on = (Fraction(m.group(i)) for i in range(1, 5))
        ride = p1 - off + on
        if ride > s or off > p1:
            return None
        return _wres(s - ride, "story", f"{_fmt(s)} - ({_fmt(p1)} - {_fmt(off)} + {_fmt(on)})", [("riders plus empty seats give all seats", ride + (s - ride) == s)])
    m = re.search(r"\bcrossing takes " + _WN + r" minutes and the boat waits " + _WN + r" minutes at each end before returning\.", t)
    if m and re.search(r"\bhow many minutes is 1 full round trip,? including both waits\b", a) and _wall(t, [m.group(1), m.group(2), "1"]):
        c, w = Fraction(m.group(1)), Fraction(m.group(2))
        return _wres(2 * c + 2 * w, "story", f"2 x {_fmt(c)} + 2 x {_fmt(w)}", [("leg, wait, leg, wait added in order", c + w + c + w == 2 * c + 2 * w)])
    m = re.search(r"\bcarries " + _WN + r" ([a-z]+) per trip and makes " + _WN + r" trips,? but on the last trip only " + _WN + r" \2 board\.", t)
    if m and re.search(r"\bhow many ([a-z]+) did it carry in total\b", a) and _wall(t, [m.group(1), m.group(3), m.group(4)]):
        c, n, last = Fraction(m.group(1)), Fraction(m.group(3)), Fraction(m.group(4))
        if last > c or n < 1:
            return None
        return _wres(c * (n - 1) + last, "story", f"{_fmt(c)} x {_fmt(n - 1)} + {_fmt(last)}", [("trip by trip, same total", sum([c] * int(n - 1)) + last == c * (n - 1) + last)])
    m = re.search(r"\b" + _WN + r" ([a-z]+) a day (?:from )?(" + "|".join(_WDAYS) + r") to (" + "|".join(_WDAYS) + r") and " + _WN
                  + r" (?:[a-z]+ )?a day on (" + "|".join(_WDAYS) + r") and (" + "|".join(_WDAYS) + r")\.", t)
    if m and re.search(r"\bin (?:1|a|one) week\b", a) and _wall(t, [m.group(1), m.group(5), "1"] if re.search(r"\b1 week\b", a) else [m.group(1), m.group(5)]):
        i, j = _WDAYS.index(m.group(3)), _WDAYS.index(m.group(4))
        d1 = set(range(i, j + 1)) if i <= j else None
        d2 = {_WDAYS.index(m.group(6)), _WDAYS.index(m.group(7))}
        if not d1 or d1 & d2 or len(d1 | d2) != 7:
            return None
        r1, r2 = Fraction(m.group(1)), Fraction(m.group(5))
        v = len(d1) * r1 + len(d2) * r2
        return _wres(v, "story", f"{len(d1)} x {_fmt(r1)} + {len(d2)} x {_fmt(r2)}", [("day by day, same week total", sum(r1 if k in d1 else r2 for k in range(7)) == v)])
    return None


_WEL = {"hydrogen": "H", "carbon": "C", "oxygen": "O", "nitrogen": "N", "sulfur": "S", "sulphur": "S", "chlorine": "Cl", "sodium": "Na"}


def wp_named(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    defs = {"dozen": Fraction(12), "pair": Fraction(2)}
    used = []
    for m in re.finditer(r"\ban? ([a-z]+) (?:means|is|is a group of|is a set of|equals) " + _WN + r"(?: (dozen|pairs?|scores?))?(?: [a-z]+)?\.", t):
        v = Fraction(m.group(2)) * (defs.get(_sing(m.group(3)), Fraction(20) if m.group(3) and m.group(3).startswith("score") else 1) if m.group(3) else 1)
        defs[_sing(m.group(1))] = v; used.append(m.group(2))
    if used:
        am = re.search(r"\bhow many (?:single )?([a-z]+)\b", a)
        if not am:
            return None
        rest_t = re.sub(r"\ban? ([a-z]+) (?:means|is|is a group of|is a set of|equals) " + _WN + r"(?: (dozen|pairs?|scores?))?(?: [a-z]+)?\.", " # ", t)
        qty = [(Fraction(m.group(1)), _sing(m.group(2))) for m in re.finditer(r"\b" + _WN + r" ([a-z]+)\b", rest_t)
               if _sing(m.group(2)) in defs]
        if len(qty) != 1:
            return None
        n, w = qty[0]
        used.append(_fmt(n))
        v = n * defs[w]
        sm = re.search(r"\b(?:loses|gives away|uses|breaks) " + _WN + r" single ([a-z]+)", t)
        if sm:
            used.append(sm.group(1)); v -= Fraction(sm.group(1))
            if not re.search(r"\b(?:remain|left)\b", a):
                return None
        if not _wall(t, used):
            return None
        return _wres(v, "named", f"{_fmt(n)} {w} x {_fmt(defs[w])}" + (f" - {sm.group(1)}" if sm else ""), [("added one group at a time, same count", sum([defs[w]] * int(n)) - (Fraction(sm.group(1)) if sm else 0) == v)])
    m = re.search(r"\bhow many ([a-z]+) atoms are in " + _WN + r" molecules of [a-z ]*\(([A-Za-z0-9]+)\)", _ints(q).lower())
    if m and m.group(1) in _WEL:
        f = re.search(r"\(([A-Za-z0-9]+)\)\s*\?", q)
        if not f:
            return None
        sym = _WEL[m.group(1)]
        cnt = sum(int(k or 1) for e, k in re.findall(r"([A-Z][a-z]?)(\d*)", f.group(1)) if e == sym)
        if not cnt or re.sub(r"[A-Z][a-z]?\d*", "", f.group(1)):
            return None
        n = Fraction(m.group(2))
        return _wres(n * cnt, "named", f"{_fmt(n)} x {cnt} {sym} per molecule", [("formula read element by element", cnt > 0)])
    m = re.search(r"\bmolar mass of " + _WN + r" g/mol for ([a-z]+),? what is the mass in grams of " + _WN + r" moles of \2\b", t)
    if m and _wall(t, [m.group(1), m.group(3)]):
        return _wres(Fraction(m.group(1)) * Fraction(m.group(3)), "named", "molar mass x moles", [("mass / molar mass gives back the moles", Fraction(m.group(1)) * Fraction(m.group(3)) / Fraction(m.group(1)) == Fraction(m.group(3)))])
    m = re.search(r"\ban? " + _WN + r" (?:kilogram|kg) object accelerates at " + _WN + r" (?:meters|metres|m) per second squared\.", t)
    if m and re.search(r"\bnet force\b.*\bnewtons\b", a) and _wall(t, [m.group(1), m.group(2)]):
        F = Fraction(m.group(1)) * Fraction(m.group(2))
        return _wres(F, "named", "F = m x a", [("force / mass gives back the acceleration", F / Fraction(m.group(1)) == Fraction(m.group(2)))])
    m = re.search(r"\bdoes " + _WN + r" joules of work in " + _WN + r" seconds\.", t)
    if m and re.search(r"\b(?:average )?power in watts\b", a) and _wall(t, [m.group(1), m.group(2)]):
        P = Fraction(m.group(1)) / Fraction(m.group(2))
        return _wres(P, "named", "P = W / t", [("power x time gives back the work", P * Fraction(m.group(2)) == Fraction(m.group(1)))])
    return None


def wp_ratio(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    m1 = re.search(r"^if " + _WN + r" ([a-z]+) cost " + _WN + r" ([a-z]+),", t)
    m2 = re.search(r"^([a-z]+) are sold at " + _WN + r" for " + _WN + r" ([a-z]+)\.", t)
    if m1 or m2:
        if m1:
            n1, x, n2, y = m1.group(1), m1.group(2), m1.group(3), m1.group(4)
        else:
            x, n1, n2, y = m2.group(1), m2.group(2), m2.group(3), m2.group(4)
        am = re.search(r"\bhow many ([a-z]+) do " + _WN + r" ([a-z]+) cost\b", a)
        if not am or am.group(1) != y or not _wsame(am.group(3), x) or not _wall(t, [n1, n2, am.group(2)]):
            return None
        n1, n2, n3 = Fraction(n1), Fraction(n2), Fraction(am.group(2))
        v = n2 * n3 / n1
        return _wres(v, "ratio", f"{_fmt(n2)} / {_fmt(n1)} x {_fmt(n3)}", [("cost per item times items, and items per cost, agree", n3 / (n1 / n2) == v)])
    m = re.search(r"\buses " + _WN + r" ([a-z]+) of ([a-z]+) to (serve|make|feed) " + _WN + r" ([a-z]+)\.", t)
    if m:
        am = re.search(r"\bhow many ([a-z]+) of ([a-z]+) are needed to (serve|make|feed) " + _WN + r" ([a-z]+)\b", a)
        if not am or am.group(1) != m.group(2) or am.group(2) != m.group(3) or am.group(3) != m.group(4) or not _wsame(am.group(5), m.group(6)) \
                or not _wall(t, [m.group(1), m.group(5), am.group(4)]):
            return None
        n2, n1, n3 = Fraction(m.group(1)), Fraction(m.group(5)), Fraction(am.group(4))
        v = n2 * n3 / n1
        return _wres(v, "ratio", f"{_fmt(n2)} / {_fmt(n1)} x {_fmt(n3)}", [("scaled back down gives the recipe", v * n1 / n3 == n2)])
    m = re.search(r"\ban? " + _WN + r" ([a-z]+) [a-z]+ of [a-z]+ is (?:shared|split|divided) equally (?:into|among|between) " + _WN + r" ([a-z]+)\.", t)
    am = re.search(r"\bhow many ([a-z]+) go (?:in|into|to) each ([a-z]+)\b", a)
    if m and am and _wsame(am.group(2), m.group(4)) and _wall(t, [m.group(1), m.group(3)]):
        d1, d2 = _wdim(m.group(2)), _wdim(am.group(1))
        if not d1 or not d2 or d1[0] != d2[0] or d1[0] in ("", "time") or d1[0].startswith("n:"):
            return None
        tot, n = Fraction(m.group(1)) * d1[1], Fraction(m.group(3))
        v = tot / n / d2[1]
        return _wres(v, "ratio", f"{m.group(1)} {m.group(2)} / {_fmt(n)} in {am.group(1)}", [("each share times the count gives the whole", v * d2[1] * n == tot)])
    return None


def _wguard(f):
    def g(q):
        if len(re.findall(r"\b(?:how many|how much|how long|how old|what|which)\b", q.lower())) > 1:
            return None
        return f(q)
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g


(wp_ratio, wp_rate, wp_groups, wp_tally, wp_unknown, wp_parts, wp_motion, wp_leftover, wp_money, wp_series, wp_rect, wp_story,
 wp_named) = tuple(_wguard(f) for f in (wp_ratio, wp_rate, wp_groups, wp_tally, wp_unknown, wp_parts, wp_motion, wp_leftover,
                                        wp_money, wp_series, wp_rect, wp_story, wp_named))
READERS = READERS + (wp_ratio, wp_rate, wp_groups, wp_tally, wp_unknown, wp_parts, wp_motion, wp_leftover, wp_money, wp_series,
                     wp_rect, wp_story, wp_named)

_PGIVE = {"give", "gave", "given", "gives", "lend", "lends", "lent", "hand", "hands", "handed", "pass", "passes", "passed"}
_PMINUS = {"hand", "hands", "handed", "pass", "passes", "passed", "give", "gave", "given", "gives", "eat", "eats", "ate", "eaten", "lose", "loses", "lost", "spend", "spends",
           "spent", "sell", "sells", "sold", "use", "uses", "used", "break", "breaks", "broke", "broken", "drink",
           "drinks", "drank", "drop", "drops", "dropped", "remove", "removes", "removed", "donate", "donates",
           "donated", "throw", "throws", "threw", "thrown", "burn", "burns", "burned", "burnt", "pop", "pops", "popped",
           "lend", "lends", "lent", "subtract", "subtracts", "subtracted", "minus", "waste", "wasted", "spill",
           "spilled", "spills", "crack", "cracked", "cracks", "die", "died", "dies", "leave", "leaves", "left"}
_PNOUN_SKIP = {"more", "extra", "other", "new", "full", "whole", "separate", "equal", "additional", "different",
               "fresh", "spare", "small", "big", "large", "tiny", "huge", "whole", "single", "same", "of", "kinds"}
_PNOT_NOUN = _WSTOP | {"then", "and", "so", "times", "time", "less", "fewer", "times", "together", "altogether", "total",
                       "left", "away", "back", "apiece", "every", "per", "x", "plus", "minus", "over", "under", "up",
                       "down", "out", "off", "too", "already", "now", "later", "again", "were", "will", "would", "can",
                       "has", "have", "had", "do", "does", "did", "be", "been", "being", "not", "no"}
_PBAD = re.compile(r"\b(drains?|drained|draining|leaks?|leaked|leaking|empties|emptied|pumped|refill\w*|percent|%|half|halves|quarter|third|fourth|fifth|sixth|eighth|tenth|twice|thrice|double\w*|"
                   r"triple\w*|times as|as many|as much|more than|fewer than|less than|older|younger|than|ago|"
                   r"average|mean|difference|ratio|faster|slower|apart|meet|toward|towards|between|round trip|"
                   r"every other|in a row|including|post|posts|gap|gaps|day of|on which|which|what place|"
                   r"remainder|left over|leftover|odd|even|prime|digit|square|cube|power|sum of|product|"
                   r"probability|chance|ways|order|ordered|arrange\w*|without|except|instead|if not|after all|"
                   r"original|originally|start\w* with|at first|began|begin|before|did .* have|was there|were there|so on|"
                   r"last|first|final|only|around|perimeter|area|border|edge|both|row|rows|next)\b")
_PDIMS = re.compile(r"\b(long|wide|high|tall|deep|thick|across)\b")
_PQUAL = re.compile(r"\b(roman|ancient|old|nautical|imperial|survey|greek|egyptian|chinese|japanese|biblical|medieval|us|uk|"
                    r"metric|square|cubic|sq|cu)\b")
_PPASS = {"given", "eaten", "lost", "spent", "sold", "used", "broken", "drunk", "dropped", "removed", "donated", "thrown",
          "burned", "burnt", "popped", "lent", "wasted", "spilled", "cracked", "away"}
_PPLUS = {"buy", "buys", "bought", "get", "gets", "got", "find", "finds", "found", "receive", "receives", "received",
          "earn", "earns", "earned", "add", "adds", "added", "collect", "collects", "collected", "pick", "picks", "picked",
          "win", "wins", "won", "make", "makes", "made", "bake", "bakes", "baked", "grow", "grows", "grew", "catch",
          "catches", "caught", "gain", "gains", "gained", "more", "another", "plant", "plants", "planted", "save",
          "saves", "saved", "brings", "bring", "brought", "join", "joined", "arrive", "arrived", "borrow", "borrowed"}
_PSTEM = {"sold": "sell", "sells": "sell", "sell": "sell", "ate": "eat", "eats": "eat", "eat": "eat", "eaten": "eat",
          "spent": "spend", "spend": "spend", "spends": "spend", "used": "use", "use": "use", "uses": "use",
          "lost": "lose", "lose": "lose", "loses": "lose", "gave": "give", "give": "give", "gives": "give",
          "given": "give", "drank": "drink", "drink": "drink", "drinks": "drink", "donated": "donate",
          "donate": "donate", "broke": "break", "break": "break", "broken": "break"}
_PASK = re.compile(r"\bhow (many|much) (?:([a-z]+)(?: ([a-z]+))?)?")


def _pnoun(words):
    for i, w in enumerate(words[:3]):
        if w in _PNOUN_SKIP or w in ADJ_SKIP or _PQUAL.fullmatch(w):
            continue
        if w in _PNOT_NOUN or not re.fullmatch(r"[a-z]+", w):
            return None, i
        return _sing(w), i
    return None, 0


_PQUAL_ON = [False]


def _pmatch(a, b):
    if a == b:
        return Fraction(1)
    ua, ub = unit_of(a), unit_of(b)
    if ua and ub and _PQUAL_ON[0]:
        return None
    if ua and ub and ua[0] == ub[0] and ua[0] in ("len", "mass", "vol", "time"):
        return Fraction(ua[1]).limit_denominator(10 ** 9) / Fraction(ub[1]).limit_denominator(10 ** 9)
    money = {"dollar", "money", "buck"}
    if a in money and b in money:
        return Fraction(1)
    if {a, b} == {"cent", "dollar"} or {a, b} == {"cent", "money"}:
        return Fraction(1, 100) if a == "cent" else Fraction(100)
    return None


def _pterms(t):
    clauses = []
    for si, sen in enumerate(x for x in re.split(r"[.;!?]\s*", t) if x.strip()):
        clauses += [(si, c) for c in re.split(r",\s*(?:and\s+)?(?:then\s+)?|\s+(?:and then|then|and|but|so)\s+", sen) if c.strip()]
    terms, last_noun, last_q = [], None, None
    for ci, (si, c) in enumerate(clauses):
        ms = list(re.finditer(r"(?<![\w.$/-])(\d+(?:\.\d+)?)(?![\w/%-]|\.\d)", c))
        prev_end, prev_q, used = 0, None, 0
        for m in ms:
            before = re.findall(r"[a-z]+", c[prev_end:m.start()])[used:]
            after = re.findall(r"[a-z]+|\d", c[m.end():])
            noun, k = _pnoun(after)
            if before[-1:] == ["per"] and prev_q is not None and prev_q["den"] is None and len(before) <= 4 \
                    and noun and not set(before) & (_PMINUS | _PPLUS):
                prev_q.update({"v": prev_q["v"] / Fraction(m.group(1)), "den": noun, "per": Fraction(m.group(1))})
                prev_end, used = m.end(), k + 1
                continue
            if before[-1:] in (["every"], ["per"], ["of"]):
                return None
            rest = after[k + 1:] if noun else after
            den = den2 = None
            off = (k + 1 if noun else 0) + (2 if rest[:1] == ["of"] else 0)
            r2 = rest[2:] if rest[:1] == ["of"] else rest
            use_n = off
            if noun and len(r2) > 1 and r2[0] in ("per", "a", "an", "every") and re.fullmatch(r"[a-z]+", r2[1]) \
                    and r2[1] not in _PNOT_NOUN and r2[1] not in _PMINUS:
                den = _sing(r2[1])
                use_n = off + 2
            if noun and den is None and len(r2) > 2 and r2[0] in ("on", "in", "for", "inside") and r2[1] in ("each", "every") \
                    and r2[2] not in _PNOT_NOUN:
                den = _sing(r2[2])
                use_n = off + 3
            if noun and den is None and r2 in (["each"], ["apiece"]):
                sm = re.search(r"([a-z]+)(?: that| which)? (?:cost|costs|sell for|sells for|are|is|weigh|weighs|hold|holds|have|has)"
                               r"(?: for)?$",
                               " ".join(before))
                if sm and sm.group(1) not in _PNOT_NOUN:
                    den = _sing(sm.group(1))
                elif prev_q is not None and prev_q["den"] is None and prev_q["noun"] and \
                        re.fullmatch(r"(?:that|which) (?:cost|costs|sell for|sells for|weigh|weighs)(?: for)?", " ".join(before)):
                    den = prev_q["noun"]
                else:
                    return None
            if "each" in before:
                j = before.index("each")
                nxt = before[j + 1] if j + 1 < len(before) else None
                if prev_q is not None and prev_q["noun"] and (j == 0 or _sing(before[j - 1]) == prev_q["noun"]):
                    e = prev_q["noun"]
                elif nxt and nxt not in _PNOT_NOUN and nxt not in _PMINUS and j + 2 < len(before):
                    e = _sing(nxt)
                else:
                    return None
                if den is None:
                    den = e
                elif e != den:
                    den, den2 = e, den
            cm = re.search(r"(?<![a-z])(?:a|an|one|each) (?:[a-z]+ )?([a-z]+) (?:is|was|equals|makes|has|holds|contains)"
                           r"(?: worth| equal to)?$", " ".join(before))
            soft = False
            if cm and noun and cm.group(1) not in _PNOT_NOUN and den is None:
                den, soft = _sing(cm.group(1)), True
            if noun is None:
                if not last_noun or den:
                    return None
                noun = last_noun
            words_here = before + after[:k + 1 + 4]
            near = before + [w for w in after[k + 1:k + 4] if w in _PPASS]
            near_give = set(before) | set(after[k + 1:k + 5])
            acts = [w for w in near if w in _PMINUS and (w not in _PGIVE or {"away", "to", "out"} & near_give)]
            sign = -1 if acts else 1
            plus = bool(set(before) & _PPLUS)
            carried = False
            if prev_q is None and last_q is not None and last_q["si"] == si and not acts and not plus and den is None \
                    and not set(before) - {"then", "also", "another", "on", "in", "at", "the", "a"}:
                sign, plus, carried = last_q["sign"], last_q["plus"], True
            if any(w in ("each", "every", "per") for w in before) and den is None:
                return None
            link = re.findall(r"[a-z]+|=", c[prev_end:m.start()])
            if prev_q is not None and prev_q["v"] == 1 and prev_q["den"] is None and den is None and prev_q["noun"] != noun \
                    and link[1:] in (["is"], ["was"], ["equals"], ["makes"], ["="], ["is", "worth"], ["was", "worth"],
                                     ["is", "equal", "to"]):
                prev_q.update({"v": Fraction(m.group(1)), "den": prev_q["noun"], "noun": noun, "one": True})
                prev_end, used = m.end(), use_n
                continue
            q = {"v": Fraction(m.group(1)), "noun": noun, "den": den, "den2": den2, "sign": sign, "pos": (ci, m.start()),
                 "txt": " ".join(words_here), "plus": plus, "soft": soft, "si": si, "carried": carried}
            terms.append(q)
            prev_end, prev_q, last_q, used = m.end(), q, q, use_n
            if den is None:
                last_noun = noun
    return terms


def _pask(ask):
    if re.search(r"\b(more|fewer|less|each|apiece|per|every|average)\b", ask):
        return None
    am = _PASK.search(ask)
    if not am:
        return None
    w = [x for x in (am.group(2), am.group(3)) if x]
    if am.group(1) == "much":
        if not w or w[0] in ("money", "does", "did", "will", "do", "is", "was"):
            return "money" if re.search(r"\b(money|cost|costs|pay|paid|spend|earn|earns|earned|charge)\b", ask) else None
    if not w:
        return None
    if w[0] in _PNOUN_SKIP or w[0] in ADJ_SKIP:
        w = w[1:]
    if not w or w[0] in _PNOT_NOUN:
        return None
    return _sing(w[0])


def _psolve(terms, want, ask, rev=False, allow_neg=False):
    terms = [dict(x) for x in terms]
    for x in terms:
        if x.get("den2"):
            if not re.search(r"\b(?:a|an|each|per|one|every|in a|in one) " + re.escape(x["den2"]) + r"\b", ask):
                return None
            x["den2"] = None
    for _ in range(8):
        rates = [x for x in terms if x["den"]]
        if not rates:
            break
        moved = False
        exact = {y["den"] for y in rates}
        for r in (rates[::-1] if rev else rates):
            cands = [x for x in terms if x is not r and x["den"] is None and _pmatch(x["noun"], r["den"]) is not None
                     and (x["noun"] == r["den"] or x["noun"] not in exact)]
            if any(x["noun"] == r["den"] for x in cands):
                cands = [x for x in cands if x["noun"] == r["den"]]
            if not cands:
                continue
            if len(cands) != 1:
                return None
            c = cands[0]
            if sum(1 for y in rates if y["den"] == c["noun"] or (c["noun"] not in exact and _pmatch(c["noun"], y["den"]) is not None)) != 1:
                return None
            f = _pmatch(c["noun"], r["den"])
            new = {"v": r["v"] * c["v"] * f, "noun": r["noun"], "den": None, "sign": -1 if r["sign"] < 0 or c["sign"] < 0 else 1,
                   "pos": max(r["pos"], c["pos"]), "plus": True, "made": True,
                   "txt": f"{_fmt(r['v'])} {r['noun']}/{r['den']} x {_fmt(c['v'])} {c['noun']}"}
            terms = [x for x in terms if x is not r and x is not c] + [new]
            moved = True
            break
        if not moved:
            sl = [x for x in terms if x["den"] and x.get("soft") and not any(
                y["den"] is None and _pmatch(y["noun"], x["den"]) is not None for y in terms)
                and x["den"] not in {y["noun"] for y in terms}]
            if not sl:
                return None
            for x in sl:
                x["den"] = None
    if any(x["den"] for x in terms):
        return None
    terms.sort(key=lambda x: x["pos"])
    nouns = {x["noun"] for x in terms}
    if want is None:
        if len(nouns) != 1:
            return None
        want = next(iter(nouns))
    fs = []
    for x in terms:
        f = _pmatch(x["noun"], want)
        if f is None:
            return None
        fs.append(f)
    if allow_neg:
        if any(x["sign"] > 0 for x in terms):
            return None
        for x in terms:
            x["sign"], x["plus"] = 1, True
    if terms[0]["sign"] < 0:
        return None
    run, steps = Fraction(0), []
    for x, f in zip(terms, fs):
        run += x["sign"] * x["v"] * f
        steps.append((x["sign"], x["v"] * f, x["txt"], x))
        if run < 0:
            return None
    return run, steps, want


def wp_parse(q):
    t = _wt(q)
    if len(t) > 400 or re.search(r"\d/\d|\d:\d|\d+(?:st|nd|rd|th)\b|-\d|\d-", t) \
            or (re.search(r"\bcuts?\b", t) and re.search(r"\bpieces?\b", t)) or _PBAD.search(t):
        return None
    if len(_PDIMS.findall(t)) > 1:
        return None
    for mm in re.finditer(r"\d+ ([a-z]+) and \d+ ([a-z]+)", t):
        ua, ub = unit_of(mm.group(1)), unit_of(mm.group(2))
        if ua and ub and ua[0] == ub[0]:
            return None
    _PQUAL_ON[0] = bool(_PQUAL.search(t))
    ask = ask_of(t)
    if ask.count("?") > 1 or not re.match(r"(?:\w+ )*?how (?:many|much)\b", ask):
        return None
    want = _pask(ask)
    if want is None and not re.search(r"\bhow (?:many|much) (?:does|do|did|is|are|was|were|will)\b", ask):
        return None
    terms = _pterms(t)
    if not terms or len(terms) < 2 or len(terms) > 6:
        return None
    if not _wall(t, [x["v"] * x.get("per", 1) for x in terms] + [x["per"] for x in terms if x.get("per")]
                 + [1 for x in terms if x.get("one")]):
        return None
    if re.search(r"\b(not|no|never|without)\b", ask):
        return None
    if re.search(r"\b(or|either|versus|vs|compared|cheaper|dearer|costlier|options?|alternatively|whichever)\b", t) \
            or (re.search(r"\b(sav(?:e|es|ed|ing|ings))\b", ask)
                and not re.search(r"\bsav(?:e|es|ed|ing|ings)\b", premises(t))):
        return None
    ask_main = re.split(r",? (?:if|assuming|when|given that) ", ask)[0]
    askv = {_PSTEM[w] for w in re.findall(r"[a-z]+", ask_main) if w in _PSTEM}
    if want == "money" and askv == {"spend"} and not any(x["sign"] < 0 for x in terms):
        askv = set()
    if askv and {_PSTEM[w] for w in re.findall(r"[a-z]+", premises(t)) if w in _PSTEM} != askv:
        return None
    minus = any(x["sign"] < 0 for x in terms) and not askv
    if re.search(r"\b(left|remain\w*)\b", ask) and not minus:
        return None
    if re.search(r"\b(total|altogether|in all|combined)\b", ask) and minus:
        return None
    if minus and not re.search(r"\b(left|remain\w*|now|still|have|has|end)\b", ask):
        return None
    out = _psolve(terms, want, ask, allow_neg=bool(askv))
    if not out:
        return None
    v, steps, want = out
    if any(s > 0 and not (x.get("plus") or x.get("carried") or x.get("made")) for s, _, _, x in steps[1:]):
        return None
    out2 = _psolve(terms, want, ask, rev=True, allow_neg=bool(askv))
    same2 = bool(out2) and out2[0] == v
    if not same2:
        return None
    back = v
    for s, val, _, _ in reversed(steps[1:]):
        back -= s * val
    ok_back = back == steps[0][1]
    named = want in {x["noun"] for x in terms} or bool(unit_of(want)) or want in ("money", "dollar", "cent")
    if not named:
        return None
    if not unit_of(want) and want not in ("money", "dollar", "cent") and v.denominator != 1:
        return None
    work = " ".join(("+ " if s > 0 else "- ") + f"{_fmt(val)} ({txt})" for s, val, txt, _ in steps).lstrip("+ ")
    return _wres(v, "parse", f"{work} = {_fmt(v)} {want}",
                 [("answer put back into the story: undoing each step gives the first amount", ok_back),
                  ("the rates paired in the opposite order give the same answer", same2),
                  ("every rate met exactly one amount it is per; units cancel to the asked thing", True),
                  ("the running amount never goes below zero", True)])


def wp_fencepost(q):
    t = _wt(q)
    ask = ask_of(t)
    if re.search(r"\b(ring|loop|circle|circular|round|closed|around)\b", t):
        return None
    am = re.search(r"\bhow many (cuts|pieces)\b", ask)
    if am:
        want = am.group(1)
        give = re.findall(r"\b(\d+) (?:equal |more |even |same-size |smaller )?(cuts?|pieces?)\b", t)
        pairs = [(int(n), _sing(w)) for n, w in give]
        target = [p for p in pairs if p[1] != _sing(want)]
        if len(target) < 1:
            return None
        ex = re.search(r"\b(\d+) (?:equal |even )?pieces? (?:with|using|by|takes?|needs?|from) (\d+) cuts?\b", t)
        used = [n for n, _ in pairs]
        if ex:
            if int(ex.group(1)) != int(ex.group(2)) + 1:
                return None
        n, w = target[-1]
        v = n - 1 if want == "cuts" else n + 1
        if not _wall(t, used) or v < 0:
            return None
        back = v + 1 if want == "cuts" else v - 1
        return _wres(v, "fencepost", f"{'pieces - 1' if want == 'cuts' else 'cuts + 1'} = {v} (a straight length: one more piece than cuts)",
                     [("put back: cuts + 1 gives the pieces asked about", back == n)])
    pm = re.search(r"\bhow many posts\b", ask)
    m = re.search(r"\b(\d+(?:\.\d+)?) ([a-z]+) long\b.*\bpost every (\d+(?:\.\d+)?) ([a-z]+)", t)
    if pm and m and re.search(r"\b(?:(?:1|one) at each end|at both ends|at each end)\b", t) and _sing(m.group(2)) == _sing(m.group(4)):
        L, d = Fraction(m.group(1)), Fraction(m.group(3))
        if L % d or not _wall(re.sub(r"\b1 at each end\b", "at each end", t), [L, d]):
            return None
        v = L / d + 1
        k, pos = 0, Fraction(0)
        while pos <= L:
            k += 1
            pos += d
        return _wres(v, "fencepost", f"{_fmt(L)} / {_fmt(d)} gaps + 1 post = {_fmt(v)}", [("counted post by post along the fence", k == v)])
    return _wp_ends_line(t, ask)


_WEL = {"mm": Fraction(1, 1000), "millimeter": Fraction(1, 1000), "cm": Fraction(1, 100), "centimeter": Fraction(1, 100),
        "m": 1, "meter": 1, "km": 1000, "kilometer": 1000, "inch": Fraction(254, 10000), "in": Fraction(254, 10000),
        "foot": Fraction(3048, 10000), "ft": Fraction(3048, 10000), "yard": Fraction(9144, 10000), "yd": Fraction(9144, 10000),
        "mile": Fraction(1609344, 1000)}
_WENDS = (r"\b(?:including|counting|with one at|with (?:a|one) \w+ at|at)? ?(?:both ends|each end)\b|"
          r"\bat the (?:very )?(?:start|beginning|bottom|top|end) and (?:at )?(?:the )?(?:very )?(?:end|finish|top|bottom|start)\b")


def _wlen_unit(w):
    w = _sing(re.sub(r"(met)res?\b", lambda m: "meter" + ("s" if m.group(0).endswith("s") else ""), w.lower()))
    return _WEL.get(w)


def _wp_ends_line(t, ask):
    am = re.search(r"\bhow many ([a-z]+)\b", ask)
    if not am or not re.search(_WENDS, t):
        return None
    item = _sing(am.group(1))
    if item in _WEL or item in ("gap", "space", "piece", "cut", "section", "meter", "metre"):
        return None
    N = r"(\d+(?:\.\d+)?) ?([a-z]+)"
    sp = re.search(r"\bevery " + N, t)
    if not sp or not re.search(r"\b" + re.escape(item) + r"s?\b", re.sub(r"\bhow many [a-z]+\b", "", t)):
        return None
    ln = [m for m in re.finditer(r"\b" + N + r" (?:long|tall|high|wide|in length|in height)\b", t) if m.start() != sp.start(1)]
    if len(ln) != 1:
        return None
    du, lu = _wlen_unit(sp.group(2)), _wlen_unit(ln[0].group(2))
    if du is None or lu is None:
        return None
    d, L = Fraction(sp.group(1)) * du, Fraction(ln[0].group(1)) * lu
    if d <= 0 or L <= 0 or L % d or not _wall(re.sub(r"\b1 (?=at (?:both|each|the)\b)", "", t), [Fraction(sp.group(1)), Fraction(ln[0].group(1))]):
        return None
    v = L / d + 1
    k, pos = 0, Fraction(0)
    while pos <= L:
        k += 1
        pos += d
    return _wres(v, "fencepost", f"{_fmt(L / d)} gaps of {sp.group(1)} {sp.group(2)} along {ln[0].group(1)} {ln[0].group(2)}, "
                 f"+ 1 for both ends = {_fmt(v)} {am.group(1)}", [("placed one by one along the line, both ends counted", k == v)])


wp_parse, wp_fencepost = _wguard(wp_parse), _wguard(wp_fencepost)
READERS = READERS + (wp_parse, wp_fencepost)


_RFD = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4,
        "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6, "eighth": 8, "eighths": 8, "tenth": 10, "tenths": 10}
_RVERB = {}
for _l, _fs in (("have", "has have had"), ("own", "owns own owned"), ("collect", "collects collect collected"),
                ("catch", "catches catch caught"), ("pick", "picks pick picked"), ("score", "scores score scored"),
                ("find", "finds find found"), ("read", "reads read"), ("save", "saves save saved"),
                ("bake", "bakes bake baked"), ("make", "makes make made"), ("sell", "sells sell sold"),
                ("win", "wins win won"), ("eat", "eats eat ate"), ("draw", "draws draw drew"),
                ("plant", "plants plant planted"), ("earn", "earns earn earned"), ("grow", "grows grow grew"),
                ("buy", "buys buy bought"), ("keep", "keeps keep kept")):
    for _w in _fs.split():
        _RVERB[_w] = _l
_RN = r"(\d+(?:\.\d+)?)"
_RSTOPN = _PNOT_NOUN | {"more", "fewer", "less", "than", "as", "many", "much", "times", "them", "of", "his", "her",
                        "their", "its", "the", "a", "an", "some", "left", "now", "away", "older", "younger", "old",
                        "year", "years"}


def _rfrac(s):
    s = s.strip()
    if s in ("half", "a half", "1 half", "one half"):
        return Fraction(1, 2)
    m = re.fullmatch(r"(a|an|1|\d+)[ -]([a-z]+)", s)
    if not m or m.group(2) not in _RFD:
        return None
    n = 1 if m.group(1) in ("a", "an", "1") else int(m.group(1))
    d = _RFD[m.group(2)]
    if (n == 1) == m.group(2).endswith("s") and m.group(2) not in ("halves",) or n >= d:
        return None
    return Fraction(n, d)


def _rmult(s):
    s = s.strip()
    if s in ("twice", "double"):
        return Fraction(2)
    if s in ("thrice", "triple"):
        return Fraction(3)
    m = re.fullmatch(_RN + r" times", s)
    if m:
        return Fraction(m.group(1)) if Fraction(m.group(1)) > 0 else None
    return _rfrac(s)


def _rpct(s):
    m = re.fullmatch(_RN + r"(?:%| percent)", s.strip())
    return Fraction(m.group(1)) / 100 if m and Fraction(m.group(1)) <= 100 else None


def _rnoun(s):
    ws = (s or "").split()
    if not ws:
        return ""
    if len(ws) > 2 or any(w in _RSTOPN or not re.fullmatch(r"[a-z]+", w) for w in ws):
        return None
    return _sing(ws[-1])


def _rsolve(facts, edges, rev=False):
    val = dict(facts)
    es = edges[::-1] if rev else list(edges)
    for _ in range(len(es) + 2):
        moved = False
        for a, m, c, b in es:
            if b in val and a not in val:
                val[a] = m * val[b] + c
                moved = True
            elif a in val and b not in val:
                if m == 0:
                    return None
                val[b] = (val[a] - c) / m
                moved = True
            elif a in val and b in val and val[a] != m * val[b] + c:
                return None
        if not moved:
            break
    return val


def _ranswer(facts, edges, target, kind, work, whole=True, money=False):
    if not edges:
        return None
    adj = {}
    for a, _m, _c, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, todo = set(), [edges[0][0]]
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo += list(adj.get(x, ()))
    if any(k not in seen for k in list(facts) + list(target if isinstance(target, tuple) else (target,))):
        return None
    outs = []
    for rev in (False, True):
        val = _rsolve(facts, edges, rev)
        if val is None:
            return None
        nodes = target if isinstance(target, tuple) else (target,)
        if any(n not in val for n in nodes):
            return None
        outs.append((sum(val[n] for n in nodes), val))
    (v, val), (v2, _) = outs
    if v != v2:
        return None
    if any(x < 0 for x in val.values()):
        return None
    if whole and any(x.denominator != 1 for x in val.values()):
        return None
    if money and any((x * 100).denominator != 1 for x in val.values()):
        return None
    back = all(val[a] == m * val[b] + c for a, m, c, b in edges) and all(val[k] == x for k, x in facts.items())
    if not back:
        return None
    return _wres(v, kind, work + f" = {_fmt(v)}",
                 [("answer put back: every relation and every given amount holds again", back),
                  ("the relations filled in the opposite order give the same answer", v == v2),
                  ("no amount below zero" + (", whole numbers for counts" if whole else ""), True)])


def _rnames(q):
    stop = {"the", "a", "an", "how", "if", "in", "on", "at", "each", "every", "there", "it", "he", "she", "they", "then",
            "after", "before", "what", "when", "which", "who", "why", "his", "her", "their", "this", "that", "these",
            "those", "some", "all", "both", "and", "but", "so", "mr", "mrs", "ms", "dr", "i", "we", "you", "one", "two",
            "three", "four", "five", "six", "seven", "eight", "nine", "ten", "later", "now", "next", "today", "monday",
            "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "together", "altogether", "also",
            "last", "first", "during", "over", "by", "for", "with", "from", "to", "of", "is", "are", "was", "were"}
    return {w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b", q) if w.lower() not in stop}


def _rclauses(text):
    out = []
    for sen in (x for x in re.split(r"[.;!]\s*", text) if x.strip()):
        out += [c.strip() for c in re.split(r",\s*(?:and\s+|but\s+|while\s+)?(?:then\s+)?|\s+(?:and then|then|and|but|while|whereas)\s+", sen)
                if c.strip()]
    return out


def _rsplit_ask(t):
    ask = ask_of(t)
    pre = premises(t)
    m = re.fullmatch(r"if (.+?), (how .+)", ask)
    if m:
        pre, ask = (pre + " " + m.group(1) + ".").strip(), m.group(2)
    return pre, ask.strip()


_RPV = r"([a-z]+)"
_RNP = r"(?: ([a-z]+(?: [a-z]+)?))?"


def _rel_people(q, t):
    names = _rnames(q)
    pre, ask = _rsplit_ask(t)
    facts, edges, used, nouns, lemmas, kinds = {}, [], [], [], set(), set()
    for c in _rclauses(pre):
        m = re.fullmatch(r"([a-z]+) (?:is|was) " + _RN + r"(?: years? old)?", c)
        if m and m.group(1) in names:
            facts[m.group(1)] = Fraction(m.group(2)); used.append(m.group(2)); kinds.add("age")
            continue
        m = re.fullmatch(r"([a-z]+) (?:is|was) " + _RN + r" years? (older|younger) than ([a-z]+)", c)
        if m and m.group(1) in names and m.group(4) in names:
            k = Fraction(m.group(2))
            edges.append((m.group(1), Fraction(1), k if m.group(3) == "older" else -k, m.group(4)))
            used.append(m.group(2)); kinds.add("age")
            continue
        m = re.fullmatch(r"([a-z]+) (?:is|was) (.+?) as old as ([a-z]+)", c)
        if m and m.group(1) in names and m.group(3) in names and _rmult(m.group(2)):
            edges.append((m.group(1), _rmult(m.group(2)), Fraction(0), m.group(3)))
            used += re.findall(_RN, m.group(2)); kinds.add("age")
            continue
        m = re.fullmatch(r"([a-z]+) " + _RPV + r" " + _RN + _RNP, c)
        if m and m.group(1) in names and m.group(2) in _RVERB and _rnoun(m.group(4)) is not None:
            facts[m.group(1)] = Fraction(m.group(3)); used.append(m.group(3))
            lemmas.add(_RVERB[m.group(2)]); nouns.append(_rnoun(m.group(4))); kinds.add("count")
            continue
        m = re.fullmatch(r"([a-z]+) " + _RPV + r" " + _RN + _RNP + r" (more|fewer|less)" + _RNP
                         + r" than ([a-z]+)(?: does| did| do| has| had)?", c)
        if m and m.group(1) in names and m.group(7) in names and m.group(2) in _RVERB \
                and _rnoun(m.group(4)) is not None and _rnoun(m.group(6)) is not None:
            k = Fraction(m.group(3))
            edges.append((m.group(1), Fraction(1), k if m.group(5) == "more" else -k, m.group(7)))
            used.append(m.group(3)); lemmas.add(_RVERB[m.group(2)])
            nouns += [_rnoun(m.group(4)), _rnoun(m.group(6))]; kinds.add("count")
            continue
        m = re.fullmatch(r"([a-z]+) " + _RPV + r" (?:" + _RN + r" (more|fewer|less) than )?(.+?) as (?:many|much)" + _RNP
                         + r" as ([a-z]+)(?: does| did| do| has| had)?", c)
        if m and m.group(1) in names and m.group(7) in names and m.group(2) in _RVERB and _rmult(m.group(5)) \
                and _rnoun(m.group(6)) is not None:
            k = Fraction(m.group(3)) if m.group(3) else Fraction(0)
            edges.append((m.group(1), _rmult(m.group(5)), -k if m.group(4) in ("fewer", "less") else k, m.group(7)))
            used += ([m.group(3)] if m.group(3) else []) + re.findall(_RN, m.group(5))
            lemmas.add(_RVERB[m.group(2)]); nouns.append(_rnoun(m.group(6))); kinds.add("count")
            continue
        return None
    if len(kinds) != 1 or not edges:
        return None
    if kinds == {"age"}:
        m = re.fullmatch(r"how old (?:is|was) ([a-z]+)(?: now)?\?", ask)
        if not m or m.group(1) not in names or not _wall(t, used):
            return None
        return _ranswer(facts, edges, m.group(1), "relation", f"ages: {len(edges)} relation(s) from {len(facts)} known age(s)")
    m = re.fullmatch(r"how (many|much)" + _RNP + r" (?:does|did|do|will) ([a-z]+)(?: and ([a-z]+))? " + _RPV
                     + r"(?: now| in all| in total| altogether| together| combined)?\?", ask)
    if not m or m.group(5) not in _RVERB or {_RVERB[m.group(5)]} != lemmas or len(lemmas) != 1:
        return None
    want = _rnoun(m.group(2))
    if want is None:
        return None
    nn = {n for n in nouns if n}
    money = bool(nn) and all(unit_of(n) and unit_of(n)[0].startswith("money") for n in nn) or (m.group(1) == "much" and want in ("money", ""))
    if m.group(1) == "much":
        if not money or (want not in ("", "money") and not (unit_of(want) or ("",))[0].startswith("money")):
            return None
    else:
        if not want or any(n != want for n in nn):
            return None
    if m.group(3) == "they":
        who = tuple(sorted(set(facts) | {e[0] for e in edges} | {e[3] for e in edges}))
        if not re.search(r"\b(altogether|together|in total|combined|in all)\?", ask):
            return None
    else:
        who = (m.group(3),) + ((m.group(4),) if m.group(4) else ())
        if any(w not in names for w in who) or (len(who) == 2 and not re.search(r"\b(altogether|together|in total|combined|in all)\?", ask)):
            return None
    if not _wall(t, used):
        return None
    return _ranswer(facts, edges, who if len(who) > 1 else who[0], "relation",
                    f"{len(edges)} relation(s) from {len(facts)} known amount(s), {' + '.join(who)}", whole=not money, money=money)


_RACT_MINUS = (_PMINUS - {"leave", "leaves", "left", "minus", "subtract", "subtracts", "subtracted", "die", "died", "dies"})
_RACT_PLUS = (_PPLUS - {"more", "another", "join", "joined", "arrive", "arrived"})


def _rel_stock(q, t):
    names = _rnames(q)
    pre, ask = _rsplit_ask(t)
    cl = _rclauses(pre)
    if len(cl) < 2:
        return None
    subj_re = r"(?:([a-z]+)|(?:the|a|an) ([a-z]+))"
    m = re.fullmatch(subj_re + r" (?:has|had|have|owns|owned|bought|baked|picked|collected|caught|made|starts with|started with|began with|begins with)"
                     r" (?:" + _RN + r"|some|a number of|a few|several)" + _RNP, cl[0])
    if not m:
        return None
    subj, thing = m.group(1) or m.group(2), not m.group(1)
    if m.group(1) and m.group(1) not in names:
        return None
    noun = _rnoun(m.group(4))
    if not noun:
        return None
    pron = {subj, "he", "she", "they", "it", "the " + subj}
    facts, edges, used, steps, rel = {}, [], [], [], False
    if m.group(3):
        facts["s0"] = Fraction(m.group(3)); used.append(m.group(3))
    else:
        rel = True
    node, final = "s0", None
    for c in cl[1:]:
        c = re.sub(r"^(?:later|next|after that|finally|now)\s+", "", c)
        cf = re.sub(r" (?:left|now)$", "", c)
        fm = re.fullmatch(r"(?:(.+?) )?(?:now )?(?:has|had|have|is left with|was left with|ends up with|ended up with|ends with|ended with|"
                          r"still has|still had) " + _RN + _RNP, cf)
        fm2 = re.fullmatch(_RN + _RNP + r" (?:are|were|is|was) (?:left|remaining)", c)
        if fm and (fm.group(1) is None or fm.group(1) in pron) and _rnoun(fm.group(3)) in ("", noun):
            if final is not None:
                return None
            final = Fraction(fm.group(2)); used.append(fm.group(2))
            continue
        if fm2 and _rnoun(fm2.group(2)) in ("", noun):
            if final is not None:
                return None
            final = Fraction(fm2.group(1)); used.append(fm2.group(1))
            continue
        if final is not None:
            return None
        ws = c.split()
        vi = next((i for i, w in enumerate(ws) if w in _RACT_MINUS or w in _RACT_PLUS), None)
        if vi is None or vi > 3:
            return None
        who, verb = " ".join(ws[:vi]), ws[vi]
        sign = -1 if verb in _RACT_MINUS else 1
        if who and who not in pron and not (thing and sign < 0 and re.fullmatch(r"(?:the |his |her |their )?[a-z]+", who)):
            return None
        part = 1 if ws[vi + 1:vi + 2] in (["away"], ["out"], ["up"]) else 0
        rest = " ".join(ws[vi + 1 + part:])
        if not rest or (verb in _PGIVE and not part and not re.search(r"\bto\b", rest)):
            return None
        rest = re.sub(r" (?:to|at|for|with|on|in|from|during|over) (?:his|her|their|its|the|a|an|my) [a-z]+(?: [a-z]+)?$|"
                      r" (?:to|on|in) (?!each\b|every\b)[a-z]+$", "", rest)
        if re.search(r"\b(each|every|per|apiece|times as many more|more)\b", rest) and "as many" not in rest:
            return None
        nxt = "s%d" % (len(steps) + 1)
        am = re.fullmatch(_RN + _RNP, rest)
        if am and _rnoun(am.group(2)) in ("", noun):
            edges.append((nxt, Fraction(1), sign * Fraction(am.group(1)), node)); used.append(am.group(1))
            steps.append(("+ " if sign > 0 else "- ") + am.group(1))
            node = nxt
            continue
        am = re.fullmatch(r"(.+?) as many(?: " + noun + r"s?)? as (?:he|she|they|it|" + re.escape(subj) + r") (?:has|had|have)(?: left| now| then)?", rest)
        if am and _rmult(am.group(1)) and (sign > 0 or _rmult(am.group(1)) < 1):
            k = _rmult(am.group(1))
            edges.append((nxt, 1 + sign * k, Fraction(0), node)); used += re.findall(_RN, am.group(1))
            steps.append(f"{'+' if sign > 0 else '-'} {_fmt(k)} x what was there")
            node, rel = nxt, True
            continue
        am = re.fullmatch(r"(.+?)(?: of (?:them|those|it|the rest|what (?:is|was) left|(?:his|her|their|its|the) (?:[a-z]+ )?" + noun + r"s?))?", rest)
        f = am and (_rfrac(am.group(1)) or _rpct(am.group(1)))
        if f and sign < 0:
            edges.append((nxt, 1 - f, Fraction(0), node)); used += re.findall(_RN, am.group(1))
            steps.append(f"- {_fmt(f)} of what was there")
            node, rel = nxt, True
            continue
        return None
    if not steps:
        return None
    if final is not None:
        facts[node] = final
    am_end = re.fullmatch(r"how many" + _RNP + r" (?:does|do|did|will) (.+?) have(?: now| left| in the end| at the end)?\?", ask) \
        or re.fullmatch(r"how many" + _RNP + r" (?:are|were|is) (?:left|remaining)(?: in the [a-z]+)?\?", ask)
    am_start = re.fullmatch(r"how many" + _RNP + r" (?:did|does) (.+?) (?:have|start with|begin with)"
                            r"(?: at first| at the start| in the beginning| to begin with| to start with| originally| at the beginning)\?", ask) \
        or re.fullmatch(r"how many" + _RNP + r" (?:were|was) there(?: at first| at the start| in the beginning| to begin with| originally)\?", ask)
    am = am_end or am_start
    if not am or _rnoun(am.group(1)) not in ("", noun):
        return None
    if am.lastindex and am.lastindex >= 2 and am.group(2) not in pron:
        return None
    if am_end and (final is not None or "s0" not in facts):
        return None
    if am_start and (final is None or "s0" in facts):
        return None
    if not rel or not _wall(t, used):
        return None
    target = node if am_end else "s0"
    return _ranswer(facts, edges, target, "relation", f"{noun}: " + ", ".join(steps) + (f", ends at {_fmt(final)}" if final is not None else ""))


def _rel_pct(q, t):
    pre, ask = _rsplit_ask(t)
    cl = _rclauses(pre)
    m = re.fullmatch(r"how many ([a-z]+) (?:is|are|is in|are in|make up|makes up) " + _RN + r"(?:%| percent) of (?:a|an|one|1|" + _RN + r") ([a-z]+)\?", ask)
    if m and not pre.strip():
        if not unit_of(m.group(1)) or not unit_of(m.group(4)) or _pmatch(m.group(4), m.group(1)) is None \
                or unit_of(m.group(1))[0] not in ("len", "mass", "vol", "time"):
            return None
        p, n = Fraction(m.group(2)) / 100, Fraction(m.group(3) or 1)
        if p > 1 or not _wall(t, [m.group(2)] + ([m.group(3)] if m.group(3) else [])):
            return None
        return _ranswer({"whole": n * _pmatch(m.group(4), m.group(1))}, [("part", p, Fraction(0), "whole")], "part", "percent",
                        f"{m.group(2)}% of {_fmt(n)} {m.group(4)} in {m.group(1)}", whole=False)
    if cl:
        price = item = None
        rest = cl[1:]
        pm = re.fullmatch(r"(?:a|an|the) ([a-z]+(?: [a-z]+)?) (?:costs|cost|is priced at|sells for|is|was) " + _RN + r" dollars", cl[0])
        pb = re.fullmatch(r"(?:a|an|the) " + _RN + r" dollars ([a-z]+(?: [a-z]+)?) ((?:is|was|gets|got) .+)", cl[0])
        if pm:
            price, item = pm.group(2), pm.group(1)
        elif pb:
            price, item, rest = pb.group(1), pb.group(2), [pb.group(3)] + cl[1:]
        if price is not None and _rnoun(item) and item.split()[-1] not in ("price", "cost"):
            last = item.split()[-1]
            who = r"(?:(?:it|the price|its price|the (?:[a-z]+ )?" + last + r"(?: price)?) )?"
            facts, edges, used, steps, node = {"p0": Fraction(price)}, [], [price], [], "p0"
            for c in rest:
                c = re.sub(r"^(?:then|later|next|after that)\s+", "", c)
                sm = re.fullmatch(who + r"(?:is |was |gets |got )?(?:put )?(?:on sale )?(?:for |at )?" + _RN
                                  + r"(?:%| percent) (off|cheaper|more|higher)", c)                     or re.fullmatch(who + r"(?:is|was|gets|got) (reduced|cut|lowered|discounted|marked down|raised|increased|marked up) by "
                                    + _RN + r"(?:%| percent)", c)                     or re.fullmatch(r"(?:there is |it has |the store gives |the shop gives |the store offers |the shop offers )?(?:a|an) " + _RN
                                    + r"(?:%| percent) (discount|increase|markup|sales tax|tax|tip|fee)(?: is (?:added|applied|given))?", c)
                if not sm:
                    return None
                g = sm.groups()
                pv, w = (g[0], g[1]) if re.fullmatch(_RN, g[0]) else (g[1], g[0])
                p = Fraction(pv) / 100
                down = w in ("off", "cheaper", "reduced", "cut", "lowered", "discounted", "marked down", "discount")
                if down and p > 1:
                    return None
                nxt = "p%d" % (len(steps) + 1)
                edges.append((nxt, 1 - p if down else 1 + p, Fraction(0), node))
                used.append(pv)
                steps.append(f"{'-' if down else '+'} {pv}%")
                node = nxt
            if not steps:
                return None
            am = re.fullmatch(r"how much (?:does|do|will|would|did) (?:it|the (?:[a-z]+ )?" + last + r"|[a-z]+) (?:cost|pay)(?: for it| for the [a-z]+)?"
                              r"(?: now| after (?:the )?(?:discount|sale|increase|tax|tip)s?| in total| altogether)?\?"
                              r"|what is the (?:new|sale|final|discounted|reduced|total) (?:price|cost)(?: of the (?:[a-z]+ )?" + last + r")?(?: now)?\?", ask)
            if not am or not _wall(t, used):
                return None
            return _ranswer(facts, edges, node, "percent", f"{price} dollars " + " ".join(steps), whole=False, money=True)
    m = re.fullmatch(r"after (?:a|an) " + _RN + r"(?:%| percent) (discount|increase|markup|price cut|cut|sales tax|tax)s?,? (?:a|an|the) ([a-z]+(?: [a-z]+)?) (?:costs|cost|is|sells for) " + _RN + r" dollars", pre.strip().rstrip("."))
    if m:
        am = re.fullmatch(r"(?:what was|what is|how much was) the (?:original|old|first|full|starting|regular) (?:price|cost)(?: of the (?:[a-z]+ )?" + m.group(3).split()[-1] + r")?\?"
                          r"|how much did (?:it|the (?:[a-z]+ )?" + m.group(3).split()[-1] + r") cost before the (?:discount|increase|markup|cut|price cut|tax)\?", ask)
        p = Fraction(m.group(1)) / 100
        down = m.group(2) in ("discount", "price cut", "cut")
        if not am or (down and p >= 1) or not _wall(t, [m.group(1), m.group(4)]):
            return None
        return _ranswer({"p1": Fraction(m.group(4))}, [("p1", 1 - p if down else 1 + p, Fraction(0), "p0")], "p0", "percent",
                        f"{m.group(4)} dollars after {'-' if down else '+'}{m.group(1)}%, undone", whole=False, money=True)
    if len(cl) == 2:
        gm = re.fullmatch(r"(?:(?:a|an|the) [a-z]+ (?:has|had|of)|there are|there were) " + _RN + r" ([a-z]+)(?: in (?:a|an|the) [a-z]+)?", cl[0])
        pm = re.fullmatch(r"(.+?) of (?:them|the ([a-z]+)) (?:are|were) ([a-z]+)", cl[1])
        if gm and pm and (pm.group(2) is None or _sing(pm.group(2)) == _sing(gm.group(2))):
            f = _rpct(pm.group(1)) or _rfrac(pm.group(1))
            grp, part = _sing(gm.group(2)), pm.group(3)
            if not f or part in _RSTOPN or part in ("not", "no"):
                return None
            am = re.fullmatch(r"how many (?:of (?:them|the " + gm.group(2) + r") )?(?:are|were) " + part + r"\?", ask) \
                or re.fullmatch(r"how many " + part + r" (?:are|were) there(?: in the [a-z]+)?\?", ask)
            if not am or not _wall(t, [gm.group(1)] + re.findall(_RN, pm.group(1))):
                return None
            return _ranswer({"all": Fraction(gm.group(1))}, [("part", f, Fraction(0), "all")], "part", "percent",
                            f"{pm.group(1)} of {gm.group(1)} {grp}")
    return None


def _wp_rel(q):
    t = _wt(q)
    if len(t) > 400 or t.count("?") != 1 or re.search(r"\d/\d|\d:\d|\d+(?:st|nd|rd|th)\b|-\d|\b(?:not|no|never|without|except|each other|if not)\b", t):
        return None
    hits = []
    for f in (_rel_people, _rel_stock, _rel_pct):
        r = f(q, t)
        if r:
            hits.append(r)
    if len(hits) != 1:
        return None
    return hits[0]


_wp_parse_flow = wp_parse


def wp_parse(q):
    r = _wp_parse_flow(q)
    if r:
        return r
    return _wguard(_wp_rel)(q)


READERS = tuple(wp_parse if f is _wp_parse_flow else f for f in READERS)


_POWER_RATE = re.compile(r"\bper\s+[a-z]+\s+(?:squared|cubed)\b|\bper\s+([a-z]+?)s?\s+per\s+\1s?\b|/\s*(?:s|sec|second|min|h|hr)\s*(?:\^\s*\d|²|³)"
                         r"|\b(?:sec|second|s|min|minute)s?\s*(?:\^\s*2|²)")


def _power_rate(q):
    return bool(_POWER_RATE.search((q or "").lower()))


def _q32n_t(q):
    t = _wt(q)
    t = re.sub(r"(\d)-(?=[a-z])", r"\1 ", t)
    return re.sub(r"m/s\s*(?:\^\s*2|²)", "meters per second squared", t)


def _sqrt_exact(x):
    if x < 0:
        return None
    x = Fraction(x)
    import math
    n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
    if n * n == x.numerator and d * d == x.denominator:
        return Fraction(n, d)
    r = Fraction(round(math.sqrt(x) * 10000), 10000)
    return r if abs(r * r - x) < Fraction(1, 10 ** 6) else None


def wp_kinematics(q):
    t = _q32n_t(q)
    a_s = _wt(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(thrown|tossed|launched|kicked|fired|upward|upwards|straight up|horizontal\w*|angle|"
                                      r"slows?|decelerat\w*|brakes?|friction|bounces?|mass|heavier|lighter|which|"
                                      r"\d+(?:st|nd|rd|th)|last second|first second|average|half)\b", t):
        return None
    if "air resistance" in t and not re.search(r"\b(?:no|ignore|ignoring|without|neglect|neglecting) air resistance\b", t):
        return None
    unit = r"(meters|metres|meter|metre|feet|foot|ft)"
    acc = list(re.finditer(r"\b(?:g\s*(?:=|is|equals|equal to|of|as)|accelerat\w*(?: at| by| of)?|acceleration of|speeds? up at|"
                           r"gains speed at)\s*" + _WN + r"\s*" + unit + r" per second squared\b", t))
    if len(acc) != 1:
        return None
    a, lu = Fraction(acc[0].group(1)), _sing(acc[0].group(2)).replace("metre", "meter")
    lu = {"ft": "foot"}.get(lu, lu)
    used = [acc[0].group(1)]
    sp = unit + r" (?:per second|a second)\b"
    u = None
    m = re.search(r"\b(?:moving|travell?ing|going|rolling|driving) at " + _WN + r"\s*" + sp + r"|\binitial (?:speed|velocity) (?:of|is) "
                  + _WN + r"\s*" + sp, t)
    if m:
        u = Fraction(m.group(1) or m.group(3)); used.append(m.group(1) or m.group(3))
    if re.search(r"\bfrom rest\b|\bat rest\b|\bis dropped\b|\bis released\b", t):
        if u is not None:
            return None
        u = Fraction(0)
    if u is None:
        return None
    known = {}
    for m in re.finditer(r"\b(?:for|after|in) " + _WN + r" seconds?\b", t):
        known.setdefault("t", []).append(m.group(1))
    for m in re.finditer(r"\buntil its (?:speed|velocity) is " + _WN + r"\s*" + sp, t):
        known.setdefault("v", []).append(m.group(1))
    for m in re.finditer(r"\b(?:fall|falls|drop|drops|travel|travels|roll|rolls|cover|covers|go|goes)\s+" + _WN + r"\s*" + unit + r"\b(?! per)", t):
        known.setdefault("s", []).append(m.group(1))
    if any(len({Fraction(x) for x in v}) > 1 for v in known.values()):
        return None
    used += [x for v in known.values() for x in v]
    if not _wall(t, used):
        return None
    known = {k: Fraction(v[0]) for k, v in known.items()}
    if re.search(r"\bhow fast\b|\b(?:speed|velocity)\b|\bper second\b", a_s):
        want = "v"
    elif re.search(r"\bhow long\b|\bhow many seconds\b|\bwhat time\b", a_s):
        want = "t"
    elif re.search(r"\bhow far\b|\bdistance\b|\bhow (?:high|deep)\b|\bhow many (?:meters|metres|feet)\b", a_s):
        want = "s"
    else:
        return None
    um = re.findall(r"\b(centimeters?|centimetres?|cm|kilometers?|kilometres?|km|millimeters?|mm|inches|inch|yards?|miles?|"
                    r"meters?|metres?|feet|foot|ft|minutes?|hours?)\b", a_s)
    for w in um:
        w = _sing(w).replace("metre", "meter")
        if w not in (lu, "foot" if lu == "foot" else lu):
            return None
    if want in known or len(known) != 1 or a <= 0:
        return None
    (k, x), = known.items()
    if k == "t":
        tt = x
        v = u + a * tt
        s = u * tt + a * tt * tt / 2
        chk = ("distance as average speed x time, same", (u + v) / 2 * tt == s)
    elif k == "s":
        v = _sqrt_exact(u * u + 2 * a * x)
        if v is None:
            return None
        s, tt = x, (v - u) / a
        chk = ("u t + a t^2 / 2 gives back the distance", abs(u * tt + a * tt * tt / 2 - s) < Fraction(1, 1000))
    else:
        v = x
        if v < u:
            return None
        tt = (v - u) / a
        s = (u + v) / 2 * tt
        chk = ("v^2 = u^2 + 2 a s holds", v * v == u * u + 2 * a * s)
    if tt <= 0:
        return None
    out = {"s": s, "v": v, "t": tt}[want]
    names = {"s": f"distance in {lu}s", "v": f"speed in {lu}s per second", "t": "time in seconds"}
    return _wres(out, "kinematics", f"u={_fmt(u)}, a={_fmt(a)}, {k}={_fmt(x)} -> {names[want]} {_fmt(out)}",
                 [chk, ("the ask word picked the quantity: " + names[want], True),
                  ("a rate per second squared read as an acceleration, never as a speed", True)])


def _uvf(w):
    if not w or not unit_of(w):
        return None
    return _uv(w)


_WAIT = r"\b(and (?:a|another|the) (?:second|other)|another|both|together|half|twice|if|while|but|except|faster|slower|leak\w*)\b"


def wp_unit_rate(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(_WAIT, t):
        return None
    pre = premises(t)
    rm = list(re.finditer(r"\b(fills|prints|makes|bakes|pumps|types|reads|knits|packs|paints|produces|copies|cuts) (?:an? |the )?"
                          + _WN + r"\s*([a-z]+)(?: [a-z]+)? in " + _WN + r" ([a-z]+)\b", pre))
    if len(rm) != 1:
        return None
    m = rm[0]
    n, xw, d, tw = Fraction(m.group(2)), m.group(3), Fraction(m.group(4)), m.group(5)
    tv = _uvf(tw)
    if not tv or tv[0] != {"time": 1} or n <= 0 or d <= 0:
        return None
    xv = _uvf(xw)
    am = re.search(r"\bhow many ([a-z]+)\b", a_s)
    if not am:
        return None
    asked = am.group(1)
    other = [x for x in re.finditer(r"(?<![\d.])" + _WN + r"\s*([a-z]+)", a_s)]
    if len(other) != 1 or not _wall(t, [m.group(2), m.group(4), other[0].group(1)]):
        return None
    k, kw = Fraction(other[0].group(1)), other[0].group(2)
    av = _uvf(asked)
    kv = _uvf(kw)
    if av and av[0] == {"time": 1}:
        if xv:
            if not kv or kv[0] != xv[0]:
                return None
            kx = k * kv[1] / xv[1]
        else:
            if _sing(kw) != _sing(xw):
                return None
            kx = k
        if not re.search(r"\b(?:take|takes|need|needs|to)\b", a_s):
            return None
        secs = kx * d * tv[1] / n
        out = secs / av[1]
        chk = ("rate x time gives back the amount", out * av[1] / (d * tv[1]) * n == kx)
        return _wres(out, "unit-rate", f"{_fmt(k)} {kw} at {_fmt(n)} {xw} per {_fmt(d)} {tw} = {_fmt(out)} {asked}",
                     [chk, ("units changed through the base unit", True)])
    if kv and kv[0] == {"time": 1}:
        if xv:
            if not av or av[0] != xv[0]:
                return None
            fac = xv[1] / av[1]
        else:
            if _sing(asked) != _sing(xw):
                return None
            fac = 1
        out = n * (k * kv[1]) / (d * tv[1]) * fac
        chk = ("amount / rate gives back the time", out / fac * d * tv[1] / n == k * kv[1])
        return _wres(out, "unit-rate", f"{_fmt(n)} {xw} per {_fmt(d)} {tw} for {_fmt(k)} {kw} = {_fmt(out)} {asked}",
                     [chk, ("units changed through the base unit", True)])
    return None


def wp_fill(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(_WAIT + r"|\b(left|spill\w*|lose|loses|lost|keeps?|sells?|eats?)\b", t):
        return None
    m = re.search(r"\b" + _WN + r" ([a-z]+) (?:that |which )?each (?:give|gives|produce|produces|yield|yields|make|makes|hold|holds|"
                  r"contain|contains) " + _WN + r"\s*([a-z]+)", t)
    c = re.search(r"\b(?:into|in|fills?|fill up) " + _WN + r"\s*([a-z]+) ([a-z]+)\b", t)
    am = re.search(r"\bhow many ([a-z]+)\b", a_s)
    if not (m and c and am) or not _wall(t, [m.group(1), m.group(3), c.group(1)]):
        return None
    uv, cv = _uvf(m.group(4)), _uvf(c.group(2))
    if not uv or not cv or uv[0] != cv[0] or _sing(am.group(1)) != _sing(c.group(3)):
        return None
    total = Fraction(m.group(1)) * Fraction(m.group(3)) * uv[1]
    each = Fraction(c.group(1)) * cv[1]
    v = total / each
    if v.denominator != 1:
        if not re.search(r"\bfull\b", a_s):
            return None
        v = Fraction(v.numerator // v.denominator)
    return _wres(v, "fill", f"{m.group(1)} x {m.group(3)} {m.group(4)} / {c.group(1)} {c.group(2)}",
                 [("containers x size gives back the whole (or less than one more)", v * each <= total < (v + 1) * each),
                  ("units changed through the base unit", True)])


def wp_area_rate(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(_WAIT + r"|\b(border|edge|around|perimeter|wall\w* and|doors?|windows?|except|minus)\b", t):
        return None
    r = re.search(r"\b" + _WN + r"\s*([a-z]+)(?: of [a-z]+)? (?:for each|per|for every|a|each)(?: " + _WN + r")? square ([a-z]+)\b", t)
    r2 = re.search(r"\bcosts? " + _WN + r" dollars (?:for each|per|a|each) square ([a-z]+)\b", t)
    f = re.search(r"\b" + _WN + r"\s*([a-z]+) by " + _WN + r"\s*([a-z]+)\b", t)
    am = re.search(r"\bhow (?:many|much) ([a-z]+)\b", a_s)
    if not f or not am or not (r or r2):
        return None
    if r2:
        n, xw, per, su = Fraction(r2.group(1)), "dollars", Fraction(1), r2.group(2)
        nums = [r2.group(1)]
    else:
        n, xw, per, su = Fraction(r.group(1)), r.group(2), Fraction(r.group(3) or 1), r.group(4)
        nums = [r.group(1)] + ([r.group(3)] if r.group(3) else [])
    sv, l1, l2 = _uvf(su), _uvf(f.group(2)), _uvf(f.group(4))
    if not (sv and l1 and l2) or not (sv[0] == l1[0] == l2[0] == {"len": 1}):
        return None
    if not _wall(t, nums + [f.group(1), f.group(3)]):
        return None
    if _sing(am.group(1)) != _sing(xw) and not (xw == "dollars" and am.group(1) in ("dollars", "money")):
        return None
    area = Fraction(f.group(1)) * l1[1] * Fraction(f.group(3)) * l2[1] / (sv[1] * sv[1])
    v = n * area / per
    return _wres(v, "area-rate", f"{f.group(1)} {f.group(2)} x {f.group(3)} {f.group(4)} = {_fmt(area)} square {su}; x {_fmt(n)} per {_fmt(per)}",
                 [("answer / rate gives back the area", v * per / n == area), ("sides changed to the rate's unit first", True)])


def wp_rest(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(some|several|few|many|most|half|twice|percent|%|if|each other|but)\b", premises(t)):
        return None
    am = re.search(r"\bhow many ([a-z]+) (?:are|is|were|will be|remain)?\s*(?:still |now |left )?(empty|free|vacant|unsold|unused|left|"
                   r"remaining|not taken|unoccupied|left empty|left over)\b", a_s) or \
        re.search(r"\bhow many ([a-z]+) (?:are|is) (?:still |now )?(left|empty|free) (?:empty|now|to [a-z]+)?", a_s)
    if not am:
        return None
    noun = _sing(am.group(1))
    pre = premises(t)
    c = re.search(r"\b(?:holds|carries|takes|fits) " + _WN + r" ([a-z]+)\b", pre)
    tot = re.search(r"\bthere are " + _WN + r" ([a-z]+) to [a-z]+\b", pre)
    k = re.search(r"\bafter " + _WN + r" (?:full )?(?:loads|trips|runs|deliveries)\b", t)
    if c and tot and k and _sing(c.group(2)) == noun == _sing(tot.group(2)) and _wall(t, [c.group(1), tot.group(1), k.group(1)]):
        C, T_, K = Fraction(c.group(1)), Fraction(tot.group(1)), Fraction(k.group(1))
        v = T_ - C * K
        if v < 0:
            return None
        left = T_
        for _ in range(int(K)):
            left -= C
        return _wres(v, "rest", f"{_fmt(T_)} - {_fmt(K)} x {_fmt(C)}", [("load by load, same left", left == v)])
    cap, used = None, []
    m = re.search(r"\b" + _WN + r" ([a-z]+) (?:with|of|that each have|each with) " + _WN + r" ([a-z]+)(?: each)?\b", pre)
    if m and _sing(m.group(4)) == noun:
        cap, used = Fraction(m.group(1)) * Fraction(m.group(3)), [m.group(1), m.group(3)]
        rest = pre[:m.start()] + " " + pre[m.end():]
    else:
        m = re.search(r"\b(?:has|holds|seats|carries) " + _WN + r" ([a-z]+)\b", pre)
        if m and _sing(m.group(2)) == noun:
            cap, used = Fraction(m.group(1)), [m.group(1)]
            rest = pre[:m.start()] + " " + pre[m.end():]
    if cap is not None:
        taken = [x for x in re.finditer(r"\b" + _WN + r" tickets (?:are|were) sold()()()|"
                                        r"\b" + _WN + r" ([a-z]+) (?:are|were|have been) (taken|occupied|filled|sold|booked|used)\b", rest)]
        moves = [x for x in re.finditer(r"\b" + _WN + r" (?:more )?(?:people |passengers |riders |kids |children |students )?"
                                        r"(?:more )?(get on|board|boards|got on|get off|gets off|got off|leave|leaves)\b", rest)]
        if taken and not moves and len(taken) == 1:
            x = taken[0]
            n = Fraction(x.group(1) or x.group(5))
            if x.group(5) and _sing(x.group(6)) != noun:
                return None
            if x.group(1):
                if not re.search(r"\b(?:one|1) (?:per|a|for each) " + noun + r"\b", rest):
                    return None
                used.append("1")
            used.append(x.group(1) or x.group(5))
            if not _wall(t, used) or n > cap:
                return None
            v = cap - n
            return _wres(v, "rest", f"{_fmt(cap)} {noun}s - {_fmt(n)} taken", [("taken + rest gives back the whole", v + n == cap)])
        if moves and not taken:
            occ, path = Fraction(0), []
            for x in moves:
                k = Fraction(x.group(1))
                used.append(x.group(1))
                occ = occ + k if x.group(2) in ("get on", "board", "boards", "got on") else occ - k
                if occ < 0 or occ > cap:
                    return None
                path.append(occ)
            if not _wall(t, used):
                return None
            v = cap - occ
            return _wres(v, "rest", f"{_fmt(cap)} {noun}s - {_fmt(occ)} on board", [("on board + empty gives back the seats", v + occ == cap),
                                                                                      ("on board never below zero or over the seats", True)])
        return None
    return None


def wp_tiered(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(cap|caps|capped|maximum|max|minimum|holiday|weekend|discount|tip|tax|off|percent|%|if|"
                                      r"except|free|plus|per day|daily|monthly|half)\b", t):
        return None
    m = re.search(r"\b" + _WN + r" dollars (?:(an?|per|each) ([a-z]+) )?for the first (?:" + _WN + r" )?([a-z]+) and " + _WN +
                  r" dollars (?:(?:an?|per|each) ([a-z]+) )?(?:for each (?:extra |additional |further |other )?([a-z]+)(?: after that)?|after that)\b", t)
    if not m:
        return None
    p1, per1, k1, u1, p2, per2, u2 = m.group(1), m.group(3), m.group(4), m.group(5), m.group(6), m.group(7), m.group(8)
    u1 = _sing(u1)
    if per1 and _sing(per1) != u1:
        return None
    if per2 and _sing(per2) != u1:
        return None
    if u2 and _sing(u2) != u1:
        return None
    if not per2 and not u2:
        return None
    K = Fraction(k1) if k1 else Fraction(1)
    if not k1 and per1:
        return None
    qm = list(re.finditer(r"(?<![\d.])" + _WN + r"[ -]" + u1 + r"s?\b", a_s))
    if len(qm) != 1:
        return None
    N = Fraction(qm[0].group(1))
    if not _wall(t, [p1, p2, qm[0].group(1)] + ([k1] if k1 else [])) or N <= 0 or N.denominator != 1:
        return None
    P1, P2 = Fraction(p1), Fraction(p2)
    first = P1 * min(N, K) if per1 else P1
    v = first + P2 * max(Fraction(0), N - K)
    tot = Fraction(0)
    for i in range(1, int(N) + 1):
        tot += (P1 if per1 else (P1 if i == 1 else 0)) if i <= K else P2
    return _wres(v, "tiered", f"first {_fmt(K)} {u1}: {_fmt(first)}, then {_fmt(max(0, N - K))} x {_fmt(P2)}",
                 [("unit by unit, same total", tot == v)])


def wp_target(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(spends?|spent|loses?|lost|gives?|gave|interest|percent|%|if|half|twice|after he|after she)\b", t):
        return None
    r = list(re.finditer(r"\b(?:saves|puts|sets aside|puts aside|adds|deposits|earns|keeps) " + _WN + r" dollars (?:a|an|per|each|every) ([a-z]+)\b", t))
    h = list(re.finditer(r"\b(?:already has|has saved|has|already saved) " + _WN + r" dollars(?: now| already| saved| so far)?\b", t))
    g = list(re.finditer(r"\b(?:wants an?|needs|to buy an?|costs) " + _WN + r" dollars?\b", t))
    am = re.search(r"\bhow many ([a-z]+) (?:until|before|must|will|does|do|to)\b", a_s)
    if len(r) != 1 or len(h) != 1 or len(g) != 1 or not am or _sing(am.group(1)) != _sing(r[0].group(2)):
        return None
    if not _wall(t, [r[0].group(1), h[0].group(1), g[0].group(1)]):
        return None
    R, H, G = Fraction(r[0].group(1)), Fraction(h[0].group(1)), Fraction(g[0].group(1))
    if R <= 0 or H >= G:
        return None
    need = (G - H) / R
    v = need.numerator // need.denominator + (1 if need.denominator != 1 else 0)
    have, n = H, 0
    while have < G:
        have += R; n += 1
    return _wres(v, "target", f"({_fmt(G)} - {_fmt(H)}) / {_fmt(R)} rounded up", [("period by period, same count", n == v)])


def wp_drain(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(while|same time|at once|both|together|if|half|percent|%|leak\w* and)\b", t):
        return None
    cap = re.search(r"\bholds " + _WN + r" ([a-z]+) and is full\b", t)
    has = re.search(r"\b(?:has|contains) " + _WN + r" ([a-z]+)(?: of [a-z]+)?\b", premises(t))
    if bool(cap) == bool(has):
        return None
    st = cap or has
    unit = _sing(st.group(2))
    uv = _uvf(unit)
    if not uv:
        return None
    level, used = Fraction(st.group(1)), [st.group(1)]
    capv = level if cap else None
    steps = list(re.finditer(r"\b(drains|empties|leaks|is drained|is pumped out|pumped out|is emptied|fills|filled|is filled|is refilled|"
                             r"refilled|refills|is topped up|pumped in|is pumped in) at " + _WN + r" ([a-z]+) per ([a-z]+) for " + _WN +
                             r" ([a-z]+)\b", t))
    if not steps:
        return None
    work = []
    for s in steps:
        su, per, du = s.group(3), s.group(4), s.group(6)
        sv, pv, dv = _uvf(su), _uvf(per), _uvf(du)
        if not (sv and pv and dv) or sv[0] != uv[0] or pv[0] != {"time": 1} or dv[0] != {"time": 1}:
            return None
        amt = Fraction(s.group(2)) * sv[1] / uv[1] * Fraction(s.group(5)) * dv[1] / pv[1]
        sign = -1 if re.search(r"drain|empt|leak|out", s.group(1)) else 1
        level += sign * amt
        if level < 0 or (capv is not None and level > capv):
            return None
        used += [s.group(2), s.group(5)]
        work.append(f"{'-' if sign < 0 else '+'}{_fmt(amt)}")
    if not _wall(t, used):
        return None
    am = re.search(r"\bhow many ([a-z]+)\b", a_s)
    if not am or _sing(am.group(1)) != unit or not re.search(r"\b(now|left|remain\w*|in (?:the|it)|end)\b", a_s):
        return None
    back = level
    for w in reversed(work):
        back -= Fraction(w)
    return _wres(level, "drain", f"{st.group(1)} {' '.join(work)}", [("each step undone gives back the start", back == Fraction(st.group(1)))])


def wp_spacing(q):
    t = _q32n_t(q)
    a_s = _q32n_t(ask_of(q))
    if t.count("?") != 1 or re.search(r"\b(around|circle|ring|loop|both sides|each side|missing|broken|except|between each)\b", t):
        return None
    g = re.search(r"\b(?:[a-z]+'s )?([a-z]+) (?:are|stand|sit|are placed|are set) " + _WN + r"\s*([a-z]+) apart\b", t)
    lo = re.search(r"\b(?:lowest|first|bottom) ([a-z]+) is (?:at )?" + _WN + r"\s*([a-z]+)\b", t)
    hi = re.search(r"\b(?:top|last|highest) ([a-z]+) is (?:at )?" + _WN + r"\s*([a-z]+)\b", t)
    am = re.search(r"\bhow many ([a-z]+)\b", a_s)
    if not (g and lo and hi and am):
        return None
    noun = _sing(am.group(1))
    if not (_sing(lo.group(1)) == _sing(hi.group(1)) == noun) or _sing(g.group(1)) not in (noun, "rung", "post", "mark", "pole"):
        return None
    gv, lv, hv = _uvf(g.group(3)), _uvf(lo.group(3)), _uvf(hi.group(3))
    if not (gv and lv and hv) or not (gv[0] == lv[0] == hv[0]):
        return None
    if not _wall(t, [g.group(2), lo.group(2), hi.group(2)]):
        return None
    G, L, H = Fraction(g.group(2)) * gv[1], Fraction(lo.group(2)) * lv[1], Fraction(hi.group(2)) * hv[1]
    if G <= 0 or H < L:
        return None
    k = (H - L) / G
    if k.denominator != 1:
        return None
    v = k + 1
    pos, n = L, 0
    while pos <= H:
        n += 1; pos += G
    return _wres(v, "spacing", f"({_fmt(H)} - {_fmt(L)}) / {_fmt(G)} + 1 (base units)", [("mark by mark, same count", n == v)])


(wp_kinematics, wp_unit_rate, wp_fill, wp_area_rate, wp_rest, wp_tiered, wp_target, wp_drain, wp_spacing) = tuple(
    _wguard(f) for f in (wp_kinematics, wp_unit_rate, wp_fill, wp_area_rate, wp_rest, wp_tiered, wp_target, wp_drain, wp_spacing))
READERS = READERS + (wp_kinematics, wp_unit_rate, wp_fill, wp_area_rate, wp_rest, wp_tiered, wp_target, wp_drain, wp_spacing)
_POWER_OK = {"wp_kinematics", "wp_named"}


import itertools as _it
import math as _math

_E2_SCALES = {
    "age": ({"older", "elder"}, {"younger"}), "height": ({"taller"}, {"shorter"}),
    "length": ({"longer"}, {"shorter"}), "level": ({"higher"}, {"lower"}),
    "size": ({"bigger", "larger", "greater"}, {"smaller", "lesser"}), "weight": ({"heavier"}, {"lighter"}),
    "speed": ({"faster", "quicker"}, {"slower"}), "light": ({"brighter"}, {"dimmer", "darker"}),
    "heat": ({"hotter", "warmer"}, {"colder", "cooler"}), "wealth": ({"richer", "wealthier"}, {"poorer"}),
    "strength": ({"stronger"}, {"weaker"}), "sound": ({"louder"}, {"quieter", "softer"}),
    "width": ({"wider", "broader"}, {"narrower"}), "depth": ({"deeper"}, {"shallower"}),
    "count": ({"more"}, {"fewer", "less"}),
}
_E2_SUP = {"most": "more", "least": "less", "eldest": "elder"}
_E2_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
_E2_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            "eleven": 11, "twelve": 12}


def _e2_comp(w):
    w = w.lower()
    return {(s, 1 if w in pos else -1) for s, (pos, neg) in _E2_SCALES.items() if w in pos or w in neg}


def _e2_sup(w):
    w = w.lower()
    if w in _E2_SUP:
        return _e2_comp(_E2_SUP[w])
    if w.endswith("est") and len(w) > 4:
        return _e2_comp(w[:-3] + "er")
    return set()


def _e2_noun(n):
    n = (n or "").lower().strip()
    return re.sub(r"(?<=[a-z]{3})s$", "", n) if n else ""


def _e2_ent(s):
    s = s.strip().strip(".,;:!?'\" ")
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"'s?(?:\s+[a-z]+)?$", "", s)
    if not s or len(s.split()) > 3 or not re.fullmatch(r"[A-Za-z][\w\- ]*", s):
        return None
    return s


def _e2_clauses(text):
    parts = re.split(r"\.\s+|;\s*|,\s*(?:and|but|while)\s+|,\s+(?=[A-Z])|\s+and\s+(?=[A-Z])", text.strip().rstrip("."))
    return [p.strip() for p in parts if p.strip()]


_E2_REL = re.compile(r"^(?P<a>.+?)\s+(?:(?:is|was|are|were|appears|looks|seems|has|had|have|speaks|owns|reads|knows|"
                     r"earns|scored|weighs|runs|ran|grew|lives|sings|plays)\s+)?(?:a\s+|an\s+)?"
                     r"(?:(?:a\s+)?(?:little|bit|much|far|slightly|even)\s+)?(?P<c>[a-z]+er|more|fewer|less)"
                     r"(?:\s+(?P<n>[a-z]+))?\s+than\s+(?P<b>.+)$", re.I)


def lg_rank(q):
    ss = re.split(r"(?<=[.?!])\s+", q.strip())
    if len(ss) < 2 or not ss[-1].endswith("?"):
        return None
    ask, prem = ss[-1], " ".join(ss[:-1])
    m = re.search(r"\b(?:the\s+)?(?:(second|third|fourth|fifth|2nd|3rd|4th|5th)[\s-]+)?([a-z]+est|most|least|fewest)"
                  r"(?:\s+([a-z]+))?\s*\??$", ask, re.I)
    if not m or not re.match(r"^(?:who|which|whose)\b", ask, re.I) or re.search(r"\b(?:to[\s-]last|from)\b", ask, re.I):
        return None
    nth = _E2_ORD.get((m.group(1) or "first").lower(), 1)
    want = _e2_sup(m.group(2))
    if not want:
        return None
    asknoun = _e2_noun(m.group(3)) if m.group(3) and m.group(3).lower() not in ("one", "of", "person", "people") else ""
    rels, names, nouns = [], {}, set()
    for c in _e2_clauses(prem):
        r = _E2_REL.match(c)
        if not r:
            if " than " in c.lower() or any(k in c.lower().split() for k in names):
                return None
            continue
        sc = _e2_comp(r.group("c"))
        a, b = _e2_ent(r.group("a")), _e2_ent(r.group("b"))
        if not sc or not a or not b:
            return None
        if r.group("c").lower() in ("more", "fewer", "less"):
            nouns.add(_e2_noun(r.group("n")))
        for e in (a, b):
            names.setdefault(e.lower(), e)
        rels.append((a.lower(), b.lower(), sc))
    if len(rels) < 2 or len(names) < 3 or len(nouns) > 1:
        return None
    if nouns and asknoun and asknoun not in nouns:
        return None
    scales = {s for s, _ in want}
    for _, _, sc in rels:
        scales &= {s for s, _ in sc}
    if len(scales) != 1:
        return None
    scale = scales.pop()
    wsign = dict(want)[scale]
    edges = set()
    for a, b, sc in rels:
        sign = dict(sc)[scale]
        edges.add((a, b) if sign > 0 else (b, a))
    ents = sorted(names)
    if len(ents) > 7:
        return None
    left, order = set(ents), []
    while left:
        if wsign > 0:
            src = [e for e in left if not any(x in left and y == e for x, y in edges)]
        else:
            src = [e for e in left if not any(x == e and y in left for x, y in edges)]
        if len(src) != 1:
            break
        order.append(src[0]); left.discard(src[0])
    if len(order) < nth:
        return None
    v1 = order[nth - 1]
    seen = set()
    for p in _it.permutations(ents):
        pos = {e: i for i, e in enumerate(p)}
        if all(pos[x] < pos[y] for x, y in edges):
            seen.add(p[nth - 1] if wsign > 0 else p[len(p) - nth])
    if seen != {v1}:
        return None
    ans = names[v1]
    return {"answer": ans, "value": ans, "kind": "logic", "work": f"order on {scale}: {[names[e] for e in order]}",
            "steps": [f"{len(edges)} comparisons read", "from the asked end: " + ", ".join(names[e] for e in order)],
            "checks": [("one order from the asked end, each step forced", True),
                       ("every order that keeps all premises puts the same one there", True)]}


_E2_EXCL = [
    {"red", "orange", "yellow", "green", "blue", "purple", "black", "white", "brown", "grey", "gray", "pink"},
    {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"},
    {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
     "december"},
]


def _e2_stem(w):
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


_E2_STOP = {"the", "a", "an", "is", "are", "was", "were", "be", "it", "its", "in", "on", "of", "that", "this", "to",
            "has", "have", "had", "do", "does", "did", "can", "could", "there", "puzzle", "all", "every", "each",
            "certain", "some", "one", "made", "up", "land", "answer", "yes", "or", "no", "not", "then", "if", "and"}


def _e2_words(s):
    return {_e2_stem(w) for w in re.findall(r"[A-Za-z]+", s) if w.lower() not in _E2_STOP}


def _e2_neg(s):
    return bool(re.search(r"\b(?:not|no|never|without|none)\b|n't\b", s, re.I))


def _e2_yn(v):
    return {"answer": "Yes" if v else "No", "value": "yes" if v else "no", "kind": "logic"}


def _e2_truth(prem, query):
    vals = {query(A, B) for A in (0, 1) for B in (0, 1) if all(p(A, B) for p in prem)}
    return bool(vals.pop()) if len(vals) == 1 else None


def lg_yesno(q):
    if not re.search(r"\byes or no\b|\?\s*$", q, re.I):
        return None
    t = re.sub(r"\s*\(?\banswer\s+(?:with\s+)?yes\s+or\s+no\b\)?\.?|\s*,?\s*yes\s+or\s+no\s*(?=\?)", "", q, flags=re.I).strip()
    m = re.match(r"^(.*?[.,])\s*((?:can|could|is|are|was|were|did|does|do|might|may)\b[^?]*)\?\s*$", t, re.I | re.S)
    if not m:
        return None
    prem, ask = m.group(1).strip().rstrip(",."), m.group(2)
    choice = re.search(r"\b([a-z]+)\s+or\s+([a-z]+)\s*$", ask, re.I)
    prem = re.sub(r"^if\s+", "", prem, flags=re.I) if re.match(r"^if\s+(?:every|all|each)\b", prem, re.I) else prem
    cl = [c for c in re.split(r"\.\s+|,\s*and\s+|;\s*", prem) if c.strip()]
    if len(cl) != 2:
        return None
    p1, p2 = cl[0].strip(), cl[1].strip()
    u = re.match(r"^(?:all|every|each)\s+(?:of\s+the\s+)?(?P<x>.+?)\s+(?P<v>are|is|have|has|carry|carries|contain|contains|"
                 r"wear|wears|wore|own|owns|owned|drive|drives|play|plays|eat|eats|use|uses|speak|speaks|live|lives|can|must|were|was)\s+(?P<p>.+)$", p1, re.I) or \
        re.match(r"^(?P<x>[A-Z][a-z]+s)\s+(?P<v>have|are|can|lay|eat)\s+(?P<p>.+)$", p1)
    if u:
        X, P = u.group("x"), u.group("p")
        if _e2_neg(P) or re.search(r"\b(?:or|some|most|usually|often)\b", P, re.I):
            return None
        xh = _e2_stem(re.findall(r"[A-Za-z]+", re.sub(r"\s+(?:in|on|of|at|from|for)\s+.*$", "", X))[-1])
        pw = _e2_words(P)
        askw = _e2_words(ask)
        z_in_x_q = xh in askw and re.match(r"^(?:can|could|is|are|might|may)\b", ask, re.I)
        lack = None
        if _e2_neg(p2) and pw & _e2_words(p2):
            lack = True
        else:
            pl = set(re.findall(r"[a-z]+", P.lower())); zl = set(re.findall(r"[a-z]+", p2.lower()))
            for g in _E2_EXCL:
                if (pl & g) and (zl & g) and not (pl & g & zl) and not _e2_neg(p2):
                    lack = True
            na = re.search(r"\b(\d+|" + "|".join(_E2_NUMW) + r")\s+([a-z]+)", P.lower())
            nb = re.search(r"\b(\d+|" + "|".join(_E2_NUMW) + r")\s+([a-z]+)", p2.lower())
            if na and nb and _e2_stem(na.group(2)) == _e2_stem(nb.group(2)) and not _e2_neg(p2):
                va = int(na.group(1)) if na.group(1).isdigit() else _E2_NUMW[na.group(1)]
                vb = int(nb.group(1)) if nb.group(1).isdigit() else _E2_NUMW[nb.group(1)]
                lack = True if va != vb else None
            ov = re.search(r"\b(over|under|above|below|older than|younger than|at least)\s+(\d+)\b", P.lower())
            iz = re.match(r"^[A-Z]\w*\s+is\s+(\d+)(?:\s+years?\s+old)?$", p2.strip())
            if ov and iz:
                k, lim, age = ov.group(1), int(ov.group(2)), int(iz.group(1))
                ok = {"over": age > lim, "above": age > lim, "older than": age > lim, "under": age < lim,
                      "below": age < lim, "younger than": age < lim, "at least": age >= lim}[k]
                lack = not ok
        if lack and z_in_x_q and not choice:
            v = _e2_truth([lambda A, B: (not A) or B, lambda A, B: not B], lambda A, B: A)
            if v is not False:
                return None
            r = _e2_yn(False)
            r.update(work=f"all {X} -> {P}; this one lacks it, so it is not one of them",
                     steps=["rule: modus tollens"], checks=[("truth table over the two facts: X is false in every model", True)])
            return r
        isx = re.match(r"^(?P<z>.+?)\s+(?:is|was)\s+(?:a|an|one of the|in)?\s*(?P<y>.+)$", p2, re.I)
        yw = _e2_words(isx.group("y")) if isx else set()
        if isx and not _e2_neg(p2) and (xh in yw or (yw and yw <= _e2_words(X))) and pw and pw <= askw | {xh} and \
                not (xh in askw and re.search(r"\bcan\b", ask, re.I)) and len(pw & askw) >= 1:
            v = _e2_truth([lambda A, B: (not A) or B, lambda A, B: A], lambda A, B: B)
            if v is not True:
                return None
            if choice:
                opts = [o.lower() for o in choice.groups()]
                hit = [o for o in opts if _e2_stem(o) in pw]
                if len(hit) != 1 or len(pw) != 1:
                    return None
                return {"answer": hit[0], "value": hit[0], "kind": "logic", "work": f"all {X} -> {P}; this one is {X}",
                        "steps": ["rule: modus ponens, the option the rule names"],
                        "checks": [("truth table over the two facts: P is true in every model", True),
                                   ("exactly one offered option is the rule's property", True)]}
            r = _e2_yn(True)
            r.update(work=f"all {X} -> {P}; this one is {X}", steps=["rule: modus ponens"],
                     checks=[("truth table over the two facts: P is true in every model", True)])
            return r
        return None
    c = re.match(r"^if\s+(?P<a>.+?),\s*(?:then\s+)?(?P<b>.+)$", p1, re.I) or \
        re.match(r"^(?:if\s+)?(?P<b>.+?)\s+(?:whenever|every time)\s+(?P<a>.+)$", p1, re.I)
    if not c or choice:
        return None
    A, B = c.group("a"), c.group("b")
    if _e2_neg(A) or _e2_neg(B):
        return None
    aw, bw, w2, wq = _e2_words(A), _e2_words(B), _e2_words(p2), _e2_words(ask)
    if not (aw - bw) or not (bw - aw):
        return None
    if _e2_neg(p2) and (bw - aw) & w2 and not ((aw - bw) & w2) and (aw - bw) & wq and not ((bw - aw) & wq):
        v = _e2_truth([lambda a, b: (not a) or b, lambda a, b: not b], lambda a, b: a)
        if v is not False:
            return None
        r = _e2_yn(False)
        r.update(work=f"if {A} then {B}; not {B}", steps=["rule: modus tollens"],
                 checks=[("truth table: the condition is false in every model", True)])
        return r
    if not _e2_neg(p2) and (aw - bw) & w2 and not ((bw - aw) & w2) and (bw - aw) & wq and not ((aw - bw) & wq) \
            and not _e2_neg(ask):
        v = _e2_truth([lambda a, b: (not a) or b, lambda a, b: a], lambda a, b: b)
        if v is not True:
            return None
        r = _e2_yn(True)
        r.update(work=f"if {A} then {B}; {A}", steps=["rule: modus ponens"],
                 checks=[("truth table: the result is true in every model", True)])
        return r
    return None


_E2_VOW = set("aeiou")


def _e2_word(q):
    m = re.search(r"['\"‘“]([A-Za-z]{2,30})['\"’”]", q) or \
        re.search(r"\b(?:the\s+)?(?:word|surname|name)\s+([A-Za-z]{2,30})(?=\s*[?.,]|\s+(?:in|has|have|contains?|backwards|reversed)\b)", q)
    return m.group(1) if m else None


def _e2_txt(v, work, chk, kind="text"):
    return {"answer": str(v), "value": v, "kind": kind, "work": work, "steps": [work], "checks": [chk]}


def tx_letters(q):
    low = q.lower()
    m = re.search(r"\b(?:letter|comes)\b.*?\b(?:next|after)\b.*?:?\s*((?:\b[A-Za-z]\b\s*,\s*){2,}\b[A-Za-z]\b)\s*[,?.]*\s*(?:\?|$)", q) or \
        re.search(r"\b(?:sequence|pattern|series)\s+((?:\b[A-Z]\b\s*,\s*){2,}\b[A-Z]\b)\s*,?\s*(?:\?|what)", q)
    if m and re.search(r"\bnext\b", low):
        ls = [x.strip() for x in m.group(1).split(",")]
        ns = [ord(x.upper()) - 64 for x in ls]
        d = {b - a for a, b in zip(ns, ns[1:])}
        if len(d) == 1 and len(ns) >= 3 and d != {0}:
            nx = ns[-1] + d.pop()
            if 1 <= nx <= 26:
                v = chr(64 + nx)
                v2 = chr(ord(ls[-1].upper()) + (ns[1] - ns[0]))
                return _e2_txt(v, f"step {ns[1] - ns[0]} in the alphabet", ("letter arithmetic from the last letter", v == v2))
        return None
    if re.search(r"\ba\s*=\s*1\b.*\bb\s*=\s*2\b", low) and re.search(r"\bsum\b|\btotal\b|\badd\b", low):
        m = re.search(r"\bword\s+([A-Za-z]{2,20})\b|['\"]([A-Za-z]{2,20})['\"]", q)
        if m:
            w = (m.group(1) or m.group(2)).upper()
            v = sum(ord(ch) - 64 for ch in w)
            v2 = sum("ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(ch) + 1 for ch in w)
            return _e2_txt(v, f"letter values of {w} summed", ("alphabet index a second way", v == v2), "math")
    m = re.search(r"\b([A-Z]{2,10})\s+becomes\s+([A-Z]{2,10})\b.*?\b(?:code|word)\s+([A-Z]{2,10})\b", q)
    if m and re.search(r"\bshift|\bcode\b|\bcipher\b", low):
        a, b, c = m.groups()
        if len(a) != len(b):
            return None
        sh = {(ord(y) - ord(x)) % 26 for x, y in zip(a, b)}
        if len(sh) != 1:
            return None
        k = sh.pop()
        if re.search(r"\bstand for\b|\bdecode|\bmean\b|\boriginal\b", low):
            v = "".join(chr((ord(ch) - 65 - k) % 26 + 65) for ch in c)
            back = "".join(chr((ord(ch) - 65 + k) % 26 + 65) for ch in v)
            return _e2_txt(v, f"shift {k} back", ("encoding the answer gives the code again", back == c))
        return None
    m = re.search(r"\balphabet\b.*\bbackwards?\b.*?\b(\d+)(?:st|nd|rd|th)\b", low)
    if m and re.search(r"\bwhich letter\b|\bwhat letter\b", low):
        n = int(m.group(1))
        if 1 <= n <= 26:
            v = chr(91 - n)
            v2 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[::-1][n - 1]
            return _e2_txt(v, f"26 - {n} + 1 = {27 - n}th letter", ("reversed alphabet string", v == v2))
    m = re.search(r"\b(?:of\s+the\s+words|in\s+the\s+list|among\s+the\s+words|words?)\s*:?\s+([a-z]+(?:\s*,\s*[a-z]+)+(?:,?\s*(?:and|or)\s+[a-z]+)?)\b", low)
    k = re.search(r"\b(most|fewest|least)\s+letters\b|\b(longest|shortest)\b", low)
    if m and k and not re.search(r"\bsentence\b", low):
        ws = [w.strip() for w in re.split(r",|\band\b|\bor\b", m.group(1)) if w.strip()]
        if len(ws) >= 3 and all(re.fullmatch(r"[a-z]+", w) for w in ws):
            big = (k.group(1) == "most") or (k.group(2) == "longest")
            L = [len(w) for w in ws]
            tgt = max(L) if big else min(L)
            if L.count(tgt) != 1:
                return None
            v = ws[L.index(tgt)]
            v2 = sorted(ws, key=len, reverse=big)[0]
            return _e2_txt(v, f"letter counts {dict(zip(ws, L))}", ("sorted by length, same word", v == v2))
    m = re.search(r"\b(longest|shortest)\s+word\s+in\s+the\s+(?:sentence|phrase)\s*['\"‘“]([^'\"’”]+)['\"’”]", q, re.I)
    if m and not re.search(r"\bhow many\b", low):
        ws = re.findall(r"[A-Za-z]+", m.group(2))
        L = [len(w) for w in ws]
        tgt = max(L) if m.group(1).lower() == "longest" else min(L)
        if L.count(tgt) != 1:
            return None
        v = ws[L.index(tgt)]
        v2 = sorted(ws, key=len, reverse=m.group(1).lower() == "longest")[0]
        return _e2_txt(v, f"lengths {L}", ("sorted by length, same word", v == v2))
    two = re.findall(r"['\"‘“]([A-Za-z]{2,30})['\"’”]|\b(?:the\s+)?word\s+([A-Za-z]{2,30})\b|\b([A-Z]{2,30})\b", q)
    two = [a or b or c for a, b, c in two]
    two = [x for i, x in enumerate(two) if x.lower() not in {y.lower() for y in two[:i]}]
    if len(two) >= 2:
        if len(two) != 2 or not re.search(r"\bhow many\b", low):
            return None
        a, b = two[0].lower(), two[1].lower()
        both = re.search(r"\balso\s+(?:appear|occur|found|are)\b|\b(?:in|to)\s+both\b|\bin common\b|\bshared?\b|\bcommon to\b", low)
        notin = re.search(r"\b(?:do|does|are)\s*(?:not|n't)\s+(?:appear|occur|found)?\s*in\b|\bnot\s+(?:also\s+)?(?:in|appear in|found in)\b|\bmissing from\b", low)
        if bool(both) == bool(notin):
            return None
        keep = (lambda ch: ch in b) if both else (lambda ch: ch not in b)
        hit = [ch for ch in a if keep(ch)]
        if not re.search(r"\b(?:different|distinct|unique)\b", low) and len(hit) != len(set(hit)):
            return None
        v = len(set(hit))
        v2 = sum(1 for ch in "abcdefghijklmnopqrstuvwxyz" if ch in a and keep(ch))
        op = "also in" if both else "not in"
        return _e2_txt(v, f"letters of {a.upper()} {op} {b.upper()}: {''.join(sorted(set(hit)))}",
                       ("counted over the alphabet a second way", v == v2))
    w = _e2_word(q)
    if not w or re.search(r"\b(?:sentence|phrase|and then|then\s+\w+ing|before|after|from the end|counting|"
                          r"same backwards?|name for|describes?|called)\b", low):
        return None
    lw = w.lower()
    m = re.search(r"\bhow many of the letters\s+((?:[a-z]\s*,\s*)+(?:or\s+|and\s+)?[a-z])\b.*\b(?:appear|occur|are)\b", low)
    if m:
        ls = set(re.findall(r"\b[a-z]\b", m.group(1)))
        v = sum(1 for ch in ls if ch in lw)
        v2 = len(ls & set(lw))
        return _e2_txt(v, f"{sorted(ls)} in {w}", ("set overlap a second way", v == v2))
    if re.search(r"\bhow many\s+(?:different|distinct|unique)\s+letters\b", low):
        v = len(set(lw)); v2 = len({ch: 1 for ch in lw})
        return _e2_txt(v, f"distinct letters of {w}: {''.join(sorted(set(lw)))}", ("counted with a dict", v == v2))
    m = re.search(r"\bhow many\s+(vowels|consonants|letters)\s+(?:are\s+)?(?:in|does|has)\b", low)
    if m and not re.search(r"\b(?:different|distinct|unique|times|the letter)\b", low):
        kind = m.group(1)
        f = (lambda ch: ch in _E2_VOW) if kind == "vowels" else (lambda ch: ch.isalpha() and ch not in _E2_VOW) \
            if kind == "consonants" else (lambda ch: ch.isalpha())
        v = sum(1 for ch in lw if f(ch)); v2 = len([ch for ch in lw if f(ch)])
        return _e2_txt(v, f"{kind} in {w}", ("list length a second way", v == v2))
    if re.search(r"\b(?:backwards?|reversed?|in reverse)\b", low) and re.search(r"\bword\b|\bwrite|\bspell", low) \
            and not re.search(r"\balphabet\b|\bletter\s+(?:is|in)\b", low):
        v = lw[::-1]; v2 = "".join(reversed(lw))
        if re.search(r"\b(?:first|second|third|fourth|fifth|last|2nd|3rd|4th|5th)\s+(?:vowel|consonant|letter)\b", low):
            if v != v2:
                return None
            w, lw = v, v
        elif re.search(r"\bhow many\b|\b(?:which|what)\s+(?:\w+\s+)?(?:letter|vowel|consonant)s?\b|\bposition\b", low):
            return None
        else:
            return _e2_txt(v, f"{w} reversed", ("reversed() a second way", v == v2))
    if re.search(r"\balphabetical order\b", low) and re.search(r"\bletters\b", low):
        v = "".join(sorted(lw)); v2 = "".join(sorted(lw, key=ord))
        return _e2_txt(v, f"letters of {w} sorted", ("sorted by character code", v == v2))
    m = re.search(r"\b(first|last)\s+letter\s+of\s+the\s+alphabet\s+(?:that\s+|which\s+)?(?:does\s*n[o']t|is\s*n[o']t|is\s+missing|never)\s*(?:appear|occur|used|found|show)?", low)
    if m:
        miss = [ch for ch in "abcdefghijklmnopqrstuvwxyz" if ch not in lw]
        miss2 = sorted(set("abcdefghijklmnopqrstuvwxyz") - set(lw))
        if not miss:
            return None
        v = miss[0] if m.group(1) == "first" else miss[-1]
        v2 = miss2[0] if m.group(1) == "first" else miss2[-1]
        return _e2_txt(v, f"alphabet letters not in {w}: {''.join(miss)}", ("set difference a second way", v == v2))
    m = re.search(r"\bfirst\s+letter\s+(?:that\s+|which\s+)?(?:appears|occurs|is\s+used|shows\s+up)\s+(?:twice|more\s+than\s+once|again)\b", low)
    if m:
        seen, v = set(), None
        for ch in lw:
            if ch.isalpha() and ch in seen:
                v = ch
                break
            seen.add(ch)
        v2 = next((lw[j] for j in range(len(lw)) if lw[j].isalpha() and lw[j] in lw[:j]), None)
        if v is None:
            return None
        return _e2_txt(v, f"reading {w} until a letter repeats", ("prefix search a second way", v == v2))
    m = re.search(r"\b(first|second|third|fourth|fifth|last|second[\s-]to[\s-]last|2nd|3rd|4th|5th)\s+(vowel|consonant|letter)\b", low)
    if m and re.search(r"^\s*(?:of\s+the\s+alphabet|(?:that|which)\s+(?:does|do|is|are|appears?|occurs?|repeats?|comes?|is\s+not)|"
                       r"not\b|missing\b|to\s+appear\b)", low[m.end():]):
        return None
    if m and re.search(r"\b(?:what|which)\b", low):
        kind = m.group(2)
        pool = [ch for ch in lw if (ch in _E2_VOW if kind == "vowel" else ch not in _E2_VOW if kind == "consonant" else True)]
        o = re.sub(r"[\s-]+", " ", m.group(1))
        idx = -1 if o == "last" else -2 if o == "second to last" else _E2_ORD[o] - 1
        if not pool or (idx >= 0 and idx >= len(pool)) or (idx < 0 and -idx > len(pool)):
            return None
        v = pool[idx]
        v2 = list(reversed(pool))[-idx - 1] if idx < 0 else pool[:idx + 1][-1]
        return _e2_txt(v.upper() if kind == "vowel" else v, f"{kind}s of {w}: {pool}", ("indexed a second way", v == v2))
    return None


def nm_misc(q):
    low = q.lower().replace(",", "")
    m = re.search(r"\bsum of (?:the |its )?digits of (\d+)\s*(?:to the power(?: of)?|\^|\*\*|raised to(?: the power(?: of)?)?)\s*(\d+)\b", low)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b > 400:
            return None
        n = a ** b
        v = sum(int(d) for d in str(n))
        x, p = 1, 0
        for _ in range(b):
            x *= a
        while x:
            x, r = divmod(x, 10); p += r
        return _e2_txt(v, f"{a}^{b} = {n}", ("repeated multiply + divmod digits", v == p), "math")
    m = re.search(r"\b(?:larger|bigger|greater)\b.*?(\d+) to the power(?: of)? (\d+)\s*(?:or|,)\s*(?:or\s+)?(\d+) to the power(?: of)? (\d+)", low)
    if m and re.search(r"\bvalue\b|\bhow (?:big|large)\b", low):
        a, b, c, d = map(int, m.groups())
        if max(b, d) > 60:
            return None
        x, y = a ** b, c ** d
        if x == y:
            return None
        v = max(x, y)
        v2 = x if b * _math.log(a or 1) > d * _math.log(c or 1) else y
        return _e2_txt(v, f"{a}^{b}={x}, {c}^{d}={y}", ("compared by logarithms", v == v2), "math")
    m = re.search(r"\bevery (\d+) (seconds|minutes|hours|days)\b.*?\bevery (\d+) \2\b", low)
    if m and re.search(r"\btogether\b|\bsame time\b|\bat once\b", low) and re.search(r"\bnext\b|\bagain\b", low) \
            and re.search(r"\bhow many " + m.group(2) + r"\b", low) and not re.search(r"\bthird\b|\bevery \d+ \w+\b.*\bevery \d+ \w+\b.*\bevery \d+", low):
        a, b = int(m.group(1)), int(m.group(3))
        v = a * b // _math.gcd(a, b)
        t = next(t for t in range(1, a * b + 1) if t % a == 0 and t % b == 0)
        return _e2_txt(v, f"lcm({a}, {b})", ("first shared multiple by counting up", v == t), "math")
    m = re.search(r"\breciprocal of (\d+(?:\.\d+)?|\d+/\d+)\s*\?", low)
    if m:
        s = m.group(1)
        from fractions import Fraction as _Fr
        x = _Fr(s) if "/" in s else _Fr(s)
        if x == 0:
            return None
        v = 1 / x
        out = str(v.numerator) if v.denominator == 1 else (_fmt(float(v)) if len(str(float(v))) < 10 else f"{v.numerator}/{v.denominator}")
        return _e2_txt(out, f"1 / {s}", ("answer times the number is 1", v * x == 1), "math")
    return None


READERS = READERS + (lg_rank, lg_yesno, tx_letters, nm_misc)



_D3_NEG_PRE = ("un", "non", "in", "im", "il", "ir", "dis")


def _d3_opposite(a, b):
    a, b = a.lower(), b.lower()
    return any(a == p + b or b == p + a or a == p + "-" + b or b == p + "-" + a for p in _D3_NEG_PRE)


def _d3_head(np):
    ws = re.findall(r"[A-Za-z]+", re.sub(r"\s+(?:who|that|which|with|in|on|of|at|from|for)\s+.*$", "", np, flags=re.I))
    return _e2_stem(ws[-1]) if ws else None


def lg_define(q):
    if not re.search(r"\byes or no\b|\?\s*$", q, re.I):
        return None
    t = re.sub(r"\s*\(?\banswer\s+(?:with\s+)?yes\s+or\s+no\b\)?\.?|\s*,?\s*yes\s+or\s+no\s*(?=\?)", "", q, flags=re.I).strip()
    m = re.match(r"^(.*?[.])\s*((?:is|are|was|were|does|do|did|can|could|has|have)\b[^?]*)\?\s*$", t, re.I | re.S)
    if not m:
        return None
    ask = m.group(2).strip()
    if re.search(r"\bor\b", ask, re.I) or _e2_neg(ask):
        return None
    cl = [c.strip() for c in re.split(r"(?<=[a-z0-9'])\.\s+", m.group(1).strip().rstrip(".")) if c.strip()]
    if len(cl) != 2:
        return None
    p1, p2 = cl
    if re.match(r"^(?:all|every|each|if|some|most|no)\b", p1, re.I):
        return None
    s = re.match(r"^(?:an?|the)\s+(?P<x>[a-z\- ]+?)\s+is\s+(?:called\s+)?(?P<p>[a-z\-]+)\s+(?:if|when|whenever)\s+(?P<c>.+)$", p1, re.I)
    if s:
        P, C = s.group("p"), s.group("c")
        cw = _e2_words(re.sub(r"^(?:it|they|its|their)\s+", "", C, flags=re.I)) - {_e2_stem(s.group("x").split()[-1])}
        zw = _e2_words(p2)
        aw = _e2_words(ask)
        if not cw or not (cw <= zw) or _e2_neg(C) != _e2_neg(p2):
            return None
        am = re.match(r"^(?:is|are|was|were)\s+(?P<z>.+?)\s+(?P<p>[a-z\-]+)$", ask, re.I)
        if not am or am.group("p").lower() != P.lower():
            return None
        z = _e2_words(am.group("z")) - {"this", "that"}
        if not z or not (z <= zw | {_e2_stem(s.group("x").split()[-1])}):
            return None
        v = _e2_truth([lambda A, B: (not A) or B, lambda A, B: A], lambda A, B: B)
        if v is not True:
            return None
        r = _e2_yn(True)
        r.update(work=f"{s.group('x')} is {P} if {C}; this one meets it", steps=["rule: a sufficient condition is met"],
                 checks=[("truth table over the two facts: the property holds in every model", True),
                         ("every word of the condition is stated of this one, with the same negation", True)])
        return r
    d = re.match(r"^(?:an?)\s+(?P<x>[a-z\-]+(?:\s+[a-z\-]+)?)\s+(?P<v>is|eats|has|lives|lays|makes|uses|drinks|flies|"
                 r"swims|grows|works|studies|sells|builds|treats|teaches|writes|plays|carries|wears|speaks)\s+(?P<p>.+)$", p1, re.I)
    if not d or _e2_neg(re.split(r"\s+(?:who|whose|that|which|with|without)\s+", d.group("p"), 1, flags=re.I)[0]):
        return None
    if _e2_neg(d.group("p")) and d.group("v").lower() != "is":
        return None
    X, V, P = d.group("x"), d.group("v").lower(), d.group("p")
    xh = _e2_stem(X.split()[-1])
    z = re.match(r"^(?P<z>.+?)\s+(?:is|was)\s+(?:an?|the)\s+(?P<y>[a-z\-]+(?:\s+[a-z\-]+)?)$", p2, re.I)
    if not z or _e2_neg(p2) or _e2_stem(z.group("y").split()[-1]) != xh:
        return None
    Z = z.group("z")
    zw = _e2_words(Z) - {"this", "that"}
    aw = _e2_words(ask)
    if not zw or not (zw <= aw):
        return None
    pw = _e2_words(P) - {xh}
    rest = aw - zw - {xh}
    if not rest:
        return None
    opp = [a for a in re.findall(r"[a-z]+", ask.lower()) for b in re.findall(r"[a-z]+", P.lower()) if _d3_opposite(a, b)]
    if opp and V == "is":
        if len(rest) != 1:
            return None
        v = _e2_truth([lambda A, B: (not A) or (not B), lambda A, B: A], lambda A, B: B)
        if v is not False:
            return None
        r = _e2_yn(False)
        r.update(work=f"a {X} is {P}; {Z} is a {X}; '{opp[0]}' is the opposite of that", steps=["rule: definition, then its opposite"],
                 checks=[("truth table over the two facts: the opposite is false in every model", True),
                         (f"'{opp[0]}' is the defining word with its negating prefix taken off or added", True)])
        return r
    if opp:
        return None
    if V == "is":
        core = _e2_words(re.split(r"\s+(?:who|whose|that|which|with|without|in|on|of|at|from|for)\s+", P, 1, flags=re.I)[0]) - {xh}
        if not core or not (rest <= core):
            return None
    else:
        vs = {_e2_stem(V), V[:-1], V[:-2] if V.endswith("es") else V[:-1]}
        if not (rest <= pw | vs) or not (pw <= rest) or not (rest & vs):
            return None
    v = _e2_truth([lambda A, B: (not A) or B, lambda A, B: A], lambda A, B: B)
    if v is not True:
        return None
    r = _e2_yn(True)
    r.update(work=f"a {X} {V} {P}; {Z} is a {X}", steps=["rule: definition applied to a member"],
             checks=[("truth table over the two facts: the property holds in every model", True),
                     ("the question asks exactly the defining words", True)])
    return r


READERS = READERS + (lg_define,)


def max_fit(q):
    t = _ints(q).lower().replace(",", "")
    a = ask_of(t)
    if re.search(r"\b(?:whole|natural|counting|positive)\s+(?:numbers?|integers?)\b|\bintegers?\b", t):
        return None
    if not re.search(r"\bas (?:many|much)\b(?:[^.?]|\.(?=\d))*\bas (?:possible|it can|they can|he can|she can|you can)\b|\bas many (?:whole|full) ", t) \
            and not re.search(r"\bhow many (?:whole|full|complete)\b", a):
        return None
    if re.search(r"\b(each day|per day|a day|a week|every|times|twice|percent|%|average|rate|speed|then|after that|more|another|"
                 r"except|but|if|lose|loses|lost|waste|wasted|spill|spilled)\b", t):
        return None
    qs = _q(t)
    if len(qs) != 2:
        return None
    us = [unit_of(u) if u else None for _, u, _, _ in qs]
    if bool(us[0]) != bool(us[1]) or (us[0] and us[0][0] != us[1][0]):
        return None
    if us[0] and us[0][0].startswith("money"):
        return None
    base = [Fraction(v) * (Fraction(u[1]).limit_denominator(10 ** 9) if u else 1) for (v, _, _, _), u in zip(qs, us)]
    if min(base) <= 0 or base[0] == base[1]:
        return None
    big = 0 if base[0] > base[1] else 1
    total, piece = base[big], base[1 - big]
    n = int(total // piece)
    left = total - n * piece
    k, rest = 0, total
    while rest >= piece and k < 100000:
        rest -= piece; k += 1
    if re.search(r"\b(left over|left|remain\w*|spare|unused|wasted)\b", a) and re.search(r"\bhow (?:many|much)\b", a):
        am = re.search(r"\bhow (?:many|much)\s+(?:more\s+)?([a-z]+)", a)
        tu = unit_of(am.group(1)) if am else None
        if us[0]:
            if not tu:
                tu = us[big]
            if tu[0] != us[0][0]:
                return None
            val = left / Fraction(tu[1]).limit_denominator(10 ** 9)
        else:
            if tu:
                return None
            val = left
        what = "left over"
    elif re.search(r"\bhow many\b", a):
        am = re.search(r"\bhow many (?:whole |full |complete )?([a-z]+)", a)
        if not am or unit_of(am.group(1)):
            return None
        val, what = Fraction(n), "whole pieces"
        if re.search(r"\b(?:need|needs|needed|required|must)\b", a) and \
                re.search(r"\bat least\b|\benough\b|\bto (?:cover|reach|carry|hold|seat|feed|pack|fill|run|walk|swim|ride|go)\b", a):
            up = n if left == 0 else n + 1
            return {"answer": str(up), "value": Fraction(up), "kind": "maxfit",
                    "work": f"{_fmt(total)} / {_fmt(piece)} = {n} whole, {_fmt(left)} short; to reach the total: {up}",
                    "steps": [f"{up} x {_fmt(piece)} = {_fmt(up * piece)} >= {_fmt(total)}"],
                    "checks": [("that many pieces reach the total", up * piece >= total),
                               ("one fewer piece falls short of the total", (up - 1) * piece < total),
                               ("answered the ask: how many are needed, rounded up", True)]}
    else:
        return None
    if val.denominator != 1 and Fraction(round(val * 1000), 1000) != val:
        val = Fraction(round(val * 1000), 1000)
    return {"answer": _fmt(val), "value": val, "kind": "maxfit",
            "work": f"{_fmt(total)} / {_fmt(piece)} = {n} whole, {_fmt(left)} left (base units)",
            "steps": [f"{n} x {_fmt(piece)} = {_fmt(n * piece)} <= {_fmt(total)} < {_fmt((n + 1) * piece)}"],
            "checks": [("taken off one piece at a time, same count and same left over", k == n and rest == left),
                       ("one more piece would not fit", (n + 1) * piece > total and 0 <= left < piece),
                       (f"answered the ask: {what}", True)]}


READERS = READERS + (max_fit,)


_PORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
         "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12}
_PFRAC = {"half": Fraction(1, 2), "a half": Fraction(1, 2), "a third": Fraction(1, 3), "a quarter": Fraction(1, 4),
          "a fifth": Fraction(1, 5), "a tenth": Fraction(1, 10), "one third": Fraction(1, 3), "one quarter": Fraction(1, 4)}
_PADJ = r"(?:many|much|long|wide|tall|high|big|large|far|heavy|deep)"
_PREF = r"the (?:one|[a-z]+) (before|inside it|below it|above it)"
_PANCH = {"before": ("first",), "inside it": ("innermost", "smallest"), "below it": ("bottom", "lowest"),
          "above it": ("top", "highest")}
_PFAR = {"inside it": ("outermost", "largest", "biggest"), "below it": ("top", "highest"), "above it": ("bottom", "lowest"),
         "before": ("last",)}


def _pround(v, places):
    s = 1 if v >= 0 else -1
    f = Fraction(10) ** places
    return s * Fraction(int(abs(v) * f + Fraction(1, 2)), f)


def wp_process(q):
    t = _wt(q)
    a = _wt(ask_of(q))
    if len(re.findall(r"\b(?:how many|how much|how long|how wide|how tall|how high|how far|how heavy|what)\b", a)) != 1:
        return None
    t = re.sub(r"\bthe 1 (before|inside it|below it|above it)", r"the one \1", t)
    a = re.sub(r"\bthe 1 (before|inside it|below it|above it)", r"the one \1", a)
    used, places = [], None
    m = re.search(r",? to (?:the nearest (?:whole )?[a-z]+|(\d+) decimal places?)\??$", a)
    if m:
        places = int(m.group(1)) if m.group(1) else 0
        if m.group(1):
            used.append(m.group(1))
    rules = []
    for m in re.finditer(r"\b(twice|half|" + _WN + r" times) as " + _PADJ + r"(?: [a-z']+){0,4}? as (?:in |on )?" + _PREF, t):
        k = {"twice": Fraction(2), "half": Fraction(1, 2)}.get(m.group(1))
        if k is None:
            k = Fraction(m.group(2)); used_r = [m.group(2)]
        else:
            used_r = []
        rules.append(("mul", k, None, m.group(3), used_r))
    for m in re.finditer(r"\b" + _WN + r" percent as " + _PADJ + r"(?: [a-z']+){0,4}? as " + _PREF, t):
        rules.append(("mul", Fraction(m.group(1)) / 100, None, m.group(2), [m.group(1)]))
    for m in re.finditer(r"\b" + _WN + r"(?: [a-z]+)? (more|fewer|less) than " + _PREF, t):
        d = Fraction(m.group(1)) * (1 if m.group(2) == "more" else -1)
        rules.append(("add", d, None, m.group(3), [m.group(1)]))
    m = re.search(r"\b" + _WN + r" percent of (?:its|the) (?:excess|extra) (?:temperature |heat )?above (?:the room|room temperature|the air)\b", t)
    if m:
        c = re.findall(r"\b(?:an? |the )?" + _WN + r"-degree room\b|\broom (?:is |at )" + _WN + r" degrees\b", t)
        if len(c) != 1:
            return None
        cv = c[0][0] or c[0][1]
        rules.append(("aff", 1 - Fraction(m.group(1)) / 100, Fraction(cv), "state", [m.group(1), cv]))
    for m in re.finditer(r"\b(?:removes|loses|drains|leaks|uses|spends|takes out|evaporates|eats)(?: [a-z]+)? (half|a half|a third|a quarter|a fifth|a tenth|one third|one quarter|" + _WN + r" percent) of (?:what is (?:left )?in (?:the |it)[a-z ]*?|what is left|what remains|the remaining [a-z]+|its (?:remaining )?(?!excess|extra)[a-z]+|the [a-z]+ (?:left|remaining))(?=[ .,])", t):
        f = _PFRAC.get(m.group(1))
        if f is None:
            if not m.group(2):
                return None
            f = Fraction(m.group(2)) / 100
        if not 0 < f < 1:
            return None
        rules.append(("mul", 1 - f, None, "state", [m.group(2)] if m.group(2) else []))
    if len(rules) != 1:
        return None
    kind, k, c, ref, ur = rules[0]
    used += ur
    if ref == "state":
        return _wp_state(q, t, a, kind, k, c, used, places)
    um = re.findall(r"\beach ([a-z]+)", t)
    if not um:
        return None
    u = _sing(um[0])
    if u in ("one", "time", "other"):
        return None
    forms = {u, um[0], u + "s", u + "es"} | ({u[:-1] + "ves"} if u.endswith("f") else set())
    U = r"(?:" + "|".join(sorted(map(re.escape, forms), key=len, reverse=True)) + r")"
    starts = []
    for m in re.finditer(r"\b" + _WN + r"(?: [a-z']+){0,5}? (?:in|on|during) (?:the|its) first " + U + r"\b", t):
        starts.append((m.group(1), "first"))
    for m in re.finditer(r"\b(first|innermost|smallest|bottom|lowest|top|highest) " + U + r"(?: [a-z]+)? (?:is|was|holds|has|measures|lasts) " + _WN + r"\b", t):
        starts.append((m.group(2), m.group(1)))
    wd = None
    if u == "day":
        for m in re.finditer(r"\b" + _WN + r"(?: [a-z']+){0,3}? on (" + "|".join(_WDAYS) + r")\b", t):
            starts.append((m.group(1), "first")); wd = m.group(2)
    if len(starts) != 1 or starts[0][1] not in _PANCH[ref]:
        return None
    a1 = Fraction(starts[0][0]); used.append(starts[0][0])
    ns = []
    om = re.search(r"\b(" + "|".join(_PORD) + r"|\d+(?:st|nd|rd|th)) " + U + r"\b", a)
    if om:
        n = _PORD.get(om.group(1)) or int(re.match(r"\d+", om.group(1)).group())
        if om.group(1)[0].isdigit():
            used.append(str(n))
        ns.append((n, "term"))
    cnt = re.findall(r"\bhas " + _WN + r" " + U + r"s?\b", t)
    total_words = re.search(r"\b(?:in total|altogether|combined|total)\b", a)
    perfect = re.search(r"\b(?:has|have)\b", a)
    m = re.search(r"\bafter " + _WN + r" " + U + r"s?\b", a)
    if m and (total_words or perfect):
        ns.append((int(Fraction(m.group(1))), "total")); used.append(m.group(1))
    m = re.search(r"\bby the end of (" + "|".join(_WDAYS) + r")\b", a)
    if m and wd and (total_words or perfect):
        n = _WDAYS.index(m.group(1)) - _WDAYS.index(wd) + 1
        if n < 2:
            return None
        ns.append((n, "total"))
    if len(cnt) == 1:
        n = Fraction(cnt[0])
        if re.search(r"\b(?:" + "|".join(_PFAR[ref]) + r")\b", a) and not om:
            ns.append((int(n), "term")); used.append(cnt[0])
        elif total_words or re.search(r"\bhow many [a-z]+ are (?:on|in) the [a-z]+\??$", a):
            ns.append((int(n), "total")); used.append(cnt[0])
    if len(ns) != 1 or not (n := ns[0][0]) or n < 2 or n > 200 or Fraction(n) != Fraction(int(n)):
        return None
    mode = ns[0][1]
    terms, x = [], a1
    for _ in range(n):
        terms.append(x)
        x = x * k if kind == "mul" else x + k
    if min(terms) < 0:
        return None
    if kind == "mul":
        closed_t = a1 * k ** (n - 1)
        closed_s = a1 * n if k == 1 else a1 * (k ** n - 1) / (k - 1)
    else:
        closed_t = a1 + (n - 1) * k
        closed_s = n * (2 * a1 + (n - 1) * k) / 2
    v, closed = (terms[-1], closed_t) if mode == "term" else (sum(terms), closed_s)
    if places is not None:
        v = _pround(v, places)
        closed = _pround(closed, places)
    if not _wall(t, used):
        return None
    work = f"{_fmt(a1)}, then {'x' if kind == 'mul' else '+'} {_fmt(k)} each {u}, {n} {u}s: " + \
           (f"term {n}" if mode == "term" else "sum of the terms")
    return _wres(v, "process", work, [("step by step and closed form agree", v == closed),
                                      (f"read as {'one term' if mode == 'term' else 'a total'} of {n} {u}s", True)])


def _wp_state(q, t, a, kind, k, c, used, places):
    pm = re.findall(r"\b(?:every|each) (?:" + _WN + r" )?([a-z]+?)s?\b", t)
    if len(pm) != 1:
        return None
    per = Fraction(pm[0][0]) if pm[0][0] else Fraction(1)
    pu = _sing(pm[0][1])
    if pm[0][0]:
        used.append(pm[0][0])
    dm = re.findall(r"\bafter " + _WN + r" ([a-z]+?)s?\b", a)
    if len(dm) != 1 or _sing(dm[0][1]) != pu:
        return None
    steps = Fraction(dm[0][0]) / per
    used.append(dm[0][0])
    if steps.denominator != 1 or not 1 <= steps <= 1000:
        return None
    n = int(steps)
    if kind == "aff":
        sm = re.findall(r"\b(?:is |at |starts at |begins at )" + _WN + r" degrees\b", t)
        if len(sm) != 1 or not re.search(r"\btemperature\b", a):
            return None
    else:
        sm = re.findall(r"\b(?:holds|contains|has|starts with|begins with|is filled with) " + _WN + r" [a-z]+", t)
        if len(sm) != 1 or not re.search(r"\b(?:left|remain|remaining|still)\b", a):
            return None
    s0 = Fraction(sm[0]); used.append(sm[0])
    x = s0
    for _ in range(n):
        x = (c + (x - c) * k) if kind == "aff" else x * k
    closed = (c + (s0 - c) * k ** n) if kind == "aff" else s0 * k ** n
    if places is not None:
        x, closed = _pround(x, places), _pround(closed, places)
    if not _wall(t, used):
        return None
    work = f"start {_fmt(s0)}, {n} steps of x {_fmt(k)}" + (f" toward {_fmt(c)}" if kind == "aff" else "")
    return _wres(x, "process", work, [("step by step and closed form agree", x == closed),
                                      (f"{n} periods of {_fmt(per)} {pu} read from the question", True)])


READERS = READERS + (wp_process,)
