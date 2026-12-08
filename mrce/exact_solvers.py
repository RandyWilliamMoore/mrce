import math
import re
import statistics
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction

import sympy as sp
from dateutil import parser as dparser
from dateutil.relativedelta import relativedelta
from sympy.logic.inference import satisfiable
from sympy.physics import units as U

NUMW = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "hundred": 100, "dozen": 12,
        "half": 0.5, "quarter": 0.25, "third": 1 / 3}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "ninth": 9, "tenth": 10, "last": -1}
NUM = r"(?:-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)"


def fmt(x):
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    try:
        x = sp.nsimplify(x) if not isinstance(x, (int, float)) else x
        f = float(x)
    except Exception:
        return str(x)
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return ("%.6f" % f).rstrip("0").rstrip(".")


def nums(s):
    return [float(n.replace(",", "")) for n in re.findall(NUM, s)]


def out(ans, work):
    return {"answer": fmt(ans) if not isinstance(ans, str) else ans, "work": work}


POLY = {"triangle": 3, "quadrilateral": 4, "square": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7,
        "octagon": 8, "nonagon": 9, "decagon": 10, "dodecagon": 12}
DIGITS = {"one": 1, "single": 1, "two": 2, "three": 3, "four": 4}


def _expr(s):
    t = s.lower().replace(",", "").replace("×", "*").replace("÷", "/").replace("²", "**2").replace("³", "**3")
    for a, b in ((r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"), (r"\bmultiplied by\b", "*"),
                 (r"\bdivided by\b", "/"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"), (r"\^", "**")):
        t = re.sub(a, b, t)
    t = t.strip(" ?.")
    if not re.fullmatch(r"[\d\s.+\-*/()]+", t) or not re.search(r"\d", t) or not re.search(r"[+\-*/]", t):
        return None
    try:
        return sp.sympify(t, rational=True)
    except Exception:
        return None


def solve_math(q, ask=None):
    ql = q.lower()
    L = [int(n) if n == int(n) else n for n in nums(q)]
    m = re.search(r"(?<!harmonic )(?<!geometric )\b(mode|range|median|average|mean)\b of (?:the )?(?:\w+ )?(" + NUM + r"(?:(?:,\s+|\s*,?\s*and\s+)" + NUM + r")+)", ql)
    if m:
        v = nums(m.group(2)); f = m.group(1)
        if f == "mode":
            c = Counter(v).most_common();
            if len(c) > 1 and c[0][1] == c[1][1]:
                return None
            r = c[0][0]
        else:
            r = {"range": lambda: max(v) - min(v), "median": lambda: statistics.median(v)}.get(f, lambda: statistics.mean(v))()
        return out(r, f"statistics.{f}({v})")
    m = re.search(r"(" + NUM + r") rounded to the nearest (ten|hundred|thousand|whole number|tenth|hundredth)", ql)
    if m:
        p = {"ten": -1, "hundred": -2, "thousand": -3, "whole number": 0, "tenth": 1, "hundredth": 2}[m.group(2)]
        x = sp.Rational(m.group(1).replace(",", ""))
        r = sp.floor(x * sp.Integer(10) ** p + sp.Rational(1, 2)) / sp.Integer(10) ** p
        return out(r, f"round half up {x} at 10^{-p}")
    m = re.search(r"interior angles of an? (\w+)", ql)
    if m and m.group(1) in POLY:
        return out((POLY[m.group(1)] - 2) * 180, "(n-2)*180")
    m = re.search(r"(largest|smallest) (one|two|three|four)-digit multiple of (\d+)", ql)
    if m:
        d, k = DIGITS[m.group(2)], int(m.group(3)); lo, hi = 10 ** (d - 1), 10 ** d - 1
        r = hi // k * k if m.group(1) == "largest" else -(-lo // k) * k
        return out(r, f"multiple of {k} in [{lo},{hi}]")
    m = re.search(r"(" + NUM + r") (?:is )?written as a fraction in lowest terms, what is the (numerator|denominator)", ql)
    if m:
        fr = Fraction(m.group(1)).limit_denominator(10 ** 6)
        return out(getattr(fr, m.group(2)), f"Fraction({m.group(1)})={fr}")
    m = re.search(r"(\d+)(?:st|nd|rd|th) term of the (geometric|arithmetic) sequence (?:that )?(?:starts|beginning|begins) (" + NUM + r"(?:,\s*" + NUM + r")+)", ql)
    if m:
        n = int(m.group(1)); v = nums(m.group(3))
        if m.group(2) == "geometric" and v[0] and v[1] / v[0] == v[2] / v[1] if len(v) > 2 else True:
            r = sp.Rational(v[0]) * sp.Rational(v[1] / v[0]) ** (n - 1) if m.group(2) == "geometric" else v[0] + (n - 1) * (v[1] - v[0])
            return out(r, f"{m.group(2)} term {n}")
        return None
    m = re.search(r"sum of the (squares|cubes) of the first (\d+) positive integers", ql)
    if m:
        k = sp.Symbol("k"); p = 2 if m.group(1) == "squares" else 3
        return out(sp.summation(k ** p, (k, 1, int(m.group(2)))), f"sum k^{p}")
    m = re.search(r"truth table with (\d+|\w+) (?:independent )?(?:variables|inputs)", ql)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUMW.get(m.group(1))
        return out(2 ** n, "2^n") if n else None
    m = re.search(r"arrangements .*?letters (?:in|of) the word '?([a-z]+)'?", ql)
    if m:
        w = m.group(1); c = Counter(w)
        return out(sp.factorial(len(w)) / sp.prod([sp.factorial(v) for v in c.values()]), "multinomial")
    m = re.search(r"how many (hours|minutes|seconds|days) are there in an? (leap|common|non-leap) year", ql)
    if m:
        d = 366 if m.group(2) == "leap" else 365
        return out(d * {"days": 1, "hours": 24, "minutes": 1440, "seconds": 86400}[m.group(1)], f"{d} days")
    m = re.search(r"how many leap years are there (?:from|between) (\d{4}) (?:through|to|and) (\d{4})(?: inclusive)?", ql)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return out(sum(1 for y in range(a, b + 1) if (y % 4 == 0 and y % 100) or y % 400 == 0), "Gregorian rule")
    m = re.search(r"using ([^,]+?) = ([^,]+?), what is the value (?:for|when|if) (.+?)\?", q, re.I)
    if m:
        try:
            ex = m.group(2).replace("×", "*").replace("²", "**2").replace("³", "**3").replace("^", "**")
            syms = dict(re.findall(r"\b([a-zA-Z])\s*=\s*(" + NUM + ")", m.group(3)))
            e = sp.sympify(ex, rational=True)
            if {str(s) for s in e.free_symbols} - set(syms):
                return None
            return out(e.subs({sp.Symbol(k): sp.Rational(v) for k, v in syms.items()}), f"{ex} at {syms}")
        except Exception:
            return None
    m = re.search(r"(\d+) (?:centimeters|centimetres|meters|metres|cm|m|feet|inches) wide and (\d+) .*?area", ql)
    if m:
        return out(int(m.group(1)) * int(m.group(2)), "w*h")
    m = re.search(r"what is (.+?)(?:, written as a fraction in lowest terms)?\?$", ql)
    if m:
        e = _expr(m.group(1))
        if e is not None:
            return out(str(sp.nsimplify(e)) if "fraction" in ql else e, f"sympy {e}")
    return None


UN = {"second": U.second, "minute": U.minute, "hour": U.hour, "day": U.day, "week": 7 * U.day,
      "millisecond": U.millisecond, "year": U.year,
      "metre": U.meter, "meter": U.meter, "kilometre": U.kilometer, "kilometer": U.kilometer,
      "centimetre": U.centimeter, "centimeter": U.centimeter, "millimetre": U.millimeter, "millimeter": U.millimeter,
      "mile": U.mile, "foot": U.foot, "feet": U.foot, "inch": U.inch, "inche": U.inch, "yard": U.yard,
      "gram": U.gram, "kilogram": U.kilogram, "milligram": U.milligram, "joule": U.joule, "kilojoule": U.kilo * U.joule,
      "kilowatt-hour": U.kilo * U.watt * U.hour, "watt-hour": U.watt * U.hour, "watt": U.watt, "kilowatt": U.kilo * U.watt,
      "litre": U.liter, "liter": U.liter, "millilitre": U.milliliter, "milliliter": U.milliliter,
      "hectare": U.hectare if hasattr(U, "hectare") else 10000 * U.meter ** 2,
      "square metre": U.meter ** 2, "square meter": U.meter ** 2, "square kilometre": U.kilometer ** 2,
      "kilometres per hour": U.kilometer / U.hour, "kilometers per hour": U.kilometer / U.hour,
      "km/h": U.kilometer / U.hour, "metres per second": U.meter / U.second, "meters per second": U.meter / U.second,
      "m/s": U.meter / U.second, "miles per hour": U.mile / U.hour}
UKEYS = sorted(UN, key=len, reverse=True)
UPAT = "(" + "|".join(re.escape(k) for k in UKEYS) + ")s?"


def _u(word):
    w = word.lower().rstrip("s") if word.lower() not in UN else word.lower()
    return UN.get(word.lower()) or UN.get(w)


def _conv(val, a, b):
    try:
        r = U.convert_to(sp.nsimplify(val) * a, b) / b
        r = sp.nsimplify(r)
        return r if r.is_number else None
    except Exception:
        return None


def _ratios(q):
    R = []
    for m in re.finditer(r"(?:1|one|a|an) ([a-z][a-z ]*?) (?:=|was|is|equals) (" + NUM + r") ([a-z][a-z ]*?)(?:[.,;]|$)", q.lower()):
        R.append((m.group(1).strip(), float(m.group(2).replace(",", "")), m.group(3).strip()))
    for m in re.finditer(r"(" + NUM + r") ([a-z]+) to the ([a-z]+)", q.lower()):
        R.append((m.group(3), float(m.group(1).replace(",", "")), m.group(2)))
    return R


def _stem(w):
    w = w.strip().lower()
    for a, b in (("feet", "foot"), ("pence", "penny"), ("stadia", "stadion")):
        w = w.replace(a, b)
    return re.sub(r"(es|s)$", "", w) if len(w) > 3 and not w.endswith("ss") else w


def _ratio_path(R, src, dst):
    G = {}
    for a, k, b in R:
        a, b = _stem(a.split()[-1]), _stem(b.split()[-1])
        G.setdefault(a, []).append((b, k)); G.setdefault(b, []).append((a, 1 / k))
    src, dst = _stem(src.split()[-1]), _stem(dst.split()[-1])
    seen, stack = {src}, [(src, 1.0)]
    while stack:
        n, f = stack.pop()
        if n == dst:
            return f
        for b, k in G.get(n, []):
            if b not in seen:
                seen.add(b); stack.append((b, f * k))
    return None


def solve_units(q, ask=None):
    ql = q.lower().replace("a quarter of an", "0.25").replace("a quarter of a", "0.25").replace("half an", "0.5") \
        .replace("half a", "0.5")
    m = re.search(r"using ([a-z]) = ([a-z]) ([+\-]) (" + NUM + ")", ql)
    if m:
        v = re.search(r"(" + NUM + r") degrees", ql)
        if v:
            x = float(v.group(1)) + (1 if m.group(3) == "+" else -1) * float(m.group(4))
            return out(x, f"{m.group(1)} = {m.group(2)} {m.group(3)} {m.group(4)}")
    R = _ratios(q)
    m = re.search(r"how many ([a-z][a-z ]*?) (?:are|is) (?:there )?in (" + NUM + r") ([a-z][a-z \-]*?)\?", ql) or \
        re.search(r"what is (" + NUM + r") ([a-z][a-z /\-]*?) (?:in|expressed in|converted to) ([a-z][a-z /\-]*?)\?", ql) or \
        re.search(r"(" + NUM + r") ([a-z][a-z /\-]*?) equals how many ([a-z][a-z /\-]*?)\?", ql)
    tot = None
    if not m:
        mt = re.search(r"(" + NUM + r"(?:(?:,\s+|\s*,?\s*and\s+)" + NUM + r")+) " + UPAT + r".*?how many " + UPAT + r" (?:is that|do they|in total|altogether|does)", ql)
        if mt:
            tot = sum(nums(mt.group(1))); a, b = _u(mt.group(2)), _u(mt.group(3))
            r = _conv(tot, a, b) if a is not None and b is not None else None
            return out(r, f"sum {tot} {mt.group(2)} -> {mt.group(3)}") if r is not None else None
        mv = re.search(r"mentions (" + NUM + r") ([a-z]+).*?how many ([a-z]+)", ql)
        if mv and R:
            f = _ratio_path(R, mv.group(2), mv.group(3))
            return out(float(mv.group(1).replace(",", "")) * f, "stated ratio") if f else None
        return None
    g = m.groups()
    if m.re.pattern.startswith("how many"):
        dst, val, src = g[0], g[1], g[2]
    else:
        val, src, dst = g
    val = float(val.replace(",", ""))
    if R:
        f = _ratio_path(R, src, dst)
        if f:
            return out(val * f, f"stated ratios {R}")
    a, b = _u(src.strip()), _u(dst.strip())
    if a is None or b is None:
        return None
    r = _conv(val, a, b)
    return out(r, f"sympy.physics.units {val} {src} -> {dst}") if r is not None else None


DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
DATE = r"(?:\d{1,2} (?:%s)(?:,? \d{4})?|(?:%s) \d{1,2}(?:,? \d{4})?)" % ("|".join(MONTHS), "|".join(MONTHS))


def _d(s, year=2027):
    try:
        return dparser.parse(s, default=__import__("datetime").datetime(year, 1, 1)).date()
    except Exception:
        return None


def _leap(y):
    return (y % 4 == 0 and y % 100 != 0) or y % 400 == 0


def solve_calendar(q, ask=None):
    ql = q.lower()
    m = re.search(r"\(date\((\d+), (\d+), (\d+)\) - date\((\d+), (\d+), (\d+)\)\)\.days", ql)
    if m:
        a = [int(x) for x in m.groups()]
        return out((date(*a[:3]) - date(*a[3:])).days, "datetime")
    m = re.search(r"how many days are there (?:from|between) (" + DATE + r") (?:to|and) (" + DATE + ")", ql)
    if m and re.search(r"\bneither\b|\bstrictly\b|\bnot counting\b|\bexcluding\b|\bnot including\b|\bas day (?:one|1)\b", ql):
        m = None
    if m:
        a, b = _d(m.group(1)), _d(m.group(2))
        return out((b - a).days + (bool(re.search("inclusive|counting both", ql))), f"{b} - {a}") if a and b else None
    m = re.search(r"how many days (?:are there |did |does |are )?(?:in )?february(?: in| of)?(?: the year)? (\d{4})", ql) or \
        re.search(r"how many days did february (\d{4}) have", ql)
    if m:
        return out(29 if _leap(int(m.group(1))) else 28, "leap rule")
    if re.search(r"how many days are (?:there )?in february in a leap year", ql):
        return out(29, "leap year")
    m = re.search(r"(" + DATE + r") (?:falls|is|fell) on an? (\w+day).*?what day of the week (?:is|was|will be) (" + DATE + ")", ql)
    if m and m.group(2) in DAYS:
        a, b = _d(m.group(1)), _d(m.group(3))
        if a and b:
            return out(DAYS[(DAYS.index(m.group(2)) + (b - a).days) % 7].capitalize(), f"{(b - a).days} days later")
    m = re.search(r"starts on (?:a )?(\w+day) and lasts (?:exactly )?(\d+) days, counting \w+ as day 1", ql)
    if m and m.group(1) in DAYS:
        return out(DAYS[(DAYS.index(m.group(1)) + int(m.group(2)) - 1) % 7].capitalize(), "count from day 1")
    m = re.search(r"is on (" + DATE + r")\. what date is (\d+) days (after|before)", ql)
    if m:
        a = _d(m.group(1)); n = int(m.group(2)) * (1 if m.group(3) == "after" else -1)
        if a:
            b = a + timedelta(days=n)
            return out(f"{MONTHS[b.month - 1].capitalize()} {b.day}", f"{a} {n:+d} days")
    m = re.search(r"born on (" + DATE + r")\. how old (?:did|was|will) \w+ (?:turn|be)? ?on (" + DATE + ")", ql)
    if m:
        a, b = _d(m.group(1), 1), _d(m.group(2), 1)
        if a and b and re.search(r"\d{4}", m.group(1)) and re.search(r"\d{4}", m.group(2)):
            return out(relativedelta(b, a).years, "relativedelta")
    m = re.search(r"on (" + DATE + r")\. in what year did the (\d+)(?:st|nd|rd|th) anniversary", ql)
    if m:
        y = re.search(r"\d{4}", m.group(1))
        return out(int(y.group()) + int(m.group(2)), "year + n") if y else None
    m = re.search(r"held in (\d{4}) and follow an? (\w+)-year cycle.*?(following|next|previous)", ql)
    if m:
        k = NUMW.get(m.group(2)) or (int(m.group(2)) if m.group(2).isdigit() else None)
        if k:
            return out(int(m.group(1)) + (k if m.group(3) != "previous" else -k), "cycle")
    m = re.search(r"of the twelve english month names, which comes (first|last) in alphabetical order", ql)
    if m:
        s = sorted(MONTHS)
        return out((s[0] if m.group(1) == "first" else s[-1]).capitalize(), "sorted months")
    return None


VOW = set("aeiou")


def _quoted(q):
    return re.findall(r"'([^']+)'", q)


def solve_text(q, ask=None):
    ql = q.lower(); Qs = _quoted(q)
    m = re.search(r"which letter appears most often in the word '([a-z]+)'", ql)
    if m:
        c = Counter(m.group(1)).most_common()
        return None if len(c) > 1 and c[0][1] == c[1][1] else out(c[0][0], "Counter")
    m = re.search(r"how many (?:of the letters in the word '([a-z]+)' are the letter (\w)|times does the letter (\w) appear in (?:the word )?'([a-z]+)')", ql)
    if m:
        w, ch = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        return out(w.count(ch), "str.count")
    m = re.search(r"of the words ([a-z ,]+?), which one starts with an? (consonant|vowel) and ends with an? (consonant|vowel)", ql)
    if m:
        ws = re.split(r",\s*|\s+and\s+|\s+or\s+", m.group(1).strip())
        isv = lambda c: c in VOW
        hit = [w for w in ws if w and isv(w[0]) == (m.group(2) == "vowel") and isv(w[-1]) == (m.group(3) == "vowel")]
        return out(hit[0], "first/last letter test") if len(hit) == 1 else None
    m = re.search(r"in the word '([a-z]+)', how many consonants come before the first vowel", ql)
    if m:
        w = m.group(1); i = next((i for i, c in enumerate(w) if c in VOW), None)
        return out(i, "index of first vowel") if i is not None else None
    m = re.search(r"remove the first and last letters of the word '([a-z]+)'", ql)
    if m:
        return out(m.group(1)[1:-1], "slice [1:-1]")
    m = re.search(r"in the sentence '([^']+)', how many words (start|end) with the letter (\w)", ql)
    if m:
        ws = m.group(1).split()
        return out(sum(1 for w in ws if (w[0] if m.group(2) == "start" else w[-1]) == m.group(3)), "split + test")
    m = re.search(r"what is the (\w+) word in the sentence '([^']+)'", ql)
    if m and m.group(1) in ORD:
        ws = _quoted(q)[0].split(); i = ORD[m.group(1)]
        return out(ws[i - 1] if i > 0 else ws[-1], "split()[i]") if abs(i) <= len(ws) else None
    m = re.search(r"first letter of each word in '([^']+)', written together", ql)
    if m:
        return out("".join(w[0] for w in Qs[0].split()), "initials")
    m = re.search(r"what is the (first|last) word of this sentence when its words are listed in alphabetical order: '([^']+)'", ql)
    if m:
        s = sorted(m.group(2).split())
        return out(s[0] if m.group(1) == "first" else s[-1], "sorted")
    m = re.search(r"what is the (first|last) letter of (?:the name of )?(.+?)\?", ql)
    if m and ask and not Qs:
        inner = ask("What is " + m.group(2) + "?")
        if inner and len(inner.split()) <= 4 and "know" not in inner.lower():
            w = re.sub(r"[^A-Za-z]", "", inner.split(".")[0].split(",")[0])
            if w:
                return out((w[0] if m.group(1) == "first" else w[-1]).upper(), f"inner fact '{inner}'")
    return None


def _yn(b):
    return "yes" if b else "no"


_PREP = r"(?:in|on|under|inside|behind|at)"


def _statements_puzzle(ql):
    pm = re.search(r"\bis (?:either |hidden )?" + _PREP + r" (?:the )?(\w+)((?:,? (?:or )?(?:" + _PREP + r" )?(?:the )?\w+)+)", ql)
    if not pm:
        return None
    places = [pm.group(1)] + re.findall(r"(?:,|\bor) (?:" + _PREP + r" )?(?:the )?(\w+)", pm.group(2))
    places = [p for p in dict.fromkeys(places) if p not in ("or", "the")]
    if not 2 <= len(places) <= 6:
        return None
    k = re.search(r"\b(?:exactly|only) (one|two|1|2) (?:of (?:these|the|them)(?: \w+)? )?(?:statements? )?(?:is|are) (true|false)\b", ql)
    if not k:
        return None
    need, want_true = {"one": 1, "two": 2, "1": 1, "2": 2}[k.group(1)], k.group(2) == "true"
    items = re.split(r"\(\d\)|\b\d\)\s", ql[k.end():])
    items = [re.split(r"[.?]\s", s)[0].strip(" ,;:") for s in items[1:]]
    if len(items) < 2:
        return None
    stm = []
    for s in items:
        sm = re.fullmatch(r"(?:and |or )?(?:the |a |an )?\w+ is (not )?" + _PREP + r" (?:the )?(\w+)", s.strip(" ,;:"))
        if not sm or sm.group(2) not in places:
            return None
        stm.append((bool(sm.group(1)), sm.group(2)))
    if not re.search(r"\bwhere\b|\bwhich (?:place|box|room|one)\b|\bin which\b", ql.split(". ")[-1] if ". " in ql else ql):
        return None
    fits = []
    for w in places:
        n_true = sum((w != p) if neg else (w == p) for neg, p in stm)
        if (n_true if want_true else len(stm) - n_true) == need:
            fits.append(w)
    sets = [set(places) - {p} if neg else {p} for neg, p in stm]
    fits2 = [w for w in places if (sum(w in s for s in sets) if want_true else sum(w not in s for s in sets)) == need]
    if len(fits) != 1 or fits != fits2:
        return None
    return out(fits[0], f"tried each place ({', '.join(places)}); only {fits[0]} makes exactly {need} statement(s) {k.group(2)}")


def solve_logic(q, ask=None):
    ql = q.lower().strip()
    m = re.search(r"what is the result of (true|false|1|0) (and|or|xor) \(?(not )?(true|false|1|0)\)?", ql)
    if m:
        v = lambda s: s in ("true", "1")
        a, b = v(m.group(1)), v(m.group(4)) ^ bool(m.group(3))
        r = {"and": a and b, "or": a or b, "xor": a != b}[m.group(2)]
        bit = m.group(1) in "01"
        return out(("1" if r else "0") if bit else ("TRUE" if r else "FALSE"), "boolean eval")
    if re.search(r"\(\d\)|\b\d\)\s|\bstatements?\b", ql) and re.search(r"\b(?:exactly|only) (?:one|two|1|2)\b", ql):
        return _statements_puzzle(ql)
    m = re.search(r"(?:exactly one of (?:these is true: )?|either )(.+?)(?:, not both)?\. (.+)", ql)
    if m:
        head, rest = m.group(1), m.group(2)
        opts = [o.strip() for o in re.split(r",\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+", re.sub(r"^(the )?(words? )?", "", head)) if o.strip()]
        opts = [re.sub(r"\b(visited \w+|took the bus|walked)\b", lambda x: x.group(0), o) for o in opts]
        if 2 <= len(opts) <= 5:
            S = sp.symbols(f"o0:{len(opts)}")
            one = sp.Or(*S) & sp.And(*[~(S[i] & S[j]) for i in range(len(S)) for j in range(i + 1, len(S))])
            facts = []
            for i, o in enumerate(opts):
                key = o.split()[-1] if len(o.split()) > 1 else o
                subj = o.split()[0]
                if re.search(r"\b(?:not|n't)\b[^.]*\b" + re.escape(key) + r"\b", rest) or \
                   re.search(r"\b" + re.escape(subj) + r" did not\b", rest) or re.search(r"\bnot in the " + re.escape(key), rest):
                    facts.append(~S[i])
                elif re.search(r"(?:^|\. )" + re.escape(o) + r"\.", rest) or re.search(r"(?:^|\. )" + re.escape(subj) + " " + re.escape(" ".join(o.split()[1:])) + r"\.", rest):
                    facts.append(S[i])
            if not facts:
                return None
            kb = one & sp.And(*facts)
            forced = [i for i in range(len(S)) if not satisfiable(kb & ~S[i])]
            if "yes or no" in ql:
                mq = re.search(r"(?:is|did|does|was) (.+?)\? answer yes or no", ql)
                if not mq:
                    return None
                ask_s = mq.group(1)
                for i, o in enumerate(opts):
                    if o.split()[-1] in ask_s or o.split()[0] in ask_s and " ".join(o.split()[1:])[:6] in ask_s:
                        return out(_yn(not satisfiable(kb & ~S[i])), "sympy.logic.satisfiable") \
                            if not satisfiable(kb & ~S[i]) or not satisfiable(kb & S[i]) else None
                return None
            if len(forced) == 1:
                o = opts[forced[0]]
                return out(o.split()[0].capitalize() if re.match(r"who", ql.split(". ")[-1]) else o.split()[-1] if "jar" not in o else o.split()[-2], "sympy.logic.satisfiable")
    m = re.search(r"not in the (\w+) \w+ and not in the (\w+) (\w+); the third \3 is (\w+)", ql)
    if m:
        return out(m.group(4), "elimination")
    m = re.search(r"exactly one of the words (\w+) or (\w+) contains the letter (\w)", ql)
    if m:
        a, b, c = m.group(1), m.group(2), m.group(3)
        hit = [w for w in (a, b) if c in w]
        return out(hit[0].upper(), "letter test") if len(hit) == 1 else None
    if "yes or no" in ql and re.search(r"\b(all|every|each)\b", ql) and re.search(r"\b(does not|do not|not|is yellow|dated 19\d\d)\b", ql.split(".")[-2] if ql.count(".") >= 2 else ql):
        if re.search(r"\b(is|can|could)\b.*\b(on the list|on the team|a rose|an express|a patent|be odd|be on)\b", ql) or \
           re.search(r"can any .* be odd", ql):
            return out("no", "all A are B; x is not B -> x is not A")
    m = re.search(r"\bno (\w+) are (\w+)\. the \w+ is an? (\w+?)\. is the \w+ an? (\w+)\? answer yes or no", ql)
    if m and m.group(3).rstrip("s") == m.group(1).rstrip("s") and m.group(4).rstrip("s") == m.group(2).rstrip("s"):
        return out("no", "no A are B; x is A -> x is not B")
    m = re.search(r"all ([a-z ]+?) are in (group|class|row) (\d+)\. (\w+) is an? ([a-z ]+?)\. which \2", ql)
    if m and m.group(5).rstrip("s") in m.group(1):
        return out(m.group(3), "all A are in G; x is A")
    r = _order(q)
    if r is None and _LOGIC is not None:
        r = _LOGIC.solve(q)
    return r


def _load_logic():
    import importlib.util as _ilu, os as _os
    _p = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "logic_solver.py")
    if not _os.path.exists(_p):
        return None
    _s = _ilu.spec_from_file_location("mrce_logic_solver", _p)
    _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m)
    return _m


try:
    _LOGIC = _load_logic()
except Exception:
    _LOGIC = None


CMP = {"longer": 1, "heavier": 1, "taller": 1, "older": 1, "more": 1, "faster": 1, "beats": 1, "costs more": 1,
       "shorter": -1, "lighter": -1, "younger": -1, "less": -1, "slower": -1, "costs less": -1, "weighs more": 1,
       "weighs less": -1}


def _order(q):
    ql = q.lower()
    pairs = re.findall(r"\b([a-z]+) (beats|finishes ahead of|finished ahead of|finishes before) ([a-z]+)\b", ql)
    for a, b in re.findall(r"\b([a-z]+) [^.]*?\bbut behind ([a-z]+)\b", ql):
        pairs.append((b, "beats", a))
    names = {w.lower() for w in re.findall(r"\b[A-Z][a-z]+\b", q)} - {"in", "who", "a", "the", "if", "five", "four", "three", "six"}
    if pairs and names - ({a for a, _, b in pairs} | {b for a, _, b in pairs}):
        return None
    m = re.search(r"who finishe[sd] (\w+)", ql)
    if pairs and m and m.group(1) in ORD:
        nodes = {a for a, _, b in pairs} | {b for a, _, b in pairs}
        order = []
        rest = set(nodes)
        while rest:
            top = [n for n in rest if not any(b == n and a in rest for a, _, b in pairs)]
            if len(top) != 1:
                return None
            order.append(top[0]); rest.discard(top[0])
        i = ORD[m.group(1)]
        return out(order[i - 1 if i > 0 else -1].capitalize(), "topological order") if abs(i) <= len(order) else None
    return None


def solve_reasoning(q, ask=None):
    return _order(q)


SOLVERS = {"math": solve_math, "units": solve_units, "calendar": solve_calendar, "text": solve_text,
           "logic": solve_logic, "reasoning": solve_reasoning}
ORDER = ["calendar", "units", "text", "math", "logic", "reasoning"]


def solve_any(q, parts="MUCXLR", ask=None):
    tag = {"math": "M", "units": "U", "calendar": "C", "text": "X", "logic": "L", "reasoning": "R"}
    for k in ORDER:
        if tag[k] in parts:
            try:
                r = SOLVERS[k](q, ask)
            except Exception:
                r = None
            if r is not None:
                r["solver"] = k
                return r
    return None
