import re
import datetime as _dt

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MO = "|".join(MONTHS)
_WD = "|".join(DAYS)
_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
         "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "a hundred": 100, "one hundred": 100}
_ORD = r"(?:st|nd|rd|th)?"
_DMY = re.compile(r"\b(?:(" + _WD + r"),?\s+)?(?:the\s+)?(\d{1,2})" + _ORD + r"\s+(?:of\s+)?(" + _MO + r")\s*,?\s+(\d{4})\b")
_MDY = re.compile(r"\b(?:(" + _WD + r"),?\s+)?(" + _MO + r")\s+(\d{1,2})" + _ORD + r"\s*,?\s+(\d{4})\b")


def _fmt(d):
    return f"{d.day} {MONTHS[d.month - 1].title()} {d.year}"


def _dates(low):
    out = []
    for rx, order in ((_DMY, "dmy"), (_MDY, "mdy")):
        for m in rx.finditer(low):
            wd = m.group(1)
            if order == "dmy":
                d, mo, y = int(m.group(2)), MONTHS.index(m.group(3)) + 1, int(m.group(4))
            else:
                mo, d, y = MONTHS.index(m.group(2)) + 1, int(m.group(3)), int(m.group(4))
            try:
                dt = _dt.date(y, mo, d)
            except ValueError:
                return None
            if wd and DAYS[dt.weekday()] != wd:
                return None
            out.append((m.start(), m.end(), dt))
    out.sort()
    for a, b in zip(out, out[1:]):
        if b[0] < a[1]:
            return None
    return out


def _num(s):
    s = s.strip()
    if s.isdigit():
        return int(s)
    return _NUMW.get(s)


def _walk(d0, d1):
    n, cur, step = 0, d0, (1 if d1 >= d0 else -1)
    while cur != d1:
        cur = _dt.date.fromordinal(cur.toordinal() + step)
        n += step
    return n


def _zeller(d):
    y, m, q = d.year, d.month, d.day
    if m < 3:
        m += 12
        y -= 1
    k, j = y % 100, y // 100
    h = (q + (13 * (m + 1)) // 5 + k + k // 4 + j // 4 + 5 * j) % 7
    return ["saturday", "sunday", "monday", "tuesday", "wednesday", "thursday", "friday"][h]


def _leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _mlen(y, m):
    return [31, 29 if _leap(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]


_NUMTOK = r"(\d{1,4}|" + "|".join(sorted(_NUMW, key=len, reverse=True)) + r")"


def _shift(low, ds):
    if len(ds) != 1:
        return None
    if not re.search(r"\b(?:what|which)\s+(?:calendar\s+)?(?:date|day and month)\b|\bon what (?:calendar )?date\b|"
                     r"\bgive the (?:day number and the month|date)\b|\bwhat is the date\b", low):
        return None
    d0 = ds[0][2]
    m = re.search(r"\b" + _NUMTOK + r"[\s-]+(days?|weeks?)\s+(after|later|before|earlier|from)\b", low)
    k = re.search(r"\b" + _NUMTOK + r"-(day|week)\s+\w+(?:\s+\w+)?\s+(?:starts|begins|started|began)\s+on\b.*?\b(?:its|the)\s+"
                  r"(final|last)\s+(day|week)\s+(?:begin|start)", low)
    if k:
        n, unit, part = _num(k.group(1)), k.group(2), k.group(4)
        if not n or unit != part:
            return None
        days = (n - 1) * (7 if unit == "week" else 1)
        how = f"+ {n - 1} {unit}s (its {part} {unit} begins {n - 1} {unit}s after the first)"
    elif m:
        n = _num(m.group(1))
        if n is None:
            return None
        if len(re.findall(r"\b\d+[\s-]+(?:days?|weeks?|months?|years?)\b", low)) > 1:
            return None
        if m.group(3) == "from" and not re.search(r"\bfrom\s+(?:the\s+)?(?:" + _WD + r",?\s+)?\d{1,2}" + _ORD + r"\s+(?:of\s+)?(?:"
                                                     + _MO + r")|\bfrom\s+(?:" + _MO + r")\s+\d", low):
            return None
        days = n * (7 if m.group(2).startswith("week") else 1) * (-1 if m.group(3) in ("before", "earlier") else 1)
        how = f"{'+' if days >= 0 else '-'}{abs(days)} days"
    else:
        return None
    if re.search(r"\b(?:business|working|week)\s*days?\b|\bweekdays?\b|\bexcluding\b|\bskipping\b|"
                 r"\b(?:\d+|a|an|one|two|three|four|six|twelve)\s+(?:calendar\s+)?(?:months?|years?)\b|\bmonthly\b|\byearly\b|\bannual", low):
        return None
    d1 = d0 + _dt.timedelta(days=days)
    walked = _walk(d0, d1)
    return {"answer": _fmt(d1), "work": f"{_fmt(d0)} {how} = {_fmt(d1)}",
            "checks": [("walked the calendar one day at a time, same date", walked == days)]}


def _span(low, ds):
    if len(ds) != 2 or not re.search(r"\bhow many\s+(?:whole\s+|full\s+|calendar\s+)?(days|weeks)\b", low):
        return None
    unit = re.search(r"\bhow many\s+(?:whole\s+|full\s+|calendar\s+)?(days|weeks)\b", low).group(1)
    if re.search(r"\b(?:business|working|week)\s*days\b|\bweekdays\b|\bweekends?\b|\bexcluding\s+(?:" + _WD + r")", low):
        return None
    a, b = ds[0][2], ds[1][2]
    n = (b - a).days
    if n <= 0:
        return None
    lo = low
    neither = re.search(r"\bstrictly between\b|\bcounting neither\b|\bnot counting either\b|\bexcluding both\b|"
                        r"\bneither (?:end|date|day)\b|\bnot including either\b", lo)
    both = re.search(r"\binclusive\b|\bcounting both\b|\bincluding both\b|\bboth (?:ends|dates|days) (?:included|counted)\b", lo)
    day1 = re.search(r"\bcounting\b[^.?]*?\bas day (?:one|1)\b[^.?]*?\b(?:stopping|ending|up to)\b[^.?]*?\bthe day before\b", lo)
    plain = re.search(r"\bfrom\b[^.?]*\bto\b|\bbetween\b[^.?]*\band\b|\bafter\b|\buntil\b|\btill\b", lo)
    if sum(bool(x) for x in (neither, both, day1)) > 1:
        return None
    if neither:
        v, how = n - 1, "counting neither end"
    elif both:
        v, how = n + 1, "counting both ends"
    elif day1:
        v, how = n, "first day counted, last day not"
    elif plain and not re.search(r"\bcounting\b|\bincluding\b|\bexcluding\b|\bnot counting\b", lo):
        v, how = n, "end minus start"
    else:
        return None
    walked = _walk(a, b) + (v - n)
    if unit == "weeks":
        if v % 7:
            return None
        return {"answer": str(v // 7), "work": f"{_fmt(a)} to {_fmt(b)}: {v} days {how} = {v // 7} weeks",
                "checks": [("walked the calendar one day at a time, same count", walked == v)]}
    return {"answer": str(v), "work": f"{_fmt(a)} to {_fmt(b)}: {n} days apart, {how} = {v}",
            "checks": [("walked the calendar one day at a time, same count", walked == v)]}


def _weekday(low, ds):
    if len(ds) != 1 or not re.search(r"\b(?:what|which)\s+(?:day of the week|weekday)\b|\bon what day of the week\b|"
                                     r"\bwhat day (?:was|is|will)\b", low):
        return None
    if re.search(r"\b\d+\s+(?:days?|weeks?|months?|years?)\b|\bafter\b|\bbefore\b|\blater\b", low):
        return None
    d = ds[0][2]
    w = DAYS[d.weekday()]
    return {"answer": w.title(), "work": f"{_fmt(d)} is a {w.title()}",
            "checks": [("Zeller's rule gives the same weekday", _zeller(d) == w)]}


def _daynum(low, ds):
    c = re.search(r"\bcounting\s+(?:the\s+)?(?:1(?:st)?\s+(?:of\s+)?january|january\s+1(?:st)?)(?:,?\s+(\d{4}))?\s+as\s+day\s+(?:1|one)\b", low)
    if c:
        ds = [x for x in ds if not (c.start() <= x[0] < c.end())]
    if len(ds) != 1:
        return None
    d = ds[0][2]
    if not (re.search(r"\bday (?:number|of the year)\b|\bwhich day of the year\b|\bday of year\b", low)):
        return None
    if not c and not re.search(r"\bday of the year\b|\bday of year\b", low):
        return None
    if c and c.group(1) and int(c.group(1)) != d.year:
        return None
    v = d.timetuple().tm_yday
    v2 = sum(_mlen(d.year, m) for m in range(1, d.month)) + d.day
    return {"answer": str(v), "work": f"{_fmt(d)} is day {v} of {d.year}",
            "checks": [("month lengths added by hand, same day number", v2 == v)]}


def _count_days(low, ds):
    if ds:
        return None
    m = re.search(r"\bhow many\s+(" + _WD + r"|weekdays|weekend days|week days)s?\b", low)
    if not m:
        return None
    y = re.search(r"\bin\s+(?:the\s+(?:calendar\s+)?year\s+)?(\d{4})\b", low)
    mm = re.search(r"\bin\s+(" + _MO + r")\s+(?:of\s+)?(\d{4})\b", low)
    if mm:
        yr, mo = int(mm.group(2)), MONTHS.index(mm.group(1)) + 1
        days = [_dt.date(yr, mo, d) for d in range(1, _mlen(yr, mo) + 1)]
        where = f"{mm.group(1).title()} {yr}"
    elif y:
        yr = int(y.group(1))
        days = [_dt.date(yr, 1, 1) + _dt.timedelta(i) for i in range(366 if _leap(yr) else 365)]
        where = str(yr)
    else:
        return None
    if len(re.findall(r"\b\d{4}\b", low)) != 1:
        return None
    k = m.group(1)
    if k in ("weekdays", "week days"):
        if not re.search(r"monday to friday|monday through friday|mon-fri|weekdays\b", low):
            return None
        want = set(DAYS[:5])
    elif k == "weekend days":
        want = {"saturday", "sunday"}
    else:
        want = {k}
    v = sum(1 for d in days if DAYS[d.weekday()] in want)
    v2 = sum(1 for d in days if _zeller(d) in want)
    return {"answer": str(v), "work": f"{v} {k} in {where}", "checks": [("Zeller's rule on every day, same count", v2 == v)]}


def _which_month(low, ds):
    if ds:
        return None
    m = re.search(r"\b(?:in\s+)?which month(?:s)? of (\d{4}) (?:does|do|did) the (\d{1,2})" + _ORD + r" fall on an? (" + _WD + r")\b", low)
    if m:
        yr, dd, wd = int(m.group(1)), int(m.group(2)), m.group(3)
        hits = [mo for mo in range(1, 13) if dd <= _mlen(yr, mo) and DAYS[_dt.date(yr, mo, dd).weekday()] == wd]
        hits2 = [mo for mo in range(1, 13) if dd <= _mlen(yr, mo) and _zeller(_dt.date(yr, mo, dd)) == wd]
        if len(hits) != 1:
            return None
        return {"answer": MONTHS[hits[0] - 1].title(), "work": f"the {dd}th is a {wd.title()} only in {MONTHS[hits[0] - 1].title()} {yr}",
                "checks": [("Zeller's rule on every month, same month", hits2 == hits)]}
    m = re.search(r"\b(first|last) month of (\d{4}) (?:that|to|which) (?:begins|starts) on an? (" + _WD + r")\b", low)
    if m:
        yr, wd = int(m.group(2)), m.group(3)
        hits = [mo for mo in range(1, 13) if DAYS[_dt.date(yr, mo, 1).weekday()] == wd]
        hits2 = [mo for mo in range(1, 13) if _zeller(_dt.date(yr, mo, 1)) == wd]
        if not hits:
            return None
        pick = hits[0] if m.group(1) == "first" else hits[-1]
        return {"answer": MONTHS[pick - 1].title(), "work": f"months of {yr} starting on a {wd.title()}: "
                + ", ".join(MONTHS[x - 1].title() for x in hits), "checks": [("Zeller's rule on every 1st, same months", hits2 == hits)]}
    return None


def _iso_week(low, ds):
    if len(ds) != 1 or not re.search(r"\biso\b[^.?]*\bweek\b|\bweek number\b[^.?]*\biso\b", low):
        return None
    d = ds[0][2]
    yr, wk, _ = d.isocalendar()
    th = d + _dt.timedelta(days=3 - d.weekday())
    wk2 = (th.timetuple().tm_yday - 1) // 7 + 1
    return {"answer": str(wk), "work": f"{_fmt(d)} is in ISO week {wk} of {yr}",
            "checks": [("counted from that week's Thursday, same week", wk2 == wk and th.year == yr)]}


ASKS = (_shift, _span, _weekday, _daynum, _count_days, _which_month, _iso_week)


def solve(q):
    if not isinstance(q, str) or len(q) > 400:
        return None
    low = re.sub(r"\s+", " ", q.lower().replace("’", "'")).strip()
    if not re.search(r"\b\d{4}\b", low):
        return None
    ds = _dates(low)
    if ds is None:
        return None
    hits = []
    for f in ASKS:
        try:
            r = f(low, ds)
        except (ValueError, OverflowError, IndexError, KeyError, TypeError):
            r = None
        if r:
            hits.append(r)
    if len(hits) != 1 or not all(ok for _, ok in hits[0]["checks"]):
        return None
    return hits[0]
