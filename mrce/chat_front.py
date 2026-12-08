import calendar
import json
import os
import re
import sqlite3

SIMPLE = os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), 'sources', 'simplewiki', 'wiki_fts.sqlite')


def on():
    return os.environ.get("MRCE_Q36V", "1") != "0"


_PREP_RE = re.compile(r"^\W*(of|in|for|at|from|about|on|with)\s+\S", re.I)
_THEM_RE = re.compile(r"^\W*(?:name|list|say|tell me|give me|what are|which are)\s+(?:them|those|they|these|them all|all of them)\W*$", re.I)
_LEAD_RE = re.compile(r"^\W*(?:what|which)\s+(?:are|is)\s+(?:the\s+)?|^\W*how many\s+|^\W*(?:name|list)\s+(?:the\s+)?", re.I)


def followup(q, prev):
    if not prev or not isinstance(prev, str):
        return None
    p = prev.strip().rstrip("?.! ")
    if not p:
        return None
    if _PREP_RE.match(q) and len(q.split()) <= 6 and not re.search(r"\b(what|which|who|whom|whose|when|where|why|how)\b", q, re.I):
        return p + " " + q.strip()
    if _THEM_RE.match(q):
        np = _LEAD_RE.sub("", p).strip()
        if np and len(np.split()) <= 6:
            return "name the " + re.sub(r"^the\s+", "", np, flags=re.I)
    return None


_HERE_RE = re.compile(r"^\W*(?:test(?:ing)?(?:\s+test(?:ing)?)*|ping|you there|are you there|anyone there|is this (?:thing )?(?:on|working)|"
                      r"is it working|can you hear me)\W*$", re.I)
_HELP_RE = re.compile(r"^\W*(?:what (?:do|should|can) i (?:do|ask|say|type)(?: here| now)?|what (?:can|should) i ask(?: you)?|"
                      r"how (?:does|do) (?:this|it|you) work|how do i use (?:this|you))\W*$", re.I)
HELP = ("You can ask me math (5*7, five plus one), unit conversions, logic, Python code to run or write "
        "(hello world in python), facts (what is Nvidia), or the date and time. Teach me a fact as a sentence and I'll know it.")


def chat_line(q, prev):
    if _HERE_RE.match(q):
        return "I'm here and working. " + HELP
    if _HELP_RE.match(q):
        return HELP
    if re.fullmatch(r"\W*\?+\W*", q):
        if prev:
            return ("I didn't catch a question there. If it is about \"%s\", try it with more words, "
                    "as a full question." % prev.strip()[:120])
        return "What would you like to ask? " + HELP
    return None


_W1 = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
       "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
       "seventeen": 17, "eighteen": 18, "nineteen": 19}
_W10 = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_OPS = [(r"\bmultiplied by\b", "*"), (r"\bdivided by\b", "/"), (r"\bto the power of\b", "^"), (r"\bplus\b", "+"),
        (r"\bminus\b", "-"), (r"\btimes\b", "*"), (r"\bover\b", "/"), (r"\bsquared\b", "^2"), (r"\bcubed\b", "^3")]
_ASK_RE = re.compile(r"^\W*(?:what(?:'s| is)|how much is|calculate|compute|work out|solve)\s+", re.I)


def tables(workout=None):
    w1 = getattr(workout, "_W1", None) or _W1
    w10 = getattr(workout, "_W10", None) or _W10
    return w1, w10


def words_to_digits(t, workout=None):
    w1, w10 = tables(workout)
    toks = re.split(r"(\s+|-)", t)
    out, cur, n, pend = [], None, 0, ""

    def flush():
        nonlocal cur, pend
        if cur is not None:
            out.append(str(cur))
            cur = None
        out.append(pend)
        pend = ""
    for tok in toks:
        w = tok.lower()
        if w in w1 or w in w10:
            v = w1.get(w, w10.get(w))
            if cur is not None and not (cur % 100 in w10.values() and v < 10 or cur >= 100 and cur % 100 == 0):
                return t, 0
            cur = v if cur is None else cur + v
            pend = ""
            n += 1
        elif w in ("hundred", "thousand", "million") and cur is not None:
            cur *= {"hundred": 100, "thousand": 1000, "million": 10 ** 6}[w]
            pend = ""
            n += 1
        elif cur is not None and (not w.strip() or w == "-" or (w == "and" and cur >= 100)):
            pend += tok if not w.strip() else " "
        else:
            flush()
            out.append(tok)
    flush()
    return re.sub(r"\s+", " ", "".join(out)).strip(), n


def word_math(q, solve_math, workout=None):
    body = _ASK_RE.sub("", q.strip()).rstrip("?=. ")
    t, n = words_to_digits(body, workout)
    if not n:
        return None
    for pat, op in _OPS:
        t = re.sub(pat, op, t, flags=re.I)
    if not re.fullmatch(r"[\d\s+\-*/^().]+", t) or not re.search(r"\d\s*[+\-*/^]\s*\(?\d", t):
        return None
    got = solve_math(t)
    if not got or got.get("answer") in (None, ""):
        return None
    return {"answer": str(got["answer"]), "work": "read as %s; %s" % (t, got.get("work") or "")}


def letter_math(q):
    t = _ASK_RE.sub("", q.strip()).rstrip("?=. ")
    if len(t) > 60 or not re.fullmatch(r"[a-zA-Z\d\s+\-*/^().]+", t) or not re.search(r"[+\-*/^]", t):
        return None
    names = re.findall(r"[a-zA-Z]+", t)
    if not names or any(len(x) > 1 for x in names):
        return None
    if t[0].isupper() and all(x.islower() for x in names[1:]):
        t = t[0].lower() + t[1:]
        names[0] = names[0].lower()
    try:
        import sympy
        syms = {x: sympy.Symbol(x) for x in set(names)}
        e = sympy.sympify(t.replace("^", "**"), locals=syms, evaluate=True)
        s = sympy.simplify(e)
    except Exception:
        return None
    if not s.free_symbols:
        return None
    form = str(s).replace("**", "^")
    letters = " and ".join(sorted(str(x) for x in s.free_symbols))
    return {"answer": "%s (%s %s no values, so this is as simple as it gets)" % (form, letters, "have" if " and " in letters else "has"),
            "work": "SymPy simplify(%s) = %s" % (t, form)}


_CODE_WORD_RE = re.compile(r"\b(script|program|code|snippet)\b", re.I)
_OUTPUT_QUESTION_RE = re.compile(r"\bwhat\s+(?:is|are|gets?|will\s+be|would\s+be|value\s+is)\s+(?:printed|output|shown|displayed|returned)\b|"
                                 r"\bwhat\s+(?:does|do|did|will|would)\b[^.?!]*\b(?:print|output|show|display|return)\b|"
                                 r"\bwhat\s+(?:number|value|text|word|result)\s+(?:is|gets)\s+(?:printed|shown|output)\b", re.I)
_OTHER_LANG_RE = re.compile(r"\b(java|javascript|js|typescript|c\+\+|c#|rust|go|golang|ruby|php|kotlin|swift|bash|powershell|perl|lua)\b", re.I)


def code_ask(q):
    if not _CODE_WORD_RE.search(q) and not re.match(r"^\W*(write|make|create)\b", q, re.I):
        return None
    if pasted_chat(q) or len(q) > 300:
        return None
    if _OTHER_LANG_RE.search(q) and not re.search(r"\bpython\b", q, re.I):
        return None
    if _OUTPUT_QUESTION_RE.search(q):
        return None
    if re.search(r"\bhello,?\s*world\b", q, re.I):
        return "Hello, World!"
    m = re.search(r"\b(?:prints?|says?|outputs?|displays?|shows?)\s+(?:out\s+)?[\"'“](.+?)[\"'”]", q, re.I)
    if m:
        return m.group(1)
    m = re.search(r"\b(?:prints?|says?|outputs?|displays?)\s+(?:out\s+)?(?:the\s+(?:word|words|text|line)\s+)?(.+?)(?:\s+(?:in|using|with)\s+python)?\W*$", q, re.I)
    if m and len(m.group(1).split()) <= 8 and not re.search(r"[.?!]\s|\?", m.group(1)):
        return m.group(1)
    return None


def write_code(q, run_code):
    text = code_ask(q)
    if text is None:
        return None
    code = "print(%s)" % json.dumps(text, ensure_ascii=False)
    try:
        r = run_code("run: " + code)
    except Exception:
        return None
    if not r or r.get("rc") != 0 or (r.get("answer") or "").strip() != text:
        return None
    return {"answer": "```python\n%s\n```\nI ran it; it prints: %s" % (code, r["answer"]),
            "work": "wrote %s, ran it in the code box, output matched" % code}


_NAME_LEAD_RE = re.compile(r"^\W*(?:what(?:'s| is| are)|who(?:'s| is| was)|tell me about|what about)\s+", re.I)
_HQ_RE = re.compile(r"^\W*(?:where(?:'s| is)\s+)?(?:the\s+)?(.+?)(?:'s)?\s+(?:hq|headquarters|head office)\W*$|"
                    r"^\W*(?:where(?:'s| is)\s+)?(?:the\s+)?(?:hq|headquarters|head office)\s+of\s+(.+?)\W*$", re.I)
_OFFICE_RE = re.compile(r"^\W*who(?:'s| is)\s+(?:the\s+)?(?:current\s+)?(president|prime minister|vice president|chancellor|king|queen|pope|"
                        r"secretary-general|secretary general)(?:\s+(?:of|in)\s+(?:the\s+)?(.+?))?(?:\s+(?:now|today|right now))?\W*$", re.I)
_PLACE = {"usa": "United States", "us": "United States", "u.s.": "United States", "u.s.a.": "United States", "america": "United States",
          "united states of america": "United States", "uk": "United Kingdom", "britain": "United Kingdom",
          "great britain": "United Kingdom", "u.k.": "United Kingdom"}
_LIST_RE = re.compile(r"^\W*(?:name|list|say|tell me|give me|what are)\s+(?:all\s+)?(?:of\s+)?the\s+(days of the week|week ?days|"
                      r"months(?: of the year)?|month names|days)\W*$", re.I)
_SKIP = {"it", "this", "that", "they", "you", "me", "i", "we", "he", "she", "there", "here", "up", "new", "now", "time"}


def _lead(title):
    if not os.path.exists(SIMPLE) or not title or '"' in title:
        return None, None
    c = sqlite3.connect("file:%s?mode=ro" % SIMPLE, uri=True)
    try:
        rows = c.execute("select title, sec, text from paras where paras match ? order by rowid limit 40",
                         ('title:"%s"' % title,)).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        c.close()
    rows = [r for r in rows if r[0].lower() == title.lower()]
    if not rows:
        return None, None
    return rows[0][0], [r[2] for r in rows if not r[1]] or [rows[0][2]]


def _sentences(text, n):
    s = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return " ".join(s[:n])


_BARE_Q_RE = re.compile(r"^\W*(?:how|why|when|where|which|whose|whom|did|does|do|is|are|was|were|can|could|will|would|"
                        r"should|shall|has|have|had|am)\b", re.I)
_COMMON_LEAD_RE = re.compile(r"^\W*(?:[Aa]n?|[Tt]he)\s+[a-z]")
_WORK_LEAD_RE = re.compile(r"^[^.]{1,80}?\s(?:is|was|are|were)\s+(?:an?|the)\s+(?:[\w-]+\s+){0,6}?"
                           r"(?:song|single|album|film|movie|novel|book|play|musical|series|episode|game|poem|EP)\b", re.I)


def pasted_chat(q):
    return bool(re.search(r"(?m)^\s*(?:🤖\s*)?(?:Claude|You|Assistant|User)\s*:?\s*$", q)) or (q.count("\n") >= 2 and len(q) > 400)


def name_lookup(q):
    bare = not _NAME_LEAD_RE.match(q.strip())
    if bare and _BARE_Q_RE.match(q):
        return None
    x = _NAME_LEAD_RE.sub("", q.strip()).rstrip("?!. ")
    x = re.sub(r"^(?:the|a|an)\s+", "", x, flags=re.I)
    if not x or len(x.split()) > 4 or re.search(r"\d", x) or x.lower() in _SKIP:
        return None
    title, paras = _lead(x)
    if not title:
        return None
    if bare and (_COMMON_LEAD_RE.match(paras[0]) or _WORK_LEAD_RE.match(paras[0])):
        return None
    return {"answer": _sentences(paras[0], 2), "work": "Simple Wikipedia article '%s', first lines" % title,
            "source": "Simple Wikipedia: " + title}


def hq_rewrite(q):
    m = _HQ_RE.match(q.strip())
    if not m:
        return None
    x = (m.group(1) or m.group(2) or "").strip()
    if not x or len(x.split()) > 4:
        return None
    return "where is %s headquartered" % x


_OFFICE_SYN = {"king": ("king", "monarch"), "queen": ("queen", "monarch")}
_YEAR_RE = re.compile(r"\b(1[6-9]\d\d|20\d\d)\b")
_PRESENT_RE = re.compile(r"([A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3})\s*(?:\([^()]{1,20}\))?\s*[,(]?\s*(1[6-9]\d\d|20\d\d)\s*[\u2013\u2014-]\s*[Pp]resent\b")
_HOLDER_SHAPES = (r"(?i:\b(?:current|present|incumbent)\s+(?:\w+\s+){0,2}(?:%s)\s+(?:is|has\s+been|was)\s+(?:\w+\s+){0,2})[A-Z]",
                  r"[A-Z][\w.'-]*\b.{0,120}?\b(?i:(?:is|as|has\s+been)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}(?:and\s+)?(?:current|present|incumbent)\s+(?:%s))\b",
                  r"[A-Z][\w.'-]*,\s+the\s+(?i:(?:current|present|incumbent)\s+(?:%s))\b",
                  r"(?i:\bcurrently\s+(?:held|represented|led)\s+by\s+(?:\w+\s+)?)[A-Z]")


def _texts(title, limit=400):
    t, _ = _lead(title)
    if not t:
        return None, []
    c = sqlite3.connect("file:%s?mode=ro" % SIMPLE, uri=True)
    try:
        rows = c.execute("select title, text from paras where paras match ? order by rowid limit ?", ('title:"%s"' % t, limit)).fetchall()
    finally:
        c.close()
    return t, [r[1] for r in rows if r[0] == t]


def _holder_lines(texts, words, src):
    w = "|".join(re.escape(x) for x in words)
    out = []
    for tx in texts:
        for m in _PRESENT_RE.finditer(tx):
            if re.search(r"\b(?:%s)" % w, tx, re.I):
                out.append((int(m.group(2)), 3, "%s (since %s)." % (m.group(1).strip(), m.group(2)), src))
        for sn in re.split(r"(?<=[.!?])\s+(?=[A-Z])", tx):
            if len(sn) >= 300 or not re.search(r"\b(?:%s)\b" % w, sn, re.I):
                continue
            yrs = [int(y) for y in _YEAR_RE.findall(sn)]
            if any(re.search(p.replace("%s", w), sn) for p in _HOLDER_SHAPES):
                out.append((max(yrs or [0]), 2, sn.strip(), src))
            elif re.search(r"\bbecame\s+(?:the\s+)?(?:new\s+)?(?:%s)\b" % w, sn, re.I):
                out.append((max(yrs or [0]), 0, sn.strip(), src))
    return out


def office_holder(q):
    m = _OFFICE_RE.match(q.strip())
    if not m:
        return None
    office, place = m.group(1).lower(), (m.group(2) or "").strip().rstrip("?.! ")
    if not place:
        if office in ("pope", "secretary-general", "secretary general"):
            place = None
        else:
            return {"answer": "%s of which country? Ask like: who is the %s of the USA." % (office.capitalize(), office),
                    "work": "no country named", "ask_back": True}
    pl = _PLACE.get((place or "").lower(), place)
    words = _OFFICE_SYN.get(office, (office,))
    if pl:
        titles = []
        for w in (office,) + tuple(x for x in words if x != office):
            for th in ("the ", ""):
                titles += ["%s of %s%s" % (w, th, pl), "List of %ss of %s%s" % (w, th, pl)]
        if office in ("king", "queen"):
            titles += ["Monarchy of the %s" % pl, "Monarchy of %s" % pl]
    else:
        titles = [office]
    cands, seen = [], set()
    for title in titles:
        t, texts = _texts(title)
        if not t or t in seen:
            continue
        seen.add(t)
        cands += _holder_lines(texts, words, t)
    if pl:
        c = sqlite3.connect("file:%s?mode=ro" % SIMPLE, uri=True)
        try:
            for w in words:
                for th in ("the ", ""):
                    ph = "current %s of %s%s" % (w, th, pl)
                    for tt, tx in c.execute("select title, text from paras where paras match ? limit 30", ('"%s"' % ph.replace('"', ""),)):
                        for sn in re.split(r"(?<=[.!?])\s+(?=[A-Z])", tx):
                            if ph.lower() in sn.lower() and len(sn) < 300 and \
                                    any(re.search(p.replace("%s", re.escape(w)), sn) for p in _HOLDER_SHAPES[1:3]):
                                yrs = [int(y) for y in _YEAR_RE.findall(sn)]
                                cands.append((max(yrs or [0]), 2, sn.strip(), tt))
        except sqlite3.Error:
            pass
        finally:
            c.close()
    if not cands:
        return None
    yr, _, ans, src = max(cands, key=lambda x: (x[0], x[1]))
    return {"answer": ans, "work": "Simple Wikipedia article '%s', newest holder line (%s) of %d found"
            % (src, yr or "no year", len(cands)), "source": "Simple Wikipedia: " + src}


_HQ_WHERE_RE = re.compile(r"^\W*where\s+is\s+(?:the\s+)?(.+?)\s+(?:headquartered|based)\W*$", re.I)
_CO_RE = r"(?:\s+(?:Inc\.?|Computer|Corporation|Corp\.?|Company|Ltd\.?|Group))?"


def hq_lookup(q):
    m = _HQ_RE.match(q.strip())
    x = (m.group(1) or m.group(2)) if m else None
    if not x:
        m2 = _HQ_WHERE_RE.match(q.strip())
        x = m2.group(1) if m2 else None
    x = (x or "").strip()
    if not x or len(x.split()) > 4 or '"' in x:
        return None
    xr = re.escape(x)
    pats = [r"\bheadquarters of (?:the\s+)?%s%s\b" % (xr, _CO_RE), r"\b%s%s(?:'s)?\s+(?:is\s+)?headquarter(?:s|ed)\b" % (xr, _CO_RE)]
    best = None
    c = sqlite3.connect("file:%s?mode=ro" % SIMPLE, uri=True)
    try:
        for ph in ("headquarters of %s" % x, "%s headquarters" % x, "%s is headquartered" % x, "%s headquartered" % x):
            for tt, tx in c.execute("select title, text from paras where paras match ? limit 40", ('"%s"' % ph,)):
                ss = re.split(r"(?<=[.!?])\s+(?=[A-Z])", tx)
                for i, sn in enumerate(ss):
                    if len(sn) > 300 or not any(re.search(p, sn, re.I) for p in pats):
                        continue
                    ans = sn.strip()
                    if i + 1 < len(ss) and re.match(r"It\s+is\s+(?:in|located|based)\b", ss[i + 1]):
                        ans += " " + ss[i + 1].strip()
                    sc = (2 if re.search(r"\bin\s+[A-Z]", ans) else 0) + (1 if re.search(r"\bcorporate\b", ans, re.I) else 0) \
                        + (1 if re.search(r"%s\s+(?:Inc|Computer|Corporation|Corp)" % xr, ans, re.I) else 0)
                    if best is None or sc > best[0]:
                        best = (sc, ans, tt)
    except sqlite3.Error:
        return None
    finally:
        c.close()
    if not best or best[0] < 2:
        return None
    return {"answer": best[1], "work": "Simple Wikipedia article '%s', its headquarters line" % best[2],
            "source": "Simple Wikipedia: " + best[2]}


def name_list(q):
    m = _LIST_RE.match(q.strip())
    if not m:
        return None
    k = m.group(1).lower()
    if k.startswith("month"):
        names = list(calendar.month_name)[1:]
        return {"answer": ", ".join(names) + ".", "work": "Python calendar.month_name (12 months)"}
    names = list(calendar.day_name)
    return {"answer": ", ".join(names) + ".", "work": "Python calendar.day_name (7 days, Monday first)"}


def install(E):
    M = E.MRCE
    if getattr(M.ask, "_q36v_front", False):
        return
    before = M.ask

    def done(self, q, ans, mod, verified, work, src=None):
        import time as _t
        T0 = _t.perf_counter()
        trace = [{"stage": "4c Chat front", "ms": 0.0, "detail": work}]
        r = self._finish(q, ans, [{"source": src or mod, "line": None, "text": work}], mod, verified,
                         [{"check": work, "pass": verified}], trace, T0, [], [mod])
        if isinstance(r, dict):
            r = dict(r, work=work)
        return r

    def front_ask(self, q, *a, prev=None, **kw):
        if not on() or not isinstance(q, str) or pasted_chat(q):
            return before(self, q, *a, **kw)
        q0 = q.strip()
        fq = followup(q0, prev)
        q1 = fq or q0
        note = (" (read as: %s)" % fq) if fq else ""
        cl = chat_line(q1, prev)
        if cl:
            return done(self, q1, cl, "experts.chat", True, "chat line" + note)
        try:
            for mod, fn in (("solver.code_writer", lambda s: write_code(s, E.run_code)),
                            ("solver.math", lambda s: word_math(s, E.solve_math, getattr(E, "_WORKOUT", None))),
                            ("solver.sympy", letter_math),
                            ("experts.calendar", name_list),
                            ("solver.office", office_holder)):
                got = fn(q1)
                if got:
                    return done(self, q1, got["answer"], mod, not got.get("ask_back") and mod != "solver.office",
                                got["work"] + note, got.get("source"))
        except Exception:
            pass
        r = before(self, q1, *a, **kw)
        if isinstance(r, dict) and r.get("abstained"):
            try:
                hq = hq_rewrite(q1)
                if hq:
                    r2 = before(self, hq, *a, **kw)
                    if isinstance(r2, dict) and not r2.get("abstained"):
                        return dict(r2, work=("read as: %s; " % hq) + str(r2.get("work") or ""))
                got = hq_lookup(q1) or name_lookup(q1)
                if got:
                    return done(self, q1, got["answer"], "solver.wiki_title", False, got["work"] + note, got.get("source"))
            except Exception:
                pass
        if fq and isinstance(r, dict):
            r = dict(r, work="read as follow-up: %s; %s" % (fq, r.get("work") or ""))
        return r
    front_ask._q36v_front = True
    front_ask._q36v_before = before
    M.ask = front_ask
    M.takes_prev = True
