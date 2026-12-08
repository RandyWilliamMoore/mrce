import ast
import re
from fractions import Fraction


def fmt(x):
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, Fraction):
        x = int(x) if x.denominator == 1 else float(x)
    return str(x)


OK_NODES = (ast.Module, ast.Expr, ast.Expression, ast.Assign, ast.AugAssign, ast.BinOp, ast.UnaryOp, ast.Compare,
            ast.BoolOp, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Tuple, ast.List, ast.For, ast.Call,
            ast.operator, ast.unaryop, ast.cmpop, ast.boolop, ast.IfExp, ast.Subscript, ast.Slice)
OK_CALLS = {"print", "len", "abs", "min", "max", "sum", "range", "int", "str", "round"}


def _safe(src):
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if not isinstance(n, OK_NODES):
            raise ValueError(type(n).__name__)
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in OK_CALLS):
            raise ValueError("call")
        if isinstance(n, ast.Name) and n.id.startswith("_"):
            raise ValueError("name")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and abs(n.value) > 10 ** 6:
            raise ValueError("big")
    return tree


def _run(src):
    _safe(src)
    outl = []
    env = {"__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                            for k in OK_CALLS}}
    env["__builtins__"]["print"] = lambda *a: outl.append(" ".join(str(x) for x in a))
    exec(compile(src, "<expr>", "exec"), env)
    return outl


CONST = [(r"function (?:that )?has no return|no return statement", "None")]


def solve_code(q):
    if not re.search(r"(?i)\bpython\b|\bprint\(|\bscript\b", q):
        return None
    for pat, ans in CONST:
        if re.search(pat, q, re.I):
            return {"answer": ans, "work": "builtin fact: " + ans}
    m = re.search(r"(?i)runs (.+?), then repeats (.+?) exactly (\d+) times, then (print\(\w+\))", q)
    if m:
        src = f"{m.group(1)}\nfor _i in range({int(m.group(3))}):\n    {m.group(2)}\n{m.group(4)}"
        src = src.replace("_i", "i_")
        try:
            o = _run(src)
            return {"answer": o[-1], "work": src} if o else None
        except Exception:
            return None
    m = re.search(r"(?i)expression\s+(.+?)\s+(?:evaluate|print|return|give)", q)
    if m:
        expr = m.group(1).strip("`'\" ")
        try:
            o = _run(f"print({expr})")
            return {"answer": o[-1], "work": expr} if o else None
        except Exception:
            return None
    return None


def _next(s):
    n = len(s)
    if n < 4:
        return None
    rules = []
    d = [b - a for a, b in zip(s, s[1:])]
    if len(set(d)) == 1:
        rules.append((s[-1] + d[0], "add " + fmt(d[0])))
    d2 = [b - a for a, b in zip(d, d[1:])]
    if len(d2) >= 2 and len(set(d2)) == 1 and d2[0] != 0:
        rules.append((s[-1] + d[-1] + d2[0], "differences grow by " + fmt(d2[0])))
    if all(x != 0 for x in s):
        r = [Fraction(b) / Fraction(a) for a, b in zip(s, s[1:])]
        if len(set(r)) == 1 and r[0] != 1:
            rules.append((s[-1] * r[0], "times " + fmt(r[0])))
        rr = [b - a for a, b in zip(r, r[1:])]
        if len(set(rr)) == 1 and rr[0] != 0 and all(x.denominator == 1 for x in r):
            rules.append((s[-1] * (r[-1] + rr[0]), "multiplier grows by " + fmt(rr[0])))
    if all(s[i] == s[i - 1] + s[i - 2] for i in range(2, n)):
        rules.append((s[-1] + s[-2], "sum of the two before"))
    vals = {fmt(v) for v, _ in rules}
    if len(vals) != 1:
        return None
    return rules[0]


def solve_sequence(q):
    m = re.search(r"((?:-?\d+\s*,\s*){3,}-?\d+)\s*(?:,\s*\?|\.{3}|,?\s*(?:what|which))", q, re.I)
    if not m or re.search(r"(?i)atomic|month|year|day|letter", q):
        return None
    s = [Fraction(int(x)) for x in re.findall(r"-?\d+", m.group(1))]
    r = _next(s)
    return {"answer": fmt(r[0]), "work": r[1]} if r else None


PLURAL = {"mouse": "mice", "louse": "lice", "goose": "geese", "foot": "feet", "tooth": "teeth", "man": "men",
          "woman": "women", "child": "children", "ox": "oxen", "person": "people", "cactus": "cacti",
          "fungus": "fungi", "nucleus": "nuclei", "radius": "radii", "crisis": "crises", "analysis": "analyses",
          "thesis": "theses", "phenomenon": "phenomena", "criterion": "criteria", "datum": "data",
          "medium": "media", "bacterium": "bacteria", "sheep": "sheep", "deer": "deer", "fish": "fish",
          "moose": "moose", "knife": "knives", "wife": "wives", "life": "lives", "leaf": "leaves",
          "wolf": "wolves", "half": "halves", "calf": "calves", "loaf": "loaves", "potato": "potatoes",
          "tomato": "tomatoes", "hero": "heroes", "die": "dice", "index": "indices", "appendix": "appendices"}
VERBS = {"be": ("was", "been"), "begin": ("began", "begun"), "bite": ("bit", "bitten"), "blow": ("blew", "blown"),
         "break": ("broke", "broken"), "bring": ("brought", "brought"), "build": ("built", "built"),
         "buy": ("bought", "bought"), "catch": ("caught", "caught"), "choose": ("chose", "chosen"),
         "come": ("came", "come"), "do": ("did", "done"), "draw": ("drew", "drawn"), "drink": ("drank", "drunk"),
         "drive": ("drove", "driven"), "eat": ("ate", "eaten"), "fall": ("fell", "fallen"), "feel": ("felt", "felt"),
         "fight": ("fought", "fought"), "find": ("found", "found"), "fly": ("flew", "flown"),
         "forget": ("forgot", "forgotten"), "freeze": ("froze", "frozen"), "get": ("got", "gotten"),
         "give": ("gave", "given"), "go": ("went", "gone"), "grow": ("grew", "grown"), "hang": ("hung", "hung"),
         "have": ("had", "had"), "hear": ("heard", "heard"), "hide": ("hid", "hidden"), "hold": ("held", "held"),
         "keep": ("kept", "kept"), "know": ("knew", "known"), "lead": ("led", "led"), "leave": ("left", "left"),
         "lie": ("lay", "lain"), "lose": ("lost", "lost"), "make": ("made", "made"), "meet": ("met", "met"),
         "pay": ("paid", "paid"), "ride": ("rode", "ridden"), "ring": ("rang", "rung"), "rise": ("rose", "risen"),
         "run": ("ran", "run"), "say": ("said", "said"), "see": ("saw", "seen"), "sell": ("sold", "sold"),
         "send": ("sent", "sent"), "shake": ("shook", "shaken"), "shine": ("shone", "shone"),
         "shoot": ("shot", "shot"), "sing": ("sang", "sung"), "sink": ("sank", "sunk"), "sit": ("sat", "sat"),
         "sleep": ("slept", "slept"), "speak": ("spoke", "spoken"), "spend": ("spent", "spent"),
         "stand": ("stood", "stood"), "steal": ("stole", "stolen"), "swim": ("swam", "swum"),
         "take": ("took", "taken"), "teach": ("taught", "taught"), "tear": ("tore", "torn"),
         "tell": ("told", "told"), "think": ("thought", "thought"), "throw": ("threw", "thrown"),
         "wake": ("woke", "woken"), "wear": ("wore", "worn"), "win": ("won", "won"), "write": ("wrote", "written")}
OPP = [("ascend", "descend"), ("increase", "decrease"), ("arrive", "depart"), ("accept", "reject"),
       ("include", "exclude"), ("import", "export"), ("expand", "contract"), ("victory", "defeat"),
       ("ancient", "modern"), ("generous", "stingy"), ("visible", "invisible"), ("maximum", "minimum"),
       ("major", "minor"), ("permanent", "temporary"), ("artificial", "natural"), ("rough", "smooth"),
       ("shallow", "deep"), ("narrow", "wide"), ("hot", "cold"), ("asleep", "awake"), ("begin", "end"),
       ("brave", "cowardly"), ("difficult", "easy"), ("dark", "light"), ("empty", "full"), ("hard", "soft"),
       ("heavy", "light"), ("loud", "quiet"), ("rich", "poor"), ("strong", "weak"), ("success", "failure"),
       ("question", "answer"), ("entrance", "exit"), ("float", "sink"), ("push", "pull"), ("buy", "sell"),
       ("borrow", "lend"), ("inhale", "exhale"), ("north", "south"), ("east", "west"), ("above", "below"),
       ("before", "after"), ("always", "never"), ("dawn", "dusk"), ("friend", "enemy"), ("guilty", "innocent")]
OPPD = {**{a: b for a, b in OPP}, **{b: a for a, b in OPP}}
SILENT_START = {"kn": "k", "wr": "w", "gn": "g", "ps": "p", "pn": "p", "mn": "m"}


def _word(q):
    m = re.search(r"['\"‘’]([A-Za-z]+)['\"‘’]", q) or re.search(r"(?i)\b(?:word|verb|noun)\s+([a-z]+)\b", q) \
        or re.search(r"(?i)\bof\s+([a-z]+)\s*\?", q)
    return m.group(1).lower() if m else None


def solve_words(q):
    w = _word(q)
    if not w:
        return None
    low = q.lower()
    if "plural" in low and w in PLURAL:
        return {"answer": PLURAL[w], "work": "irregular plural table"}
    if "past participle" in low and w in VERBS:
        return {"answer": VERBS[w][1], "work": "irregular verb table"}
    if "past tense" in low and w in VERBS:
        return {"answer": VERBS[w][0], "work": "irregular verb table"}
    if re.search(r"opposite|antonym", low) and w in OPPD:
        return {"answer": OPPD[w], "work": "antonym table"}
    if "silent" in low and re.search(r"start|begin|first", low) and w[:2] in SILENT_START:
        return {"answer": SILENT_START[w[:2]], "work": "silent first letter pair " + w[:2]}
    return None


SMALL = {"K": solve_code, "Q": solve_sequence, "W": solve_words}


def solve_any(q):
    for k, f in (("code", solve_code), ("sequence", solve_sequence), ("words", solve_words)):
        try:
            r = f(q)
        except Exception:
            r = None
        if r is not None:
            r["solver"] = k
            return r
    return None
