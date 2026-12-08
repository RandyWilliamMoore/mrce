import ast
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import threading
import time
from fractions import Fraction

WS = os.environ.get("MRCE_WORK") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "work")
PAL_PATH = os.path.join(WS, "scratch", "pal.py")
LEAN = os.path.join(os.path.expanduser("~"), ".elan", "bin", "lean.exe")
LEAN_DIR = os.path.join(WS, "scratch", "lean")
_pal = None
_lean_cache = {}


def _load_pal():
    global _pal
    if _pal is None and os.path.exists(PAL_PATH):
        s = importlib.util.spec_from_file_location("mrce_pal", PAL_PATH)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        _pal = m
    return _pal


def _frac(v):
    import sympy as sp
    v = sp.nsimplify(v)
    if not v.is_Rational:
        raise ValueError("not rational")
    return Fraction(int(v.p), int(v.q))


def steps_of(code, pal):
    import sympy as sp
    tree = pal._safe(code)
    if tree is None:
        return None
    env = dict(pal.FUNCS)
    steps = []

    def ev(n):
        if isinstance(n, ast.Constant):
            return sp.Rational(repr(n.value))
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
            return ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            if type(n.op) in ops:
                op = ops[type(n.op)]
                c = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
                steps.append((_frac(a), op, _frac(b), _frac(c)))
                return c
            if isinstance(n.op, ast.Pow) and b.is_Integer and 0 <= int(b) <= 12:
                c = sp.Integer(1)
                for _ in range(int(b)):
                    c2 = c * a
                    steps.append((_frac(c), "*", _frac(a), _frac(c2)))
                    c = c2
                return c
            fo = {ast.FloorDiv: "//", ast.Mod: "%"}.get(type(n.op))
            if fo and a.is_Integer and b.is_Integer and int(a) >= 0 and int(b) > 0:
                c = sp.Integer(int(a) // int(b) if fo == "//" else int(a) % int(b))
                steps.append((_frac(a), fo, _frac(b), _frac(c)))
                return c
            raise ValueError("op")
        if isinstance(n, ast.Call):
            return env[n.func.id](*[ev(x) for x in n.args])
        raise ValueError("node")

    for st in tree.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            env[st.targets[0].id] = ev(st.value)
        elif isinstance(st, ast.Expr):
            continue
        else:
            return None
    return steps


def lean_check(steps):
    if not os.path.exists(LEAN):
        return None
    lines = []
    for a, op, b, c in steps:
        an, ad, bn, bd, cn, cd = a.numerator, a.denominator, b.numerator, b.denominator, c.numerator, c.denominator
        if op == "+":
            e = f"({an}:Int) * {bd} * {cd} + {bn} * {ad} * {cd} = {cn} * {ad} * {bd}"
        elif op == "-":
            e = f"({an}:Int) * {bd} * {cd} - {bn} * {ad} * {cd} = {cn} * {ad} * {bd}"
        elif op == "*":
            e = f"({an}:Int) * {bn} * {cd} = {cn} * {ad} * {bd}"
        elif op in ("//", "%"):
            e = f"({an}:Int) {'/' if op == '//' else '%'} {bn} = {cn}"
        else:
            if bn == 0:
                return False
            e = f"({an}:Int) * {bd} * {cd} = {cn} * {ad} * {bn}"
        lines.append(f"example : {e} := by decide")
    src = "\n".join(lines) + "\n"
    h = hashlib.sha1(src.encode()).hexdigest()[:12]
    if h in _lean_cache:
        return _lean_cache[h]
    os.makedirs(LEAN_DIR, exist_ok=True)
    p = os.path.join(LEAN_DIR, "q_" + h + ".lean")
    with open(p, "w", encoding="utf-8") as f:
        f.write(src)
    r = None
    for limit in (60, 180):
        try:
            r = subprocess.run([LEAN, p], capture_output=True, text=True, timeout=limit, creationflags=0x08000000)
            break
        except subprocess.TimeoutExpired:
            continue
        except Exception:
            return None
    if r is None:
        return None
    _lean_cache[h] = r.returncode == 0
    return _lean_cache[h]


PLUG_ON = os.environ.get("MRCE_Q34A_PB", "0") == "1"
PLUG_CACHE = os.path.join(WS, "plug_cache.json")
_plug_cache = None
PLUG_SYS = ("You check a proposed answer to a word problem. x is the proposed answer to exactly what the question asks. "
            "Line 1: x = the value. Line 2: give x the name of exactly what the question asks, such as third_friend_pays = x. "
            "Then write a short Python program that starts from that name and rebuilds the numbers the story states (and any fact the "
            "story relies on, such as angles of a triangle adding to 180). Then set answer to the total mismatch: "
            "answer = abs(rebuilt1 - stated1) + abs(rebuilt2 - stated2). answer is 0 only if x fits every fact. "
            "Use only numbers, + - * / ** // %, abs(), round(), min(), max(), and variables. One step per line. No text.")
PLUG_SHOTS = [
    ('Tom has 3 times as many marbles as Ann. Together they have 48. How many marbles does Tom have? (x = 36)',
     "\n".join(['x = 36', 'tom_marbles = x', 'ann_marbles = tom_marbles / 3', 'total = tom_marbles + ann_marbles', 'answer = abs(total - 48)'])),
    ('A garden is 12 m long and 5 m wide. A fence goes around it twice. How many meters of fence are used? (x = 34)',
     "\n".join(['x = 34', 'fence_used = x', 'once_around = fence_used / 2', 'perimeter = 2 * (12 + 5)', 'answer = abs(once_around - perimeter)'])),
    ('Two boxes weigh 30 kg together. One weighs 4 kg more than the other. How heavy is the heavier box? (x = 17)',
     "\n".join(['x = 17', 'heavier_box = x', 'lighter_box = heavier_box - 4', 'total = heavier_box + lighter_box', 'answer = abs(total - 30)'])),
    ('A bag of 6 apples costs $4. How many dollars do 18 apples cost? (x = 12)',
     "\n".join(['x = 12', 'cost_of_18_apples = x', 'bags = 18 / 6', 'cost_per_bag = cost_of_18_apples / bags', 'answer = abs(cost_per_bag - 4)'])),
    ('The angles of a triangle are in the ratio 1:2:3. How many degrees is the smallest angle? (x = 30)',
     "\n".join(['x = 30', 'smallest_angle = x', 'one_part = smallest_angle / 1', 'angle_sum = one_part * (1 + 2 + 3)', 'answer = abs(angle_sum - 180)'])),
]
PLUG_VOTES = 3


def plug_back(q, answer):
    global _plug_cache
    pal = _load_pal()
    if pal is None:
        return None
    if _plug_cache is None:
        try:
            import json
            _plug_cache = json.load(open(PLUG_CACHE, encoding="utf-8"))
        except Exception:
            _plug_cache = {}
    key = f"{q}\n=> {answer}"
    if key in _plug_cache:
        return _plug_cache[key]["ok"]
    msgs = [{"role": "system", "content": PLUG_SYS}]
    for sq, sp_ in PLUG_SHOTS:
        msgs += [{"role": "user", "content": sq}, {"role": "assistant", "content": sp_}]
    msgs.append({"role": "user", "content": f"{q} (x = {answer})"})
    import re as _re
    with _use_lock:
        if not _acquire(pal):
            return None
        codes, fits, misses = _plug_votes(pal, msgs)
        _touch()
    ok = False if misses >= 2 and misses > fits else True if fits >= 2 else None
    _plug_cache[key] = {"ok": ok, "checks": codes}
    try:
        import json
        os.makedirs(os.path.dirname(PLUG_CACHE), exist_ok=True)
        tmp = PLUG_CACHE + ".part"
        json.dump(_plug_cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        os.replace(tmp, PLUG_CACHE)
    except Exception:
        pass
    return ok


def _plug_votes(pal, msgs):
    import re as _re
    codes, fits, misses = [], 0, 0
    for i in range(PLUG_VOTES):
        try:
            r = pal._model().create_chat_completion(messages=msgs, temperature=0.0 if i == 0 else 0.7, max_tokens=200,
                                                    seed=7 + i, stop=["\n\n\n"])
            code = r["choices"][0]["message"]["content"]
        except Exception:
            continue
        code = _re.sub(r"^```(?:python)?\s*|```\s*$", "", code.strip(), flags=_re.M)
        mis = pal.run_prog(code)
        codes.append({"code": code, "mismatch": None if mis is None else str(mis)})
        if mis is not None:
            fits += mis == 0; misses += mis != 0
        if os.environ.get("MRCE_Q34A_PB_ALL") != "1" and (fits >= 2 or misses >= 2):
            break
    return codes, fits, misses


_CLOCK_Q = re.compile(r"\bhow many times\b.*\b(hour)\b.*\b(minute)\b.*\bhands?\b|\bhow many times\b.*\b(minute)\b.*\b(hour)\b.*\bhands?\b",
                      re.I | re.S)
_CLOCK_KIND = [("right", re.compile(r"\bright angles?\b|\b90[- ]degrees?\b|\bperpendicular\b", re.I), 22),
               ("straight", re.compile(r"\bstraight line\b|\bopposite\b|\b180[- ]degrees?\b|\bpoint in opposite\b", re.I), 11),
               ("overlap", re.compile(r"\boverlap\w*|\bcoincide\w*|\bmeet\b|\bon top of each other\b|\bsame direction\b|\bline up\b", re.I), 11)]
_CLOCK_HOURS = re.compile(r"\b(\d+)[- ]hours?\b|\b(day|days)\b|\b(twelve|twenty[- ]four)[- ]hours?\b", re.I)


def clock_hands(q):
    if not _CLOCK_Q.search(q or "") or re.search(r"\bsecond hand\b|\bbetween\b|\bfrom \d|\bafter \d|\buntil\b", q, re.I):
        return None
    kinds = [(k, per12) for k, rx, per12 in _CLOCK_KIND if rx.search(q)]
    if len(kinds) != 1:
        return None
    hrs = set()
    for m in _CLOCK_HOURS.finditer(q):
        if m.group(1):
            hrs.add(int(m.group(1)))
        elif m.group(2):
            if m.group(2).lower() == "days":
                return None
            hrs.add(24)
        else:
            hrs.add(12 if m.group(3).lower() == "twelve" else 24)
    if len(hrs) != 1:
        return None
    h = hrs.pop()
    if h <= 0 or h % 12:
        return None
    n = kinds[0][1] * (h // 12)
    work = f"{kinds[0][0]}: {kinds[0][1]} per 12 hours (angle repeats every 12/11 hours); {h} hours = {h // 12} x 12 hours -> {n}"
    return {"answer": str(n), "work": work, "lean": "closed form (clock_hands spec)"}


LOAD_FREE_GB = float(os.environ.get("MRCE_WM_LOAD_FREE_GB", "5.5"))
_load_skips = 0


IDLE_S = float(os.environ.get("MRCE_WM_IDLE_S", "60"))
_use_lock = threading.RLock()
_last_use = 0.0
_unloads = 0
_idle_thread = None


def _touch():
    global _last_use
    _last_use = time.monotonic()


def unload():
    global _unloads
    pal = _pal
    if pal is None or getattr(pal, "_llm", None) is None:
        return False
    if not _use_lock.acquire(blocking=False):
        return False
    try:
        llm, pal._llm = pal._llm, None
        if llm is None:
            return False
        before = _mem_gb()
        try:
            llm.close()
        except Exception:
            pass
        del llm
        import gc
        gc.collect()
        _unloads += 1
        _log_unload(before, _mem_gb())
        return True
    finally:
        _use_lock.release()


def _mem_gb():
    try:
        import psutil
        m = psutil.Process().memory_full_info()
        return round(m.rss / 2 ** 30, 3), round(m.private / 2 ** 30, 3)
    except Exception:
        return None, None


def _log_unload(before, after):
    try:
        import json
        row = {"name": "mrce word_math qwen2.5-3b", "ev": "unloaded", "unloads": _unloads,
               "rss_before": before[0], "rss_after": after[0], "private_before": before[1], "private_after": after[1],
               "t": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()}
        with open(os.path.join(WS, "data", "heavy_slot.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        pass


def _idle_loop():
    while True:
        time.sleep(min(5.0, max(0.5, IDLE_S / 4)))
        try:
            if IDLE_S > 0 and _pal is not None and getattr(_pal, "_llm", None) is not None \
                    and time.monotonic() - _last_use >= IDLE_S:
                unload()
        except Exception:
            pass


def _start_idle():
    global _idle_thread
    if IDLE_S > 0 and (_idle_thread is None or not _idle_thread.is_alive()):
        _idle_thread = threading.Thread(target=_idle_loop, name="mrce-wm-idle-unload", daemon=True)
        _idle_thread.start()


def _acquire(pal):
    global _load_skips
    if getattr(pal, "_llm", None) is not None:
        _touch()
        return True
    try:
        import psutil
        free = psutil.virtual_memory().available / 2 ** 30
    except Exception:
        free = 0.0
    if free < LOAD_FREE_GB:
        _load_skips += 1
        return False
    try:
        sys.path.insert(0, os.path.join(WS, "tools"))
        import heavy_slot
        with heavy_slot.slot("mrce word_math qwen2.5-3b", need_gb=LOAD_FREE_GB, wait_s=5, settle_max_s=30):
            pal._model()
    except Exception:
        _load_skips += 1
        return False
    _touch()
    _start_idle()
    return True


def _model_ready(pal, q):
    if getattr(pal, "_llm", None) is not None:
        _touch()
        return True
    try:
        if pal._cache is None:
            import json
            pal._cache = json.load(open(pal.CACHE, encoding="utf-8")) if os.path.exists(pal.CACHE) else {}
        if q in pal._cache:
            return True
    except Exception:
        pass
    return _acquire(pal)


def solve(q):
    got = clock_hands(q)
    if got is not None:
        return got
    pal = _load_pal()
    if pal is None:
        return None
    with _use_lock:
        if not _model_ready(pal, q):
            return None
        got = pal.solve(q)
        _touch()
    if not got:
        return None
    try:
        steps = steps_of(got["work"], pal)
    except Exception:
        steps = None
    if steps is None:
        return None
    if not steps:
        return dict(got, lean="no arithmetic step to prove")
    if lean_check(steps) is not True:
        return None
    if PLUG_ON and plug_back(q, got["answer"]) is False:
        return None
    return dict(got, lean=f"{len(steps)} steps proved")
