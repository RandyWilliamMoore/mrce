import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
def _find_rules_dir():
    return os.path.join(os.environ.get("MRCE_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"), "rules")


RULES_DIR = os.environ.get("MRCE_RULES_DIR") or _find_rules_dir()
REG = os.path.join(RULES_DIR, "registry.json")
LOG = os.path.join(RULES_DIR, "triage_log.jsonl")
CASES = os.path.join(RULES_DIR, "cases")
ABSTAIN_MODS = ("", "none", None)
_reg = None
_reg_mtime = None


def shape(q):
    ql = q.lower().strip()
    nums = len(re.findall(r"\d+(?:\.\d+)?", ql))
    if nums >= 2 and re.search(r"\bhow (many|much|old|far|long|fast)\b|\bwhat is the (total|average|cost|sum)\b", ql):
        return "word-math"
    if nums >= 1 and re.search(r"[\d)]\s*[-+*/x^]\s*[\d(]|\bsquare root\b|\bpercent\b|%", ql):
        return "math"
    if re.search(r"\b(all|every|no|some)\b.+\b(are|is|can)\b.+\?|\bif\b.+\bthen\b|\bexactly one\b|\bnot first\b", ql):
        return "logic"
    m = re.match(r"(who|when|where|which|why|how)\b", ql)
    if m:
        return m.group(1)
    if re.match(r"(what is|what are|what does|define)\b.{0,30}\b(mean|meaning)\b|^define\b|^what is an? \w+\??$", ql):
        return "definition"
    if re.match(r"(is|are|can|does|do|was|were|will|has|have)\b", ql):
        return "yes-no"
    if ql.startswith("what"):
        return "what"
    return "other"


def _load():
    global _reg, _reg_mtime
    m = os.path.getmtime(REG) if os.path.exists(REG) else None
    if _reg is None or m != _reg_mtime:
        _reg = json.load(open(REG, encoding="utf-8")) if m else {}
        _reg_mtime = m
    return _reg


def _save(reg):
    global _reg, _reg_mtime
    os.makedirs(RULES_DIR, exist_ok=True)
    tmp = REG + ".part"
    json.dump(reg, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, REG)
    _reg, _reg_mtime = reg, os.path.getmtime(REG)


def _log(row):
    os.makedirs(RULES_DIR, exist_ok=True)
    row = dict(row, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _q(row):
    return row.get("q") or row["k"].rsplit("#", 1)[0]


def count_run(rows, set_name, tag):
    out = {}
    for r in rows:
        mod = r.get("mod") or r.get("module")
        if mod in ABSTAIN_MODS or r.get("abst") or r.get("abstained"):
            continue
        q = _q(r)
        c = out.setdefault(mod, {}).setdefault(shape(q), {"right": 0, "wrong": 0, "misses": []})
        if r["ok"]:
            c["right"] += 1
        else:
            c["wrong"] += 1
            c["misses"].append({"q": q, "answer": r.get("a") or r.get("answer"), "set": set_name, "run": tag})
    return out


def triage(rows, set_name, tag, fixes=None):
    reg = _load()
    fixes = fixes or {}
    changes = []
    for rule, shapes in count_run(rows, set_name, tag).items():
        ent = reg.setdefault(rule, {"status": "active", "shapes": {}, "history": []})
        if ent["status"] == "archived":
            continue
        for sh, c in shapes.items():
            cell = ent["shapes"].setdefault(sh, {"state": "active", "right": 0, "wrong": 0, "set": set_name})
            if cell.get("run") == tag:
                continue
            before = (cell["state"], cell["wrong"])
            cell.update(right=c["right"], wrong=c["wrong"], set=set_name, run=tag)
            if c["wrong"] == 0:
                new = "active"
            else:
                os.makedirs(CASES, exist_ok=True)
                cp = os.path.join(CASES, re.sub(r"[^\w.-]", "_", f"{rule}__{sh}") + ".jsonl")
                have = set()
                if os.path.exists(cp):
                    have = {json.loads(x)["q"] for x in open(cp, encoding="utf-8") if x.strip()}
                with open(cp, "a", encoding="utf-8") as f:
                    for m in c["misses"]:
                        if m["q"] not in have:
                            f.write(json.dumps(m, ensure_ascii=False) + "\n")
                cell["cases"] = os.path.relpath(cp, RULES_DIR)
                fx = fixes.get(rule)
                if fx and fx.get("set") == set_name and fx["right_after"] > fx["right_before"]:
                    new = "active"
                    cell["fixed_by"] = fx["name"]
                elif before[0] == "active":
                    new = "fix"
                elif c["right"] == 0:
                    new = "narrow"
                elif c["wrong"] > c["right"]:
                    new = "rank_low"
                else:
                    new = "fix"
            if new != cell["state"]:
                changes.append({"rule": rule, "shape": sh, "from": cell["state"], "to": new,
                                "right": c["right"], "wrong": c["wrong"], "set": set_name, "run": tag})
            cell["state"] = new
        states = {c["state"] for c in ent["shapes"].values()}
        ent["status"] = "fix" if "fix" in states else ("narrowed" if states & {"narrow", "rank_low"} else "active")
    for ch in changes:
        reg[ch["rule"]]["history"].append(ch)
        _log(dict(ch, what="triage"))
    _save(reg)
    return changes


def allowed(rule, q):
    ent = _load().get(rule)
    if not ent:
        return True
    if ent.get("status") == "archived":
        return False
    return ent["shapes"].get(shape(q), {}).get("state") != "narrow"


def ranked_low(rule, q):
    ent = _load().get(rule)
    return bool(ent) and ent["shapes"].get(shape(q), {}).get("state") == "rank_low"


def scope_rule(rule_id, shapes, proof):
    reg = _load()
    ent = reg.setdefault(rule_id, {"status": "trial", "shapes": {}, "history": []})
    ent["kind"] = "route"
    ent["route_shapes"] = sorted(shapes)
    ent["history"].append({"what": "proposed", "proof": proof})
    _log({"what": "proposed", "rule": rule_id, "shapes": sorted(shapes), "proof": proof})
    _save(reg)


def keep_rule(rule_id, proof):
    reg = _load()
    reg[rule_id]["status"] = "active"
    reg[rule_id]["history"].append({"what": "kept", "proof": proof})
    _log({"what": "kept", "rule": rule_id, "proof": proof})
    _save(reg)


def reject_rule(rule_id, proof):
    reg = _load()
    reg[rule_id]["status"] = "rejected"
    reg[rule_id]["history"].append({"what": "rejected", "proof": proof})
    _log({"what": "rejected", "rule": rule_id, "proof": proof})
    _save(reg)


def route_first(q):
    return [r for r, e in _load().items() if e.get("kind") == "route" and e.get("status") == "active"
            and shape(q) in e.get("route_shapes", [])]


def archive(rule, replaced_by, proof):
    if not proof or proof.get("new_right", -1) <= proof.get("old_right", 0) or not proof.get("same_questions"):
        raise ValueError("archive needs a replacing rule that gets more right on the same questions")
    reg = _load()
    ent = reg.setdefault(rule, {"status": "active", "shapes": {}, "history": []})
    ent.update(status="archived", replaced_by=replaced_by)
    ent["history"].append({"what": "archived", "replaced_by": replaced_by, "proof": proof})
    _log({"what": "archived", "rule": rule, "replaced_by": replaced_by, "proof": proof})
    _save(reg)
