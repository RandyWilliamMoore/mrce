import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _engine(store):
    import engine as E
    os.makedirs(store, exist_ok=True)
    return E, E.MRCE(store, use_llm=False)


def bench(names, store):
    E, m = _engine(store)
    total_right = total_n = 0
    lines = []
    for name in names:
        tasks = E.load_tasks(name)
        b = E.bench_mrce(m, tasks)
        right = sum(1 for r in b["rows"] if r["ok"])
        total_right += right
        total_n += len(b["rows"])
        lines.append(f"{name}: {right}/{len(b['rows'])} right")
        for r in b["rows"]:
            if not r["ok"]:
                lines.append(f"    missed {r['id']}: {str(r['answer'])[:80]}")
    lines.append(f"all: {total_right}/{total_n} right")
    return total_right, total_n, lines


def main(argv=None):
    p = argparse.ArgumentParser(prog="mrce", description="MRCE: answers questions with rules, solvers and checked facts, "
                                "and says it does not know instead of guessing.")
    p.add_argument("--store", default=os.environ.get("MRCE_STORE") or os.path.join(os.path.expanduser("~"), ".mrce"),
                   help="folder for the engine's own state (default ~/.mrce)")
    sp = p.add_subparsers(dest="cmd")
    a = sp.add_parser("ask", help="ask one question")
    a.add_argument("question", nargs="+")
    b = sp.add_parser("bench", help="score the bundled fixed question sets")
    b.add_argument("sets", nargs="*", default=["core", "hard", "fresh"], choices=["core", "hard", "fresh"])
    args = p.parse_args(argv)
    if args.cmd == "ask":
        _, m = _engine(args.store)
        r = m.ask(" ".join(args.question), allow_llm=False)
        print(r.get("answer", ""))
        return 0
    if args.cmd == "bench":
        store = tempfile.mkdtemp(prefix="mrce_bench_")
        right, n, lines = bench(args.sets, store)
        print("\n".join(lines))
        return 0 if n else 1
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
