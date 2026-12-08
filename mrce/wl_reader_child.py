import json
import os
import sys
import threading
import time

os.environ["MRCE_WL_CHILD"] = "0"
os.environ["MRCE_WL_IDLE_S"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
IDLE_S = float(os.environ.get("MRCE_WL_CHILD_IDLE_S", "150"))
_last = time.monotonic()


def _watch():
    while True:
        time.sleep(2.0)
        if IDLE_S > 0 and time.monotonic() - _last >= IDLE_S:
            os._exit(0)


def _send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    global _last
    threading.Thread(target=_watch, name="wl-child-idle-exit", daemon=True).start()
    import wiki_lookup as wl
    try:
        wl._load_model()
    except TimeoutError:
        _send({"err": "timeout"})
        return 3
    except Exception as e:
        _send({"err": "%s: %s" % (type(e).__name__, e)})
        return 2
    _send({"ready": True, "pid": os.getpid()})
    for line in sys.stdin:
        _last = time.monotonic()
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            _send(wl._qa_local(req["q"], req["c"], int(req.get("n", 20))))
        except Exception as e:
            _send({"err": "%s: %s" % (type(e).__name__, e)})
        _last = time.monotonic()
    return 0


if __name__ == "__main__":
    sys.exit(main())
