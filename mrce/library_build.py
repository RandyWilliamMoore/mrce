import bz2, html, os, re, sqlite3, sys, tarfile, time
import xml.etree.ElementTree as ET

ATTRIBUTION = """# MRCE library: sources and licenses

- **Simple English Wikipedia** (dump of {wiki_date}): article leads, cleaned and shortened. Text by Wikipedia's
  contributors, https://simple.wikipedia.org, under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)
  and the GFDL. This derived database is shared under the same CC BY-SA 4.0 license.
- **WordNet 3.0**, Princeton University, https://wordnet.princeton.edu. Its license is copied below, as it requires.

## WordNet 3.0 license

{wn_license}
"""


def _ram_ok():
    try:
        import psutil
        while psutil.virtual_memory().available < 1.05 * 1024 ** 3:
            time.sleep(2)
    except ImportError:
        pass


def new_db(path):
    if os.path.exists(path):
        os.remove(path)
    db = sqlite3.connect(path)
    db.executescript("""
        create table facts(id integer primary key, title text, text text, source text);
        create virtual table facts_fts using fts5(title, text, content='facts', content_rowid='id', tokenize='porter unicode61');
    """)
    return db


def add_rows(db, rows):
    db.executemany("insert into facts(title, text, source) values (?, ?, ?)", rows)


POS = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}


def wordnet(tar_path, db):
    rows, n, lic = [], 0, ""
    with tarfile.open(tar_path, "r:gz") as tf:
        files = {os.path.basename(m.name): m for m in tf.getmembers() if m.isfile()}
        if "LICENSE" in files:
            lic = tf.extractfile(files["LICENSE"]).read().decode("utf-8", "replace")
        for pos in POS:
            data = {}
            head = []
            for line in tf.extractfile(files[f"data.{pos}"]).read().decode("utf-8", "replace").splitlines():
                if line.startswith("  "):
                    head.append(re.sub(r"^\s+\d+\s?", "", line).rstrip())
                    continue
                if "|" not in line:
                    continue
                if not lic and head:
                    lic = "\n".join(head).strip()
                off, gloss = line.split(" ", 1)[0], line.split("|", 1)[1].strip()
                d = re.split(r';\s*"', gloss)[0].strip().rstrip(";").strip()
                f = line.split("|", 1)[0].split()
                names = [re.sub(r"\(.*?\)$", "", f[4 + 2 * i]).replace("_", " ") for i in range(int(f[3], 16))]
                if d:
                    data[off] = (d, names)
            for line in tf.extractfile(files[f"index.{pos}"]).read().decode("utf-8", "replace").splitlines():
                if line.startswith("  "):
                    continue
                f = line.split()
                lemma, p_cnt = f[0], int(f[3])
                offs = f[-int(f[2]):]
                word = lemma.replace("_", " ")
                for k, off in enumerate(offs[:2]):
                    if off in data:
                        d, names = data[off]
                        other = [x for x in names if x.lower() != word.lower()]
                        aka = f", also called {', '.join(other[:4])}," if other else ""
                        rows.append((word, f"{word[0].upper() + word[1:]}{aka} ({pos}{', sense ' + str(k + 1) if len(offs) > 1 else ''}) means {d}.", "WordNet 3.0"))
                if len(rows) >= 5000:
                    add_rows(db, rows); n += len(rows); rows = []; _ram_ok()
    add_rows(db, rows); n += len(rows)
    return n, lic


def _strip_nested(s, open_, close_):
    pat = re.compile(re.escape(open_) + r"(?:(?!" + re.escape(open_) + r"|" + re.escape(close_) + r").)*?" + re.escape(close_), re.S)
    for _ in range(20):
        s2 = pat.sub("", s)
        if s2 == s:
            break
        s = s2
    return s


_CONVERT = re.compile(r"\{\{\s*(?:convert|cvt)\s*\|\s*([\d.,]+)\s*\|\s*(?:([-–]|to|and)\s*\|\s*([\d.,]+)\s*\|\s*)?"
                      r"([^|}]+)[^{}]*\}\}", re.I)
_DATE = re.compile(r"\{\{\s*(?:birth date and age|birth date|death date and age|death date|start date|end date|"
                   r"birth-date|death-date|dda|bda)\s*\|(?:\s*(?:df|mf)\s*=\s*\w+\s*\|)?\s*(\d{3,4})\s*\|\s*(\d{1,2})"
                   r"\s*\|\s*(\d{1,2})[^{}]*\}\}", re.I)


def keep_numbers(t):
    t = _CONVERT.sub(lambda m: re.sub(r"\s+", " ", f"{m.group(1)} {m.group(2) or ''} {m.group(3) or ''} {m.group(4).strip()}"), t)
    return _DATE.sub(lambda m: f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}", t)


def clean_wikitext(t):
    t = keep_numbers(t)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = _strip_nested(t, "{{", "}}")
    t = _strip_nested(t, "{|", "|}")
    for _ in range(5):
        t2 = re.sub(r"\[\[(?:File|Image|Category|Media):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", t, flags=re.I)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"\[https?://[^\]]*\]", "", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t)


def lead(text):
    para = []
    for line in clean_wikitext(text).splitlines():
        s = line.strip()
        if not s:
            if para:
                break
            continue
        if s[0] in "=*#:;|!{}_" or s.lower().startswith(("thumb|", "see also")):
            if para:
                break
            continue
        para.append(s)
    s = " ".join(para)
    s = re.sub(r"\s?\((?:\s*(?:from|or|also|meaning|born|listen|lit\.)?\s*[,;:]?\s*)*\)", "", s)
    s = re.sub(r"\s+([,.;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    out = ""
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", s)[:3]:
        if len(out) + len(sent) > 450 and out:
            break
        out = (out + " " + sent).strip()
    return out


def simplewiki(bz2_path, db):
    rows, n, ns_ok = [], 0, False
    with bz2.open(bz2_path, "rb") as f:
        it = ET.iterparse(f, events=("start", "end"))
        _, root = next(it)
        title = ns = text = None
        redirect = False
        for ev, el in it:
            tag = el.tag.rsplit("}", 1)[-1]
            if ev == "start":
                if tag == "page":
                    title, ns, text, redirect = None, None, None, False
                continue
            if tag == "title":
                title = el.text
            elif tag == "ns":
                ns = el.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                text = el.text or ""
            elif tag == "page":
                if ns == "0" and not redirect and title and text and not title.endswith("(disambiguation)"):
                    ld = lead(text)
                    if len(ld) >= 30 and not re.search(r"\b(may|can|could) (mean|refer to)\b", ld[:200]):
                        rows.append((title, ld, f"Simple English Wikipedia: {title}"))
                root.clear()
                if len(rows) >= 5000:
                    add_rows(db, rows); n += len(rows); rows = []; db.commit(); _ram_ok()
    add_rows(db, rows); n += len(rows)
    return n


def build(wn_tar, wiki_bz2, out):
    t0 = time.time()
    tmp = out + ".building"
    db = new_db(tmp)
    nw = 0
    if wiki_bz2:
        nw = simplewiki(wiki_bz2, db); db.commit()
        print(f"Simple English Wikipedia: {nw} article leads ({time.time() - t0:.0f} s)", flush=True)
    nn, lic = wordnet(wn_tar, db) if wn_tar else (0, "")
    db.commit()
    print(f"WordNet: {nn} word senses ({time.time() - t0:.0f} s)", flush=True)
    db.execute("insert into facts_fts(facts_fts) values ('rebuild')"); db.commit()
    db.execute("insert into facts_fts(facts_fts) values ('optimize')"); db.commit()
    db.execute("create index facts_title on facts(lower(title))"); db.commit()
    db.close()
    os.replace(tmp, out)
    m = re.search(r"(\d{8})", os.path.basename(wiki_bz2 or "")) if wiki_bz2 else None
    with open(os.path.join(os.path.dirname(out), "LICENSES.md"), "w", encoding="utf-8") as f:
        f.write(ATTRIBUTION.format(wiki_date=m.group(1) if m else "latest (see the build log)", wn_license=lic.strip() or "(not found in the download)"))
    print(f"Done: {nw + nn} facts in {out} ({os.path.getsize(out) / 1e6:.0f} MB, {time.time() - t0:.0f} s)", flush=True)
    return {"wiki": nw, "wordnet": nn, "mb": round(os.path.getsize(out) / 1e6), "s": round(time.time() - t0)}


if __name__ == "__main__":
    a = sys.argv[1:]
    build(a[0] or None, a[1] or None, a[2])
