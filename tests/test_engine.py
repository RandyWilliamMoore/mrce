import os, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mrce"))
os.environ["MRCE_LIBRARY"] = ""
import engine as E
OPTIONAL_MODULES = {"pal.py"}

D = tempfile.mkdtemp(prefix="mrce_test_")
results = []
def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))

m = E.MRCE(D, use_llm=False)
ask = lambda q: m.ask(q, allow_llm=False)
check("parser fits its seed set", m.parser.train_acc >= 0.9, m.parser.train_acc)
check("starts fast (under 5 s)", m.boot_ms < 5000, m.boot_ms)

b = E.bench_mrce(m, E.load_tasks())
check("benchmark: at least 90% right", b["score"] >= 0.9, [(r["id"], r["answer"][:60]) for r in b["rows"] if not r["ok"]])

for q, want, mod in [("whats 17 times 23", "391", "solver.math"), ("x^3 = 8", "x = 2", "solver.math"),
                     ("solve x^3 - 6x^2 + 11x - 6 = 0", "x = 1 or x = 2 or x = 3", "solver.math"),
                     ("convert 3 feet to inches", "36", "experts.units"), ("is A implies A always true", "tautology", "solver.logic"),
                     ("truth table for A xor B", "2 of 4", "solver.logic"), ("how tall is mount everest", "8,849", "knowledge"),
                     ("where is Tokyo", "Japan", "knowledge"), ("hello", "Hi", "experts.chat")]:
    r = ask(q)
    check(f"held-out: {q!r}", want in r["answer"] and r["module"] == mod, f"{r['module']}: {r['answer'][:80]}")

r = ask("what is the capital of Germany")
check("bug: unknown entity isn't answered with a look-alike fact (Ottawa)",
      (r["abstained"] or "Berlin" in r["answer"]) and "Ottawa" not in r["answer"], r["answer"])
check("bug: 10/0 says undefined", "undefined" in ask("what is 10/0")["answer"])
check("bug: crashing code reports the crash", "ZeroDivisionError" in ask("run: print(1/0)")["answer"])
r = ask("who invented the telephone")
check("no invented answer: the true inventor or I don't know (telephone)", r["abstained"] or "Bell" in r["answer"], r["answer"])
r = ask("who invented the zorblaxian quantum spoon of Vretmouth")
check("unknowns say I don't know (a made-up thing)", r["abstained"], r["answer"])

r1 = ask("What is 37 * 49?"); r2 = ask("what is 37*49")
check("cache: second ask (same words, other spacing) is a cache hit", r2["module"] == "cache" and r2["answer"] == r1["answer"], r2["module"])
check("cache: re-asking is faster than solving", r2["ms"] <= r1["ms"] * 2, (r1["ms"], r2["ms"]))
t = m.teach("The capital of Germany is Berlin.")
r = ask("what is the capital of Germany")
check("teach: new fact answered right away, with its source", "Berlin" in r["answer"] and r["sources"][0]["source"] == "taught.md", r["answer"])
check("teach: survives a restart (index rebuilt from docs)", "Berlin" in E.MRCE(D, use_llm=False).ask("capital of Germany?", allow_llm=False)["answer"])
r = ask("what is the capital of Germany")
check("feedback: 'wrong' drops it from the cache", m.feedback("what is the capital of Germany", False)["dropped_from_cache"])
m.store.cache["x"] = {"q": "what is the capital of Peru", "answer": "Ottawa", "sources": [], "module": "knowledge"}
m.teach("Lima is the capital of Peru.")
check("teach: clears stale cached answers it touches", "x" not in m.store.cache)

r = ask("is (P or Q) and not R satisfiable")
check("re-route: trace shows each module tried", "solver.logic" in r["tried"] and any(t["stage"].startswith("6 Verifier") for t in r["trace"]), r["tried"])

import datetime
r = ask("what day is it"); r2 = ask("what day is it")
check("bug: 'what day is it' reads the clock, never the cache", r["module"] == r2["module"] == "experts.now" and str(datetime.date.today().year) in r["answer"]
      and "Moon" not in r["answer"], r["answer"])
check("'what time is it' reads the clock", ask("what time is it")["module"] == "experts.now")
r = ask("where are we")
check("'where are we' says it can't see that (no Teach box)", r["abstained"] and "can't see" in r["answer"] and "Teach box" not in r["answer"], r["answer"])
r = ask("what is a day")
check("bug: one-word question needs a fact ABOUT the word, not one that mentions it", r["abstained"] or "Moon" not in r["answer"], r["answer"])
m.teach_answer("Where are we?", "We are at home.", "owner")
r = ask("where are we")
check("teach_answer: a taught answer comes back for the same question, even one with no searchable words", r["answer"] == "We are at home." and r["verified"], r["answer"])
m.teach_answer("who is my test friend", "Your test friend is Sam.", "helper")
check("…helper-taught answers are marked unverified", not ask("who is my test friend")["verified"])
check("…while 'what is photosynthesis' still answers", "Photosynthesis is" in ask("what is photosynthesis")["answer"])

import library_build as LB
LP = os.path.join(D, "lib.sqlite")
db = LB.new_db(LP)
LB.add_rows(db, [("Germany", "Germany is a country in Central Europe. Its capital is Berlin.", "Simple English Wikipedia: Germany"),
                 ("Berlin", "Berlin is the capital of Germany and its largest city.", "Simple English Wikipedia: Berlin"),
                 ("Neptune", "Neptune is the eighth planet from the Sun. It is the fourth-largest planet in the Solar System.", "Simple English Wikipedia: Neptune"),
                 ("Jupiter", "Jupiter is the largest planet in the Solar System.", "Simple English Wikipedia: Jupiter"),
                 ("Augustine Washington", "Augustine Washington was a planter. He was the father of George Washington, the first president of the United States.", "Simple English Wikipedia: Augustine Washington"),
                 ("Cook Islands", "The Cook Islands are 15 islands in the Pacific with 240 square kilometres of land.", "Simple English Wikipedia: Cook Islands"),
                 ("Telephone", "A telephone is a device for talking to people far away. Alexander Graham Bell invented the telephone in 1876.", "Simple English Wikipedia: Telephone"),
                 ("Moon", "The Moon is Earth's only natural satellite. It orbits the Earth about once every 27.3 days.", "Simple English Wikipedia: Moon"),
                 ("dog", "Dog (noun, sense 1) means a member of the genus Canis that has been domesticated by man since prehistoric times.", "WordNet 3.0")])
db.execute("insert into facts_fts(facts_fts) values ('rebuild')"); db.commit(); db.close()
os.environ["MRCE_LIBRARY"] = LP
D2 = tempfile.mkdtemp(prefix="mrce_test_lib_")
ml = E.MRCE(D2, use_llm=False)
askl = lambda q: ml.ask(q, allow_llm=False)
check("library: found and opened", ml.lib is not None and ml.lib.n == 9)
r = askl("What is the largest planet?")
check("library: 'largest planet' -> Jupiter, not Neptune's 'fourth-largest planet'", "Jupiter" in r["answer"], r["answer"])
r = askl("Who was the first president of the United States?")
check("library: an aside ('father of George Washington, the first president') doesn't answer", "Augustine" not in r["answer"], r["answer"])
r = askl("What is 15% of 240?")
check("library: computed beats looked up ('15% of 240' isn't the Cook Islands)", "36" in r["answer"] and "Cook" not in r["answer"], r["answer"])
r = askl("What is the capital of Germany?")
check("library: the lead that SAYS it answers ('Berlin is the capital of Germany'), cited", "Berlin is the capital" in r["answer"] and r["verified"]
      and "Wikipedia: Berlin" in r["sources"][0]["source"], (r["answer"], r["sources"][:1]))
r = askl("Who invented the telephone?")
check("library: 'who invented the telephone' now answers (Bell)", "Bell" in r["answer"] and r["verified"], r["answer"])
r = askl("what is a dog")
check("library: a WordNet sense answers a definition", "Canis" in r["answer"], r["answer"])
r = askl("what is a day")
check("library: 'what is a day' still won't cite the Moon's '27.3 days'", "Moon" not in r["answer"], r["answer"])
r = askl("What is the capital of Narnia?")
check("library: an unknown still says I don't know (no look-alike: Germany's capital)", r["abstained"], r["answer"])
os.environ["MRCE_LIBRARY"] = ""
shutil.rmtree(D2, ignore_errors=True)

check("acronym: 'random access memory' spells RAM with no inside letters", E.spell_cost("ram", "random access memory") == 0)
check("acronym: 'random' alone spells RAM only from inside letters (ranked below)", E.spell_cost("ram", "random") == 2)
check("acronym: DNA = DeoxyriboNucleic Acid, HTTP = HyperText Transfer Protocol",
      E.spells("dna", "deoxyribonucleic acid") and E.spells("http", "hypertext transfer protocol"))
check("acronym: 'of' may be skipped (FBI), a leading 'an' may not", E.spells("fbi", "federal bureau of investigation")
      and not E.spells("ai", "an artificial intelligence") and not E.spells("pc", "pc called"))
check("acronym: wrong words don't spell it", not E.spells("cpu", "central unit") and not E.spells("usb", "serial universal bus"))
check("acronym: 'what does love mean' is not an acronym question; 'What does LOL mean?' is",
      E.acronym_of("what does love mean") is None and E.acronym_of("What does LOL mean?") == "lol")
check("grader: a hyphen between letters is spelling ('random-access memory'), a minus sign is not",
      E.grade({"expect": "random access memory"}, "RAM stands for Random-access memory.", False)
      and E.grade({"expect": "-7"}, "It is -7.", False) and not E.grade({"expect": "3 5"}, "3-5", False))
check("grader: only the answer's head counts, not its explanation",
      not E.grade({"expect": "Fleming"}, "Howard Florey. (Florey isolated penicillin, which Fleming had found.)", False)
      and not E.grade({"expect": "Morocco"}, "African Country. (Marrakesh is a city in the African country of Morocco.)", False)
      and E.grade({"expect": "Mars"}, "Mars. (Mars is the fourth planet, after Mercury.)", False)
      and E.grade({"expect": "Thomson"}, "J. J. Thomson", False) and E.grade({"expect": "1000"}, "A millennium is 1000 years. It comes from Latin.", False))
check("context: 'what is step 2', 'what banner', 'so what is next', 'is not the agi app', 'why were those there' point at the chat",
      all(E.context_ref(x) for x in ("what is step 2", "what banner", "so what is next", "is not the agi app",
                                     "why were those there in the first place")))
check("context: stand-alone questions still go through ('what is a prime number', 'the planet that is red', 'Who wrote 1984?')",
      not any(E.context_ref(x) for x in ("What is a prime number?", "Which planet is the one that is red?", "Who wrote 1984?",
                                         "What is the capital of France?", "what is a dog")))
for q, want in [("convert binary 1111 to decimal", "15"), ("what is 100 in binary", "1100100"), ("what is 9 factorial", "362880"),
                ("what is the roman numeral MCMXC as a number", "1990"), ("what is 49 in roman numerals", "XLIX"),
                ("how many e's are in the word cheese", "3"), ("what is the range of 4, 19, 7 and 2", "17"),
                ("what is 29 mod 4", "1"), ("what day of the week was december 25, 2025", "Thursday"), ("reverse the word drawer", "reward")]:
    r = ask(q)
    check(f"numfn: {q!r}", r["answer"] == want and r["module"] == "solver.numfn" and r["verified"], f"{r['module']}: {r['answer'][:60]}")
check("numfn: a non-standard Roman numeral (IIII, VX) and a date that doesn't exist (February 30) aren't read",
      E.solve_numfn("what is the roman numeral IIII as a number") is None and E.solve_numfn("roman numeral VX") is None
      and E.solve_numfn("what day of the week was february 30, 2001") is None)
check("grader: an 'I don't know' never passes a question that has an answer (the T of don't)",
      not E.grade({"expect": "T"}, "I don't know that yet.", True) and not E.grade({"expect": "t"}, "it isn't there", False))
check("chat: a greeting word inside a question isn't small talk; real small talk still is",
      E.chat_expert('In Python, what does len("hello world") return?') is None and E.chat_expert("What is the Great Wall of China?") is None
      and E.chat_expert("hi, what is the capital of Peru") is None and E.chat_expert("thanks for the help") and E.chat_expert("good morning"))
r = ask('In Python, what does len("abc de") return?')
check("code: a question about a Python expression runs it", r["module"] == "solver.code" and r["answer"] == "6", f"{r['module']}: {r['answer']}")
check("code: a non-code 'in python' question or a risky expression isn't run",
      E.code_expr("In Python, what is a list?") is None and E.code_expr('In Python, what does __import__("os").getcwd() return?') is None)
import json

_p = m.ask("What is 7/8 written as a percent?", use_cache=False, allow_llm=False)
_f = m.ask("What is 0.25 as a fraction?", use_cache=False, allow_llm=False)
check("form: 'as a percent' answers in percent; a form no solver gives is never verified",
      _p["answer"].startswith("87.5%") and _p["verified"] and not (_f["verified"] and "/" not in _f["answer"]), _p["answer"] + " | " + _f["answer"][:60])
check("grade: a small count in words matches the digit, digits still win, 'one' isn't a count",
      E.grade({"expect": "4"}, "The human heart has four chambers.", False) and not E.grade({"expect": "4"}, "It has 3 or four parts", False)
      and not E.grade({"expect": "1"}, "one of them", False))
check("numbers: a count in words must be used ('Four friends share 3 pizzas')",
      not E.numbers_used("Four friends share 3 pizzas", "3*8")[0] and E.spelled_digits("5 dozen eggs and a dozen more") == "60 eggs and 12 more")
_u1 = m.ask("How many hours are in 2 days and 6 hours?", use_cache=False, allow_llm=False)
_u2 = m.ask("How many days are in 10 weeks plus 3 days?", use_cache=False, allow_llm=False)
check("units: a compound amount is summed, and a converter that drops a number is never verified",
      _u1["answer"].endswith("= 54 hours") and _u1["verified"] and not (_u2["verified"] and "73" not in _u2["answer"]),
      f"{_u1['answer']} | {_u2['answer']}")

_w = {q: m.ask(q, use_cache=False, allow_llm=False) for q in (
    "One hose fills a pool in 8 hours and another hose in 24 hours. Working together, how many hours do they take?",
    "Lee is 6 years younger than Max. Their ages add up to 40. How old is Lee?",
    "A number divided by 3, then decreased by 2, gives 5. What is the number?",
    "Half of a number plus 7 equals 19. What is the number?",
    "What day is it two days before the day after Friday?",
    "Pat finished behind Rob but ahead of Sue. Who finished last?")}
_wa = [_w[q]["answer"] for q in _w]
check("words5 + ordering + weekday chain: right and verified; 'half of a number' is never verified wrong",
      _wa[0].startswith("6") and _wa[1].startswith("17") and _wa[2].startswith("21") and _wa[4].startswith("Thursday") and _wa[5].startswith("Sue")
      and all(_w[q]["verified"] for i, q in enumerate(_w) if i != 3) and not (_w[list(_w)[3]]["verified"] and not _wa[3].startswith("24")),
      " | ".join(a[:20] for a in _wa))

_n = {q: m.ask(q, use_cache=False, allow_llm=False) for q in (
    "What is the 4th letter of the word 'planet'?",
    "Which letter comes 2 places after the letter X?",
    "How many diagonals does a hexagon have?",
    "What is the 7th prime number?",
    "What is the last digit of 3 to the power 5?",
    "It is 10:45. What time will it be in 1 hour and 30 minutes?",
    "A show starts at 22:50 and lasts 40 minutes. What time does it end?",
    "Which letter comes 3 places after the letter Y?",
    "What is the 9th letter of the word 'cat'?")}
_na = [_n[q]["answer"] for q in _n]
check("letters, number facts, clock without AM/PM: right and verified; past Z or past the word's end never verified",
      _na[:7] == ["n", "Z", "9", "17", "3", "12:15", "23:30"] and all(_n[q]["verified"] for q in list(_n)[:7])
      and not any(_n[q]["verified"] for q in list(_n)[7:]), " | ".join(a[:12] for a in _na))

_s = {q: m.ask(q, use_cache=False, allow_llm=False) for q in (
    "No owls are fish. Some birds are owls. Must some birds not be fish? Answer yes or no.",
    "All kites are toys. Some toys are red. Can it be that no kite is red? Answer yes or no.",
    "If the bell rings, the class ends. The class did not end. Did the bell ring? Answer yes or no.",
    "Every pilot holds a licence. Ada does not hold a licence. Is Ada a pilot? Answer yes or no.",
    "All dogs are pets. Must some dogs be pets? Answer yes or no.",
    "If the bell rings, the class ends. The class ends. Did the bell ring? Answer yes or no.",
    "Some apples are red. Some red things are cars. Are any apples cars? Answer yes or no.")}
_sa = [_s[q]["answer"] for q in _s]
check("syllogisms and if-then: settled ones right and verified; unsettled or import-dependent never verified",
      [a[:3] for a in _sa[:4]] == ["Yes", "Yes", "No", "No"] and all(_s[q]["verified"] for q in list(_s)[:4])
      and not any(_s[q]["verified"] for q in list(_s)[4:]), " | ".join(a[:12] for a in _sa))

_cv = [m.coverage(q, "The Nazca Lines are ancient geoglyphs in the Nazca Desert of southern Peru.")[0] for q in ("line by line", "nazca lines")]
check("one word inside a longer leading name isn't a match; the whole name is", _cv[0] == 0 and _cv[1] > 0, _cv)

_c = {q: m.ask(q, use_cache=False, allow_llm=False) for q in (
    "In Python, what does the expression 6 * 7 - 2 evaluate to?",
    "A script sets n = 4 and k = 3, then print(n ** k - 1). What is printed?",
    "After s = 'ab'; t = s * 2, what does print(len(t)) show?",
    "In Python, what does the expression undefined_thing + 1 evaluate to?",
    "What does print(foo_bar) show in Python?",
    "A script sets z = 2, then repeats z = z * z three times, then print(z). What is printed?",
    "Tower A is taller than Tower B, and Tower C is taller than Tower A. Which tower is the shortest?")}
_ca = [_c[q]["answer"] for q in _c]
_cl = list(_c)
check("code from prose: right and verified; crashes and loop wording never verified; labeled names order",
      _ca[0] == "40" and _ca[1] == "63" and _ca[2] == "4" and _ca[6] == "Tower B"
      and all(_c[q]["verified"] for q in _cl[:3] + _cl[6:]) and not any(_c[q]["verified"] for q in _cl[3:6])
      and m.ask("run: print(1/0)", use_cache=False, allow_llm=False)["verified"], " | ".join(a[:14] for a in _ca))

_tw = [m.coverage(q, "The next step after 3 is 4, and you go on then.")[0] for q in ("next", "yes do 1 then 3", "ok go on")]
check("chat turn words and option numbers cover nothing", _tw == [0.0, 0.0, 0.0], _tw)

_fw = {"Jo has 6 pens, loses 1, then doubles what she has left. How many pens does she have now?": "10",
       "A cook has 2 kg of rice and uses 250 g for each meal. How many meals can be made?": "8",
       "What is the remainder when 100 is divided by 7?": "2",
       "What is the sum of the infinite series 10 + 5 + 2.5 + and so on?": "20",
       "What is the name of the constant the ratio of Fibonacci numbers 1, 1, 2, 3, 5 approaches?": "golden ratio"}
_fr = {q: m.ask(q, use_cache=False, allow_llm=False) for q in _fw}
_fc = [m.ask(q, use_cache=False, allow_llm=False) for q in ("What is 999 times 12?", "Which number follows in the sequence 5, 10, 15, 20?")]
check("computed answers fit the ask: wrong ones never verified, plain ones still are",
      not [q for q, r in _fr.items() if r["verified"] and _fw[q] not in str(r["answer"])]
      and [c["answer"] for c in _fc] == ["11988", "25"] and all(c["verified"] for c in _fc),
      " | ".join(str(r["answer"])[:12] + ("*" if r["verified"] else "") for r in list(_fr.values()) + _fc))

_uq = {"How many metres are in 3.5 kilometres?": 3500, "How many decilitres are in 3 litres?": 30,
       "How many square feet are in 5 square yards?": 45, "How many US pints are in 3 US gallons?": 24,
       "How many meters are in 384,000 kilometers?": 384000000, "How many yards are in one furlong?": 220,
       "A beam in an old iron bridge is 12 feet long. How many inches is that?": 144,
       "A flight takes 3 hours and 20 minutes. How many minutes is that?": 200}
_un = ["A rope is 5 m long and is cut in half. How many cm is each piece?", "A speed of 10 metres per second equals how many kilometres per hour?",
       "How many imperial pints are in 2 imperial gallons?", "A box is 2 m long and 3 m wide. How many cm is that?"]
_ur = {q: E.convert_units(q) for q in _uq}
check("units: spellings, prefixes, square units and 'how many X is that' convert; cut/per/two-number ones don't",
      all(r and abs(r["value"] - _uq[q]) < 1e-6 for q, r in _ur.items()) and not any(E.convert_units(q) for q in _un),
      " | ".join(f"{q[:20]}={r and r['value']}" for q, r in _ur.items()))

_af = lambda q, p: all(ok for _, ok in E.ask_fit(q, p))
_ff = lambda q, r: all(ok for _, ok in E.fact_fit(q, r))
_sl = [not _af("What is the longest bone in the human body?", "The adult human body has 206 bones."),
       not _af("How many days are there in February in a leap year?", "February 10 is day 41 of the year, because January has 31 days."),
       _af("How tall is the tallest mountain?", "Mount Everest is the highest mountain above sea level, at 8,849 meters."),
       _af("How many years are in a millennium?", "A millennium is a time period of one thousand (1000) years."),
       _af("How many days are there in February in a leap year?", "In a leap year February has 29 days."),
       not _ff("Which alphabet is used to write the Russian language?", {"value": "Russian alphabet", "text": "The Russian alphabet is ..."}),
       _ff("Which alphabet is used to write the Russian language?", {"value": "Cyrillic", "text": "Russian is written in the Cyrillic alphabet."}),
       not _ff("You drive from the contiguous United States into Alaska by land. Which country must you pass through?",
               {"value": "Russia", "text": "It is in the northwest corner of North America near Asia (Russia)."}),
       _ff("Is the Moon or Earth bigger?", {"value": "Earth", "text": "Earth is bigger than the Moon."})]
check("answers fill the slot asked: superlative, count of the subject, no echo, frame in the source", all(_sl), _sl)
_k = [not _af("What is the longest river in South America?", "The longest mountain range in South America is the Andes."),
      _af("What is the longest river in South America?", "The Amazon is the longest river in South America."),
      _af("What is the hardest natural mineral on the Mohs scale?", "Diamond is the hardest natural mineral, rating 10 on the Mohs scale."),
      not _af("No stars are planets. The Sun is a star. Is the Sun a planet? Answer yes or no.",
              "Among the planets of the solar system, Neptune takes the longest to orbit the Sun."),
      _af("All palindromes read the same backwards. The word LEVEL is a palindrome. Does LEVEL read the same backwards?",
          "A palindrome is a word that reads the same backwards as forwards, such as LEVEL.")]
check("knowledge passage names the superlative's kind and the premises' linking term", all(_k), _k)

_k = [not _af("What is the SI unit of speed?", "The watt, the SI unit of power, is named after James Watt."),
      _af("What is the capital of Burkina Faso?", "Ouagadougou is the capital of Burkina Faso."),
      not _af("How many items are in a dozen?", "Two gross equals 288 items, because one gross is twelve dozen, or 144 items."),
      _af("How many years are in a century?", "A century is a period of one hundred years."),
      E._numbers_missing("How many minutes are in three quarters of an hour?", "Three and a half hours (3.5 hours) is 210 minutes.") == ["0.75"],
      E._numbers_missing("A hike takes 3 and a half hours. How many minutes?", "Three and a half hours (3.5 hours) is 210 minutes.") == [],
      E.MRCE.compose_target("How many minutes are in a full day?") is not None,
      E.grade({"q": "x", "expect": "100"}, "A century is a period of one hundred years.", False),
      not E.grade({"q": "x", "expect": "100"}, "two hundred years", False),
      not E.grade({"q": "x", "expect": "1000"}, "one hundred thousand", False)]
check("passage names the asked subject; fractions read; round number words graded", all(_k), _k)

_W = E._WORKOUT
_FAM = {
    "arith_phrase": ([("What is 6 factorial divided by 4 factorial?", "30"), ("What is two thirds of 81?", "54"),
                      ("What is the sum of the digits of 3 to the power 7?", "18"),
                      ("What is MMXIV minus XIV, as an ordinary number? (Roman numerals)", "2000"),
                      ("What is 120 divided by 8, then multiplied by 3?", "45"), ("What is the sum of the squares of 2, 3 and 6?", "49")],
                     ["What is the square of the river?", "What is 5 plus the number of moons?", "What is 7 percent of a day in minutes?"]),
    "number_facts": ([("How many positive divisors does 48 have?", "10"), ("What is the largest prime factor of 221?", "17"),
                      ("How many prime numbers are there between 10 and 30?", "6"),
                      ("What is the remainder when 3 to the power 5 is divided by 4?", "3"),
                      ("What is the decimal value of the binary number 11010?", "26"),
                      ("Eight teams each play every other team exactly once. How many games?", "28")],
                     ["How many divisors does a cat have?", "What is the only perfect square between 10 and 40?"]),
    "shapes": ([("How many edges does a pentagonal prism have?", "15"),
                ("A right triangle has legs of 8 and 15. How long is the hypotenuse?", "17"),
                ("What is the area of a triangle with side lengths 5, 5 and 6?", "12")],
               ["How many sides does a pentagonal prism have?", "A right triangle has legs of 2 and 3. How long is the hypotenuse?"]),
    "calendar_facts": ([("How many days are there in February 2100?", "28"),
                        ("On what day of the week does Christmas Day fall in 2030?", "Wednesday"),
                        ("How many Mondays are there in March 2027?", "5")],
                       ["How many years passed between 1066 and 1215 for a person born in 1050?", "Was the year 1200 a leap year?",
                        "How many days are in February?"]),
    "unit_words": ([("How many seconds are in three quarters of a minute?", "45"), ("How many years are in two and a half millennia?", "2500"),
                    ("How many bytes are in 2 kibibytes?", "2048")],
                   ["How many minutes are in a cat?", "How many grams are in 3 hours?"]),
}
for _fam, (_yes, _no) in _FAM.items():
    _f = getattr(_W, _fam)
    _bad = [(q, (_f(q) or {}).get("answer"), w) for q, w in _yes if (_f(q) or {}).get("answer") != w]
    _bad += [(q, (_f(q) or {}).get("answer"), "nothing") for q in _no if _f(q)]
    _bad += [(q, "check failed") for q, w in _yes if _f(q) and not all(p for _, p in _f(q)["checks"])]
    check(f"workout {_fam}: answers what it reads, second check passes, nothing when a part is not read", not _bad, _bad)

_FAM2 = {
    "wp_rate": ([("A pump moves 40 litres a minute for 3 hours. How many litres does it move?", "7200"),
                 ("A ship has 230 sailors. How many sailors are needed to crew 4 ships?", "920")],
                ["A pump moves 40 litres a minute for 3 hours but stops for 10 minutes. How many litres does it move?",
                 "A pump moves 40 litres a minute for 3 hours. How many buckets does it fill?"]),
    "wp_groups": ([("A hall has 9 rows with 11 chairs each, and 6 of the chairs are broken. How many chairs work?", "93"),
                   ("A farm has 4 pens of 12 sheep and 2 pens of 9 sheep. How many sheep are there in total?", "66")],
                  ["A hall has 9 rows with 11 chairs each. How many tables are there in total?",
                   "A hall has 9 rows with 11 chairs each, and 6 of the chairs are broken. How many chairs are there in total?"]),
    "wp_tally": ([("A team scores 5 goals worth 3 points each and 4 tries worth 2 points each. How many points does it score?", "23")],
                 ["A team scores 5 goals worth 3 points each and 4 tries worth 2 points each. How many goals were there?"]),
    "wp_unknown": ([("A number is tripled and then decreased by 4, giving 26. What is the number?", "10"),
                    ("Twice a number minus 5 equals 21. What is the number?", "13")],
                   ["A number is tripled and then decreased by 4, giving 26. What is 26 minus 4?",
                    "A number is squared and then decreased by 4, giving 21. What is the number?"]),
    "wp_parts": ([("Ann and Ben share 45 coins in the ratio 4 to 5. How many coins does Ben get?", "25"),
                  ("A mother is 36 and her son is 8. In how many years will the mother be three times as old as the son?", "6")],
                 ["Ann and Ben share 45 coins in the ratio 4 to 5. How many coins does Carl get?",
                  "Ann and Ben share 45 coins in the ratio 4 to 5. How many apples does Ben get?"]),
    "wp_motion": ([("Two cars 360 km apart drive toward each other at 50 km/h and 70 km/h. After how many hours do they meet?", "3")],
                  ["Two cars 360 km apart drive toward each other at 50 km/h and 70 km/h. How far apart are they after 1 hour?"]),
    "wp_leftover": ([("A lift carries at most 6 people. If 25 people are waiting, how many trips does it need?", "5")],
                    ["A lift carries at most 6 people. If 25 people are waiting, how many people ride in the last trip and how many trips?"]),
    "wp_money": ([("A shop buys a chair for $50 and sells it for $65. What is the profit as a percent of the cost?", "30")],
                 ["A shop buys a chair for $50 and sells it for $45. What is the profit as a percent of the cost?"]),
    "wp_series": ([("A hall has 10 seats in the first row, and each later row has 2 more seats than the row before. How many seats are in the 6th row?", "20")],
                  ["A hall has 10 seats in the first row, and each later row has 2 more seats than the row before. How many rows are there?"]),
    "wp_rect": ([("A yard is 9 m long and 6 m wide. How many metres of fencing are needed to go all the way around it?", "30")],
                ["A yard is 9 m long and 6 m wide. How many trees are in it?"]),
    "wp_story": ([("A bus has 40 seats. 25 people board at the first stop. At the second stop 5 get off and 12 get on. How many seats are empty now?", "8")],
                 ["A bus has 40 seats. 25 people board at the first stop. At the second stop 5 get off and 30 get on. How many seats are empty now?"]),
    "wp_named": ([("A quartet is a group of four. How many singers are in 6 quartets?", "24")],
                 ["A quartet is a group of four. How many singers are in 6 quartets and 2 trios?"]),
    "wp_ratio": ([("If 4 pens cost 60 cents, how many cents do 10 pens cost?", "150")],
                 ["If 4 pens cost 60 cents, how many cents do 10 books cost?"]),
}
for _fam, (_yes, _no) in _FAM2.items():
    _f = getattr(_W, _fam)
    _bad = [(q, (_f(q) or {}).get("answer"), w) for q, w in _yes if (_f(q) or {}).get("answer") != w]
    _bad += [(q, (_f(q) or {}).get("answer"), "nothing") for q in _no if _f(q)]
    _bad += [(q, "check failed") for q, w in _yes if _f(q) and not all(p for _, p in _f(q)["checks"])]
    check(f"workout {_fam}: answers the word-problem shape it reads, second check passes, nothing when it does not fit", not _bad, _bad)

_PYES = [("Mo has 5 apples. He gives away 2, then buys 4 more. How many apples does he have now?", "7"),
         ("A pizza is cut into 8 slices and 3 people each eat 2 slices. How many slices are left?", "2"),
         ("A tank holds 500 liters. 120 liters are used on Monday and 80 liters are used on Tuesday. How many liters remain?", "300"),
         ("A worker earns $15 per hour and works 8 hours a day for 5 days. How much money does the worker earn?", "600"),
         ("A car uses 6 liters of fuel per 100 km. How many liters does it use on a 450 km trip?", "27"),
         ("In ancient Athens, 1 talent was 60 minas and 1 mina was 100 drachmas. How many drachmas are in 2 talents?", "12000"),
         ("A pack has 10 pencils. Amy buys 3 packs and gives away 7 pencils. How many pencils does Amy have now?", "23"),
         ("A shop sold 125 shirts on Friday, 98 shirts on Saturday and 77 shirts on Sunday. How many shirts did it sell in total?", "300"),
         ("Pens cost $2 each. Lee buys 6 pens and 3 notebooks that cost $4 each. How much money does Lee spend?", "24"),
         ("A farmer has 12 cows. Each cow gives 8 liters of milk a day. How many liters of milk does the farmer get in a day?", "96"),
         ("A plane flies 800 km per hour. How many km does it fly in 30 minutes?", "400")]
_PNO = ["Three eggs placed together in one pot take 9 minutes to hard-boil. If six eggs fit in the same pot, how many minutes do they take?",
        "Tom has 3 sisters. Each sister has 2 brothers. How many sons do Tom's parents have?",
        "Ann has 12 marbles and Ben has 5 marbles. How many more marbles does Ann have than Ben?",
        "A box has 12 red balls and 8 blue balls. How many red balls and how many blue balls are there?",
        "There are 8 teams with 11 players on each team. 6 players are injured. How many players are not injured?",
        "Mia had 10 dollars. She earned 5 dollars and spent 3 dollars. How much money did she spend?",
        "A tree had 30 apples. 12 apples fell. How many apples are on the tree?",
        "A ferry carries 46 cars per trip and makes 9 trips, but on the last trip only 30 cars board. How many cars did it carry in total?",
        "A worker works 7 hours and 30 minutes a day for 5 days. How many minutes is that in total?",
        "Jen has 4 bags with 6 marbles in each bag. She loses 1 bag. How many marbles does she have?",
        "A jar has 50 candies. Kids took 3 candies each. How many candies are left?",
        "A rope is cut into 4 equal pieces with 3 cuts. How many cuts are needed to cut it into 10 equal pieces?"]
_bad = [(q, (_W.wp_parse(q) or {}).get("answer"), w) for q, w in _PYES if (_W.wp_parse(q) or {}).get("answer") != w]
_bad += [(q, (_W.wp_parse(q) or {}).get("answer"), "nothing") for q in _PNO if _W.wp_parse(q)]
_bad += [(q, "check failed") for q, w in _PYES if _W.wp_parse(q) and not all(p for _, p in _W.wp_parse(q)["checks"])]
check("workout wp_parse: one parser answers many wordings, second checks pass, nothing for tricks/two asks/unknown acts",
      not _bad, _bad)
_FYES = [("A rope is cut into 4 equal pieces with 3 cuts. How many cuts are needed to cut it into 10 equal pieces?", "9"),
         ("A log is cut into 6 pieces. How many cuts were made?", "5"),
         ("A fence 20 meters long has a post every 4 meters, including one at each end. How many posts are there?", "6")]
_FNO = ["A rope is cut into 5 pieces with 3 cuts. How many cuts are needed to cut it into 10 pieces?",
        "A ring of dough is cut into 6 pieces. How many cuts were made?",
        "A fence 20 meters long has a post every 4 meters. How many posts are there?"]
_bad = [(q, (_W.wp_fencepost(q) or {}).get("answer"), w) for q, w in _FYES if (_W.wp_fencepost(q) or {}).get("answer") != w]
_bad += [(q, (_W.wp_fencepost(q) or {}).get("answer"), "nothing") for q in _FNO if _W.wp_fencepost(q)]
_bad += [(q, "check failed") for q, w in _FYES if _W.wp_fencepost(q) and not all(p for _, p in _W.wp_fencepost(q)["checks"])]
_rope = "A rope is cut into 4 equal pieces with 3 cuts. How many cuts are needed to cut it into 10 equal pieces?"
_bad += [("unit_algebra still reads cuts/pieces as a rate", _W.unit_algebra(_rope)["answer"])] if _W.unit_algebra(_rope) else []
_bad += [] if (_W.solve_workout(_rope) or {}).get("answer") == "9" else [("solve_workout rope", (_W.solve_workout(_rope) or {}).get("answer"), "9")]
check("workout cuts/pieces and fence posts: one more of one than the other, never a straight rate (rope 9 not 8)",
      not _bad, _bad)

_RYES = [("Lu has 3 fewer stickers than Mo. Mo has 11 stickers. How many stickers does Lu have?", "8"),
         ("Sam has 20 cards. Sam has 6 more cards than Tia. How many cards does Tia have?", "14"),
         ("Cy is 30. Cy is 8 years older than Di. How old is Di?", "22"),
         ("Kai has twice as many marbles as Lu, and Lu has 3 fewer than Mo. Mo has 11. How many marbles does Kai have?", "16"),
         ("Tom has half as many books as Una. Una has 18 books. How many books do Tom and Una have together?", "27"),
         ("Vic has 2 more than twice as many stamps as Wes. Wes has 9 stamps. How many stamps does Vic have?", "20"),
         ("Mo has 5 apples. He gives away 2, then buys twice as many as he has left. How many apples does he have now?", "9"),
         ("A jar has 60 cookies. The kids eat a third of them. How many cookies are left?", "40"),
         ("Nell has 80 beads. She loses 25% of them. How many beads does she have now?", "60"),
         ("A coat costs $80. It is 25% off. How much does the coat cost now?", "60"),
         ("After a 20% discount, a bike costs $60. What was the original price?", "75"),
         ("How many minutes is 7% of a day?", "100.8"),
         ("A class has 30 students. 40% of them are girls. How many girls are there?", "12"),
         ("Kai had some apples. He gave away 4 and has 9 left. How many apples did he have at first?", "13"),
         ("Liv had some cards. She gave away half of them and has 14 left. How many cards did she have at first?", "28")]
_RNO = ["Ann has 12 marbles and Ben has 5 marbles. How many more marbles does Ann have than Ben?",
        "Ann has 12 marbles. Ben has 5 more marbles than Ann. Cal has 7 marbles. How many marbles does Ben have?",
        "Ann has 12 marbles. Ben has 15 fewer marbles than Ann. How many marbles does Ben have?",
        "Pia has 3 times as many shells as Raj has stones. Raj has 7 stones. How many shells does Pia have?",
        "Tom has half as many books as Una. Una has 17 books. How many books does Tom have?",
        "Mo has 5 apples. He buys twice as many more. How many apples does he have now?",
        "Jo had 40 sweets. She gave half of them to each friend. How many sweets does she have left?",
        "A class has 30 students. 40% of them are girls. How many boys are there?",
        "A coat costs $80. It is 25% off for members. How much does the coat cost now?",
        "How many dollars is 7% of a day?",
        "Liv had some cards. She gave away half of them. How many cards did she have at first?",
        "Kai had some apples. Ben gave away 4 and Kai has 9 left. How many apples did Kai have at first?",
        "Kai has twice as many marbles as Lu. Lu has 6 marbles. Kai gives 2 to Lu. How many marbles does Kai have?",
        "A class has 30 students. 40% of them are girls and 3 girls are absent. How many girls are there?"]
_bad = [(q, (_W.wp_parse(q) or {}).get("answer"), w) for q, w in _RYES if (_W.wp_parse(q) or {}).get("answer") != w]
_bad += [(q, (_W.wp_parse(q) or {}).get("answer"), "nothing") for q in _RNO if _W.wp_parse(q)]
_bad += [(q, "check failed") for q, w in _RYES if _W.wp_parse(q) and not all(p for _, p in _W.wp_parse(q)["checks"])]
_bad += [(q, "solve_workout", (_W.solve_workout(q) or {}).get("answer"), w) for q, w in _RYES[:3]
         if (_W.solve_workout(q) or {}).get("answer") != w]
check("workout wp_parse relations: compare, multiply, part, percent, unknown start as graph edges; silent when a clause "
      "or amount does not fit", not _bad, _bad)

LP3 = os.path.join(D, "lib_q32l.sqlite")
db3 = LB.new_db(LP3)
LB.add_rows(db3, [("The Magic Flute", "The Magic Flute is an opera in two acts with music by Wolfgang Amadeus Mozart.", "Simple English Wikipedia: The Magic Flute"),
                  ("Wolfgang Amadeus Mozart", "Wolfgang Amadeus Mozart was an Austrian composer of the Classical period.", "Simple English Wikipedia: Wolfgang Amadeus Mozart"),
                  ("Swan Lake", "Swan Lake is a romantic ballet in four acts. Pyotr Ilyich Tchaikovsky wrote the music.", "Simple English Wikipedia: Swan Lake"),
                  ("Pyotr Ilyich Tchaikovsky", "Pyotr Ilyich Tchaikovsky was a Russian composer of the Romantic period.", "Simple English Wikipedia: Pyotr Ilyich Tchaikovsky"),
                  ("Hedda (movie)", "Hedda is a 1975 British drama movie directed by Trevor Nunn.", "Simple English Wikipedia: Hedda (movie)"),
                  ("Trevor Nunn", "Trevor Nunn is an English theatre director.", "Simple English Wikipedia: Trevor Nunn"),
                  ("barometer", "Barometer (noun) means an instrument that measures atmospheric pressure.", "WordNet 3.0"),
                  ("prune", "Prune (noun) means dried plum.", "WordNet 3.0"),
                  ("animal", "Animal (noun) means a living organism characterized by voluntary movement.", "WordNet 3.0"),
                  ("beast", "Beast (noun) means a large and wild animal.", "WordNet 3.0"),
                  ("brute", "Brute (noun) means a large and wild animal.", "WordNet 3.0")])
db3.execute("insert into facts_fts(facts_fts) values ('rebuild')"); db3.commit(); db3.close()
L3 = E.Library(LP3)
_ry = [("Which composer wrote the opera 'The Magic Flute'?", "Wolfgang Amadeus Mozart"),
       ("Which Russian composer wrote the music for the ballet 'Swan Lake'?", "Pyotr Ilyich Tchaikovsky"),
       ("What is the name of the instrument used to measure atmospheric pressure?", "barometer"),
       ("What is the dried form of a plum called?", "prune")]
_rn = ["Which French composer wrote the opera 'The Magic Flute'?",
       "Which painter made 'Swan Lake'?",
       "Which author wrote 'Hedda'?",
       "Which composer wrote the symphony 'Zorblax Nine'?",
       "What is the name of my dog?", "What is that thing called?", "What do you call it?",
       "What is the name for a large wild animal?"]
_get = lambda q: (E._maker_expert(q, L3) or E._namefor_expert(q, L3) or {}).get("value")
_bad = [(q, _get(q), w) for q, w in _ry if _get(q) != w] + [(q, _get(q), "nothing") for q in _rn if _get(q)]
_bad += [(q, "fact_expert", (E.fact_expert(q, L3) or {}).get("value")) for q, w in _ry if (E.fact_expert(q, L3) or {}).get("value") != w]
_bad += [(q, "shape") for q, w in _ry if not E._lib_fact_shape(q)]
check("library readers: maker of a named work (role + nationality checked on the maker's own row), the word a "
      "definition says; silent on owners, chat words, ties, wrong role or nationality", not _bad, _bad)

_py = [("Which of these words has a double letter: apple, grape or lemon?", "apple"),
       ("Which of these is an anagram of 'listen': silent, listed, tinsel?", None),
       ("Which of these words is a palindrome: kayak, canoe, paddle?", "kayak"),
       ("Which of these words has no vowels: rhythm, melody, tempo?", "rhythm"),
       ("Which of these words is the shortest: elephant, ox, horse?", "ox"),
       ("Which of these is the capital: Paris, London?", None),
       ("Which of these words is a palindrome: noon, high-noon?", None)]
_pb = []
for q, w in _py:
    r = E.solve_numfn(q)
    got = r and r.get("kind") == "pick" and r["answer"]
    if (got or None) != w or (r and r.get("kind") == "pick" and not all(p for _, p in E.check_numfn(q, r))):
        _pb.append((q, got, w))
check("list-pick word reader: one option fits or no answer; every option re-tested a second way", not _pb, _pb)

_KYES = [("A cart starts from rest and accelerates at 2 meters per second squared for 5 seconds. What distance does it cover, in meters?", "25"),
         ("A cart starts from rest and accelerates at 2 meters per second squared for 5 seconds. What is its speed at the end, in meters per second?", "10"),
         ("A stone is dropped from rest and falls for 4 seconds. Take g as 10 meters per second squared and ignore air resistance. How far does it fall in meters?", "80"),
         ("A car moving at 10 meters per second accelerates at 3 meters per second squared for 4 seconds. How many meters does it travel in that time?", "64"),
         ("A ball is released from rest. With g equal to 10 m/s^2 and no air resistance, how many seconds does it take to fall 20 meters?", "2"),
         ("A tap fills a 60-litre tank in 5 minutes. How many seconds does it take to fill a 10-litre bucket?", "50"),
         ("A farm has 8 cows that each give 12.5 litres of milk. The milk goes into 500 ml bottles. How many bottles does it fill?", "200"),
         ("A carpet costs 30 dollars per square metre. How many dollars does a floor 4 m by 3.5 m cost?", "420"),
         ("A ferry has 12 rows with 20 seats each. 175 seats are taken. How many seats are empty?", "65"),
         ("A truck holds 40 boxes. There are 300 boxes to move. After 7 full loads, how many boxes are left?", "20"),
         ("A bus has 52 seats. At the first stop 18 people get on, at the second stop 6 get off and 9 get on. How many seats are empty now?", "31"),
         ("A car park charges 2.50 dollars for the first hour and 1.50 dollars for each extra hour. How many dollars does 4 hours cost?", "7"),
         ("Mia earns 12 dollars an hour for the first 35 hours and 18 dollars an hour after that. How many dollars does she earn for 40 hours?", "510"),
         ("Ana puts 15 dollars a month into a jar. She has 40 dollars now and needs 160 dollars for a trip. How many months must she save?", "8"),
         ("A tank holds 600 litres and is full. It drains at 20 litres per minute for 15 minutes, then it is refilled at 30 litres per minute for 4 minutes. How many litres are in the tank now?", "420"),
         ("A ladder's rungs are 25 cm apart. The lowest rung is 25 cm above the ground and the top rung is 2.5 m above the ground. How many rungs does it have?", "10"),
         ("A castle garrison of 120 soldiers eats 2 loaves per soldier per day. How many loaves are needed for 15 days?", "3600")]
_KNO = ["A stone is dropped from rest and falls for 4 seconds. How far does it fall in meters?",
        "A stone is dropped from rest and falls for 4 seconds with g equal to 10 meters per second squared. How far does it fall during the 4th second, in meters?",
        "A ball is thrown straight up at 20 meters per second with g equal to 10 meters per second squared. How many meters does it travel in 3 seconds?",
        "A cart accelerates at 2 meters per second squared for 5 seconds. What distance does it cover, in meters?",
        "A pump moves 10 litres per second squared for 4 seconds. How many litres does it move?",
        "A tap fills a 60-litre tank in 5 minutes and a second tap fills it in 10 minutes. How many seconds does it take to fill a 10-litre bucket?",
        "A ferry has 12 rows with 20 seats each. 175 seats are taken. How many rows are empty?",
        "A truck holds 40 boxes. There are 300 boxes to move. After 9 full loads, how many boxes are left?",
        "A car park charges 2.50 dollars for the first hour and 1.50 dollars for each extra hour, with a 6 dollar daily cap. How many dollars does 5 hours cost?",
        "Leo saves 20 dollars a week and spends 5 dollars a week. He wants a 300 dollar guitar and already has 90 dollars. How many weeks until he can buy it?",
        "A tank holds 600 litres. It drains at 20 litres per minute for 15 minutes. How many litres are in the tank now?",
        "A ladder's rungs are 25 cm apart. The lowest rung is 25 cm above the ground and the top rung is 2.4 m above the ground. How many rungs does it have?"]
_kb = [(q, (_W.solve_workout(q) or {}).get("answer"), w) for q, w in _KYES if (_W.solve_workout(q) or {}).get("answer") != w]
_kb += [(q, (_W.solve_workout(q) or {}).get("answer"), "nothing") for q in _KNO if _W.solve_workout(q)]
_kb += [(q, "check failed") for q, w in _KYES if _W.solve_workout(q) and not all(p for _, p in _W.solve_workout(q)["checks"])]
check("workout 14d: per second squared is an acceleration (ask word picks distance/speed/time), unit-changing rates, rest of a "
      "whole, tiers, targets, drain/refill, rungs; silent on tricks", not _kb, _kb)

_ux = ["A pump's flow rises by 10 litres per second squared. How many litres per second after 4 seconds?",
       "Leo saves 20 dollars a week for a 300 dollar bike after he spends some. How many weeks does he need?",
       "Kim has 40 stickers and gives away a few. How many stickers does she have left?",
       "A jar has 30 sweets. Tom eats some of them and then buys 12 more. How many sweets are in the jar?"]
_uy = [("Leo saves 20 dollars a week for a 300 dollar bike. How many weeks does he need?", "15"),
       ("Kim has 40 stickers and gives away 15. How many stickers does she have left?", "25")]
_ub = [(q, r["answer"], r["module"]) for q in _ux for r in [m.ask(q, use_cache=False, allow_llm=False)]
       if r.get("verified") and not r.get("abstained")]
_ub += [(q, r["answer"], w) for q, w in _uy for r in [m.ask(q, use_cache=False, allow_llm=False)] if r["answer"].strip(". ") != w]
check("no verified number from a rate of a rate or an unknown amount ('some', 'a few'); plain shapes still answer", not _ub, _ub)

_nq = [E._negated_qualifier("In a leap year, counting 1 January as day 1, what day number is 1 March?",
                            "In a non-leap year, the days of the year fall in these months: March days 60-90") == ["non-leap"],
       E._negated_qualifier("In a non-leap year, what day number is 1 March?", "In a non-leap year, March days 60-90") == [],
       E._negated_qualifier("Is sulphur a non-metal?", "Sulphur is a non-metal.") == [],
       E._negated_qualifier("Is sulphur a non-metal?", "Sulphur is a soft metal.") == ["metal"],
       E._negated_qualifier("What is the capital of Peru?", "Lima is the capital of Peru.") == []]
check("a passage about non-X doesn't verify a question about X, and back", all(_nq), _nq)

_gr = [E.grade({"expect": "Yucatan"}, "Yucatán Peninsula", False), E.grade({"expect": "Bogotá"}, "Bogota", False),
       not E.grade({"expect": "8"}, "80", False)]
_cf = getattr(E, "_q33q_count_fits", None)
if _cf:
    _pq = "A bag holds 3 red and 2 blue marbles. Two are drawn together. Of the 10 possible pairs, how many are both red?"
    _gr += [not _cf(_pq, "0.6"), _cf(_pq, "3"), not _cf("Of the 10 possible pairs, how many pairs are both red?", "12"),
            _cf("Each of the 5 people shakes hands with every other. How many handshakes are there?", "10"),
            _cf("A tank leaks 1.5 litres every 20 minutes. How many litres leak in 5 hours?", "22.5")]
check("grader folds accents; word_math counts must be whole and within a stated total of the same things", all(_gr), _gr)

shutil.rmtree(D, ignore_errors=True)
check("lead-in + '.' end mark: cleaned at the door", E._strip_format(E._strip_leadin("Quick question: which of the three cities is farthest north.")) == "Which of the three cities is farthest north?")
check("'Answer yes or no?' is stripped like 'Answer yes or no.'", E._strip_format(E._strip_leadin("If all cats are pets, can a cat be a pet. Answer yes or no?")) == "If all cats are pets, can a cat be a pet?")
check("all-lower input: sentence starts capitalised", E._strip_leadin("please answer this: all blips are blops. must all blips be blops?") == "All blips are blops. Must all blips be blops?")
check("a task-changing lead-in stays ('True or false:')", E._strip_leadin("True or false: the sun is a star.") == "True or false: the sun is a star.")
check("unparseable math text is not mine (was a SyntaxError crash)", E.solve_math("whats 25 /100*") is None)
r = ask("Quick question: what is 17 times 23")
check("end to end: a lead-in question still reaches the math solver", "391" in r["answer"], r["answer"][:80])
check("span reader: 'discovered ... by NAME' picks NAME, not the article's subject",
      E._SP_agent("isolated penicillin, which had been discovered in 1928 by Sir Alexander Fleming (1898-1968).", ["discovered", "penicillin", "1928"]) == "Alexander Fleming")

import re
def _cnt(q):
    t = re.sub(r"\s+", " ", q.lower().replace(",", "")).strip()
    r = E._counting(t, E._nums(t))
    return None if r is None else r.get("value")
_ac = [_cnt("In how many ways can 4 different books be lined up on a shelf if two particular books must stand next to each other?") == 12,
       _cnt("In how many ways can 5 people stand in a line if two particular people must not stand next to each other?") == 72,
       _cnt("In how many orders can 5 runners finish a race with no ties if Mia must finish ahead of Joe?") == 60,
       _cnt("In how many orders can 4 runners finish a race if Ann must finish immediately ahead of Bo?") == 6,
       _cnt("In how many orders can 5 runners finish a race if Mia must finish ahead of Joe and Joe must finish ahead of Kim?") is None,
       _cnt("In how many ways can 5 people line up in a row?") == 120]
_sf = [not all(p for _, p in E.sup_fit("Which planet is closest to the Sun?", "It gives off the light and heat that make life on Earth possible.")),
       all(p for _, p in E.sup_fit("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun.")),
       all(p for _, p in E.sup_fit("What is the tallest mountain on Earth?", "Everest is the highest mountain above sea level.")),
       E.sup_fit("Who wrote Hamlet?", "Hamlet is a play by Shakespeare.") == []]
check("fact/span readers: a superlative asked ('is closest') must be said in the cited sentence", all(_sf), _sf)
check("arrangement counts read the condition clause (together, apart, one ahead of another) or stay silent", all(_ac), _ac)

def _is(q):
    r = E.solve_numfn(q)
    return None if r is None else (r["answer"] if all(p for _, p in E.check_numfn(q, r)) else "CHECK FAILED")
_isr = [_is("What is the sum of all the divisors of 28, including 28 itself?") == "56",
        _is("What is the sum of the proper divisors of 28?") == "28",
        _is("How many divisors does 36 have?") == "9",
        _is("What is the largest two-digit number that leaves a remainder of 3 when divided by 8?") == "99",
        _is("What is the smallest three-digit number that is divisible by 7?") == "105",
        _is("How many whole numbers from 1 to 100 are divisible by 6 but not by 4?") == "8",
        _is("How many numbers between 10 and 50 are divisible by 10?") is None,
        _is("What is the largest number between 10 and 40 that is divisible by 5?") is None]
r = ask("What is the sum of all the divisors of 28, including 28 itself?")
_isr.append("56" in r["answer"] and r["verified"])
check("integer search reads divisors, remainders and ranges, checks by formula, silent on unclear ends", all(_isr), _isr)

import re as _re
_here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mrce")
_need = set(n for f in os.listdir(_here) if f.endswith(".py") for n in _re.findall(r"""["']([A-Za-z_]\w*\.py)["']""", open(os.path.join(_here, f), encoding="utf-8").read()))
_miss = sorted(n for n in _need if not os.path.isfile(os.path.join(_here, n)) and n not in OPTIONAL_MODULES)
check("the package carries every module the engine loads by path", not _miss, _miss)

def _sq(q):
    r = E.solve_seq(q)
    return r and r["answer"]
def _w4(q):
    r = E.solve_words4(q)
    return r and r.get("answer")
_p175 = [_sq("What comes next: 1, 8, 27, 64, 125, ?") == "216", _sq("What comes next: 12, 6, 3, 10, 5, ?") == "16",
         _sq("What comes next: 3, 1, 4, 1, 5, 9, ?") is None, _sq("What comes next: 4, 2, 1, 4, ?") == "2",
         _w4("How many arrangements of the letters of the word LEVEL are there?") == "30",
         _w4("In how many ways can 2 different medals... ") is None,
         _w4("In how many ways can 4 different books be handed to 6 pupils if no pupil gets more than one?") == "360",
         _w4("In how many ways can 4 different books be handed to 6 pupils?") is None,
         _w4("In how many ways can 4 identical books be handed to 6 pupils if no pupil gets more than one?") is None]
check("sequence 3rd differences and Collatz step; counting reads letter arrangements and distinct prizes, at most one each", all(_p175), _p175)

_LP7 = os.path.join(tempfile.mkdtemp(prefix="mrce_t67_"), "lib.sqlite")
_db7 = LB.new_db(_LP7)
LB.add_rows(_db7, [("The Gambler (novel)", "The Gambler is a short novel written in 1866 by the Russian author Fyodor Dostoyevsky.", "Simple English Wikipedia: The Gambler (novel)"),
                   ("Fyodor Dostoyevsky", "Fyodor Dostoyevsky was a Russian author and writer.", "Simple English Wikipedia: Fyodor Dostoyevsky")])
_db7.execute("insert into facts_fts(facts_fts) values ('rebuild')"); _db7.commit(); _db7.close()
class _L7:
    db = __import__("sqlite3").connect(_LP7)
_a7 = E._appos_expert("Which Russian author wrote the novel Oblomov?", _L7)
_b7 = E._appos_expert("Which Russian author wrote the novel The Gambler?", _L7)
check("role reader: the named work must be in the cited row (Oblomov is not The Gambler)",
      _a7 is None and bool(_b7) and "Dostoyevsky" in _b7["value"], (_a7, _b7 and _b7.get("value")))

import workout as _WO
def _wo(q):
    r = _WO.solve_workout(q)
    return r and r["answer"]
_p68 = [_wo("A spool holds 50 m of wire. An electrician cuts as many 3.5 m pieces from it as possible. How many metres of wire are left over?") == "1",
        _wo("A spool holds 50 m of wire. An electrician cuts as many 3.5 m pieces from it as possible. How many pieces does he cut?") == "14",
        _wo("A tank holds 10 litres. How many full 750 mL bottles can be filled from it?") == "13",
        _wo("A ribbon is 2 m long. Ana cuts as many 30 cm pieces as possible. How many centimetres are left?") == "20",
        _wo("A rope is 9 m long. Bo cuts as many 2 kg pieces as possible. How many metres are left?") is None,
        _wo("Sam has 20 apples and gives away 5. How many are left?") == "15"]
_r178 = E.rare_fit("Which Russian author wrote the novel Oblomov?", {"text": "The Gambler is a short novel written in 1866 by the Russian author Fyodor Dostoyevsky.", "value": "Fyodor Dostoyevsky"}, _L7)
_g178 = E.rare_fit("Which Russian author wrote the novel The Gambler?", {"text": "The Gambler is a short novel the Russian author Fyodor Dostoyevsky wrote in 1866.", "value": "Fyodor Dostoyevsky"}, _L7)
_p68 += [bool(_r178) and not _r178[0][1], all(p for _, p in _g178)]
import exact_solvers as _XS
_p68 += [_wo("What is the square root of 2025 plus the cube root of 2197?") == "58", _wo("What is the square root of 50?") is None,
         _wo("How many days are there in the four years 2100, 2101, 2102 and 2103 combined?") == "1460",
         _wo("How many days are there in the three years 2024 and 2025?") is None,
         _w4("In how many different orders can 3 identical red balls and 2 identical blue balls be lined up in a row?") == "10",
         _w4("In how many different orders can 3 identical red balls and 2 identical blue balls be lined up in a row if the ends are red?") is None,
         (_XS.solve_logic("A key is either in the box or in the drawer. Exactly one of these is true: (1) the key is in the box, (2) the key is not in the drawer, (3) the key is in the drawer. Where is the key?") or {}).get("answer") == "drawer",
         _XS.solve_logic("A key is either in the box or in the drawer. Exactly one of these is true: (1) the key is in the box, (2) the key is in the drawer. Where is the key?") is None]
check("as many as fit: whole pieces and the left over, unit-converted; rarest question word must be in the cited row", all(_p68), (_p68, _r178, _g178))

_t185 = "A Doll's House is a three-act play written by Norwegian playwright Henrik Ibsen."
_f185 = lambda q, v, t=_t185: all(p for _, p in E.fact_fit(q, {"value": v, "text": t, "quote": t}))
_p69 = [not _f185("Who wrote the play 'A Doll's House'?", "Norwegian"), _f185("Who wrote the play 'A Doll's House'?", "Henrik Ibsen"),
        _f185("What nationality was the playwright who wrote 'A Doll's House'?", "Norwegian"),
        E._only_in_longer_name("Mexico", "The Sabine River starts in Texas and flows into the Gulf of Mexico.", "border between Texas and Mexico"),
        not E._only_in_longer_name("Mexico", "It flows along the border of Texas and Mexico into the Gulf of Mexico.", "border between Texas and Mexico"),
        not E._only_in_longer_name("Mexico", "Ships cross the Gulf of Mexico.", "Which port is on the Gulf of Mexico"),
        not E._only_in_longer_name("Texas", "The Sabine River starts in Texas.", "Texas")]
check("fact answers: a word describing a person is not the person; 'Gulf of Mexico' is not Mexico", all(_p69), _p69)

_tc = E._q36e_truecase
_p36 = [_tc("In a line, ada stands ahead of ben, ben ahead of cy, and cy ahead of dee.") == "In a line, Ada stands ahead of Ben, Ben ahead of Cy, and Cy ahead of Dee.",
        _tc("Is (a and b) implies a a tautology?") == "Is (A and B) implies A a tautology?",
        _tc("Which chemical element has the symbol sb?") == "Which chemical element has the symbol Sb?",
        _tc("Red, blue and green teams took the top three places. Green was third.") == "Red, Blue and Green teams took the top three places. Green was third.",
        _tc("Every member of the club pays dues.") == "Every member of the club pays dues.",
        _tc("What is print(len('hello'))?") == "What is print(len('hello'))?"]
check("truecase: names, logic letters, symbols back; common words and code left alone", all(_p36), _p36)

_o36 = E._Q36O
E._Q36O = True
_p36o = [E._strip_leadin("Ava finished ahead of Ben. With only these three runners and no ties, who finished last.").endswith("last?"),
         E._strip_leadin("It is 8 AM. What time is it at noon? Answer as H:MM?").endswith("H:MM."),
         E._strip_leadin("Tom, who is tall, runs.") == "Tom, who is tall, runs.",
         E._strip_leadin("Is it red? Use the map?") == "Is it red? Use the map.",
         E._strip_leadin("Tom ran home. Use the map?") == "Tom ran home. Use the map?"]
E._Q36O = False
_p36o.append(E._strip_leadin("With no ties, who finished last.").endswith("last."))
E._Q36O = _o36
check("end mark: fronted clause + wh-word reads as a question, hint after a question ends with '.', off = old", all(_p36o), _p36o)

_cd = lambda q: (E.solve_numfn(q) or {}).get("answer")
_p71 = [_cd("What date is 45 days after 20 December 2029?") == "3 February 2030",
        _cd("What date was 2 weeks before 5 January 2026?") == "22 December 2025",
        _cd("What is the date of the second Sunday in May 2030?") == "12 May 2030",
        _cd("What is the date of the last Monday in May 2031?") == "26 May 2031",
        _cd("What is the date of the fifth Friday in February 2029?") is None,
        _cd("What date is 10 days after 30 February 2029?") is None]
_r71 = E.solve_numfn("What date is 45 days after 20 December 2029?")
_p71.append(all(ok for _, ok in E.check_numfn("What date is 45 days after 20 December 2029?", _r71)))
_p71.append(not all(ok for _, ok in E.check_numfn("What date is 45 days after 20 December 2029?", dict(_r71, days=44))))
check("calendar dates: N days/weeks after a date, nth weekday of a month, checked by Julian day numbers", all(_p71), _p71)

_r194 = E.solve_seq("What comes next: 7, 14, 11, 22, 19, 38, ?")
_p194 = [_r194 is not None and _r194["answer"] == "35" and all(ok for _, ok in E.check_seq("What comes next: 7, 14, 11, 22, 19, 38, ?", _r194)),
         _sq("What is the 8th term of the sequence 7, 14, 11, 22, 19, 38?") == "70",
         _sq("What comes next: 5, 50, 6, 60, 7, 70, ?") == "8",
         _sq("What comes next: 3, 8, 6, 11, 9, 14, ?") == "12",
         _sq("What comes next: 7, 14, 11, 22, ?") is None,
         _sq("What comes next: 2, 3, 5, 7, 11, 13, ?") is None,
         _sq("What comes next: 2, 7, 1, 8, 2, 8, ?") is None]
check("sequences: two steps taking turns and two woven strands, 6+ terms, checked by rebuilding", all(_p194), _p194)

_nep = "It is named after the planet Neptune in the same way as Uranium is named after the planet Uranus."
_p74 = [E._only_said_of_other("Uranus", _nep, "Neptunium"),
        not E._only_said_of_other("Neptune", _nep, "Neptunium"),
        not E._only_said_of_other("Uranus", "Uranium is named after the planet Uranus, as Neptunium is after Neptune.", "Uranium"),
        not E._only_said_of_other("Uranus", "Like Saturn, Uranus has rings.", "Uranus"),
        not E._only_said_of_other("Paris", "The Seine flows through Paris, as the Thames does through London.", "Seine")]
import wiki_lookup as _WL
_p195 = [_WL.not_a_lookup("How many of the letters in the word 'quizzical' are consonants?"),
         _WL.not_a_lookup("Which is the first month of 2026 that begins on a Thursday?"),
         _WL.not_a_lookup("How many Fridays are there in March 2027?"),
         not _WL.not_a_lookup("Which Greek letter is used for pi?"),
         not _WL.not_a_lookup("On which day of the week did the Wall Street Crash begin?"),
         _WL.subject_alias("What was the name of the first horse Genghis Khan ever rode?", "Genghis Khan",
                           'His birth name "Temüjin" is also spelled "Temuchin" in English.', "Temüjin"),
         not _WL.subject_alias("What was Genghis Khan's birth name?", "Genghis Khan", 'His birth name "Temüjin".', "Temüjin"),
         _WL.subject_alias("Which city did Mark Twain die in?", "Mark Twain", "Mark Twain (born Samuel Clemens) was a writer.", "Samuel Clemens"),
         not _WL.subject_alias("Who was the first follower of Genghis Khan?", "Genghis Khan", "Bo'orchu became his first follower.", "Bo'orchu")]
check("wiki_lookup stays silent on a quoted word's letters, calendar counts and the subject's own other name", all(_p195), _p195)
_p212 = [_WL.not_a_lookup("wtf is it"), _WL.not_a_lookup("where is he!"), _WL.not_a_lookup("where is it man"),
         not _WL.not_a_lookup("Where is Timbuktu?")]
import chat_front as _CF81
_p212 += [_CF81.name_lookup("well?") is None, _CF81.name_lookup("how long?") is None, _CF81.name_lookup("review") is None,
          _CF81.name_lookup("anything else") is None, _CF81.name_lookup("France") is not None,
          _CF81.name_lookup("what is a well") is not None,
          _CF81.code_ask("You\nsay 'none'\n\U0001f916 Claude\nIf it doesn't have one, say 'none' and I'll write a program.") is None,
          _CF81.code_ask("write a program that prints the word banana") == "banana"]
check("chat lines and pasted chats get no article or program: 'well?', 'how long?', 'wtf is it'", all(_p212), _p212)
check("fact title slot: an anchor said only of another named thing ('as Uranium is named after Uranus') is not this article's", all(_p74), _p74)
import chat_front as _CF77
_p77 = [_CF77.code_ask("A savings script starts with total = 20 and adds 15 on each of 4 loop passes, then prints total. What is printed?") is None,
        _CF77.code_ask("A program prints 'ab' * 2. What does it print?") is None,
        _CF77.code_ask("write code that prints goodbye") == "goodbye",
        _CF77.code_ask('Write a script that prints "Ready"') == "Ready"]
import workout as _WO77
_p77 += [(_WO77.solve_workout("What is the sum of the first 6 triangular numbers?") or {}).get("answer") == "56",
         (_WO77.solve_workout("What is the sum of the first 5 multiples of 7?") or {}).get("answer") == "105",
         _WO77.solve_workout("What is the sum of the first 10 numbers starting at 5?") is None]
check("code_writer: a question about what a program prints is not a request to print the question's words", all(_p77), _p77)
import arrange_reader as _AR83
_ar = lambda q: (_AR83.solve(q) or {}).get("answer")
_p215 = [_ar("Four meetings A, B, C and D are held one after another. B is right after A, D is before A, and C is last. Which meeting is second?") == "A",
         _ar("Four flags hang in a line: red, blue, green and yellow. Green is at an end but not the left end. Blue is directly to the right of red. Yellow is not next to green. Which colour is at the left end?") == "yellow",
         _ar("Kit, Lou and Max each have one of lockers 1, 2 and 3. Kit's number is odd, Lou's is not 3, Max's is higher than Lou's, and Max's locker is next to Kit's. Which locker is Lou's?") == "1",
         _ar("Gil, Hana and Ivo are a pilot, a chef and a nurse, one each. Hana is not the chef. Ivo is neither the chef nor the pilot. Who is the chef?") == "Gil",
         _ar("Ines, Jun and Kofi each own one pet: a cat, a dog or a fish. Ines is allergic to fur. Jun's pet barks. Who owns the cat?") is None,
         _ar("Five runners finish a race. Pia beats Quinn. Who finishes second?") is None,
         _ar("Kit, Lou and Max each have one of lockers 1, 2 and 3. Kit's number is odd. Which locker is Lou's?") is None]
check("arrangement reader: rows, lines, lockers, who-is-which; silent on an unread clue or more than one answer", all(_p215), _p215)
_w83 = [(E.solve_words2("Sara is 3 times as old as her son. The son is 12. How old is Sara?") or {}).get("answer") == "36",
        E.solve_words2("A rectangular field is 3 times as long as it is wide and its perimeter is 240 m. What is its area in square metres?") is None,
        E.solve_words2("Mia is 3 times as old as her son, and their ages add up to 48. How old is the son?") is None]
check("'k times as long': no product when the ask is a derived amount (area from perimeter) or the base thing", all(_w83), _w83)

import says_reader as _SR84
_sr = lambda q: (_SR84.solve(q) or {}).get("answer")
_p219 = [_sr("Knights always tell the truth and knaves always lie. Al says 'Bea and I are both knaves.' Is Bea a knight or a knave?") == "Knight",
         _sr("Sue always tells the truth. Sue says: it is sunny. Is it sunny?") == "Yes",
         _sr("Exactly one of Kim, Lee and Max broke the vase. Kim says 'Lee did it.' Lee says 'I did not.' Max says 'I did not.' Exactly one of them is telling the truth. Who broke the vase?") == "Max",
         _sr("Knights always tell the truth and knaves always lie. Bo says 'Cy is a knave.' Which of them is the knight?") is None,
         _sr("Exactly one of Kim, Lee and Max broke the vase. Kim says 'Lee did it.' Lee says 'It was not me.' Max says 'Kim did it.' Exactly two of them are lying. Who broke the vase?") is None,
         _sr("Tom always lies. Tom says: it is raining. Is it snowing?") is None]
check("says-puzzle reader: knights/knaves, always-lies, who-did-it with N true; silent on two answers or an unread ask", all(_p219), _p219)

import workout as _WO84
_w84 = [_WO84.unit_algebra("How many cubic centimetres are in 0.3 cubic metres?") is None,
        (_WO84.solve_workout("What is the sum of the first 6 triangular numbers?") or {}).get("answer") == "56"]
check("unit reader says nothing on cubic units (was 30, checked); sum of first 6 triangular numbers is 56", all(_w84), _w84)

LP4 = os.path.join(D, "lib_q43e.sqlite")
db4 = LB.new_db(LP4)
_suez = "The Suez Canal is a canal in Egypt. It links the Mediterranean Sea with the Red Sea."
_sup = "Lake Superior is a lake in North America. It links to the Mediterranean Sea and the Red Sea in no way."
LB.add_rows(db4, [("Suez Canal", _suez, "Simple English Wikipedia: Suez Canal"),
                  ("Lake Superior", _sup, "Simple English Wikipedia: Lake Superior"),
                  ("connect", "Connect, also called link, tie, link up, (verb, sense 1) means fasten or put together two or more pieces.", "WordNet 3.0")])
db4.execute("insert into facts_fts(facts_fts) values ('rebuild')"); db4.commit(); db4.close()
L4 = E.Library(LP4)
_q4 = "Which canal in Egypt connects the Mediterranean Sea to the Red Sea?"
_r4 = [E._lib_relation(_q4, "Suez Canal", _suez, L4) is True,
       E._lib_relation(_q4, "Lake Superior", _sup, L4) is False,
       E._lib_relation("Which canal in Egypt connects the Mediterranean Sea to the Black Sea?", "Suez Canal", _suez, L4) is False,
       E._lib_relation("Which canal in Egypt joins the Mediterranean Sea to the Red Sea?", "Suez Canal", _suez, L4) is False,
       E._lib_relation("Which is the largest canal in Egypt that connects the Mediterranean Sea to the Red Sea?", "Suez Canal", _suez, L4) is False,
       E._lib_relation("What is the Suez Canal?", "Suez Canal", _suez, L4) is False,
       "link" in E._wn_hop(L4, "connects")]
check("P218 library relation pass: a dropped row comes back only when every clue is in lead 1-3 or one WordNet hop away "
      "and an answer-title row names the asked kind", all(_r4), _r4)

import date_reader as _DR85
_dr = lambda q: (_DR85.solve(q) or {}).get("answer")
_p222 = [_dr("What date is 40 days after 25 November 2026?") == "4 January 2027",
         _dr("How many days lie strictly between 1 March 2027 and 10 March 2027?") == "8",
         _dr("How many days are there from 1 March 2027 to 10 March 2027, counting both ends?") == "10",
         _dr("What day of the week was 1 January 1900?") == "Monday",
         _dr("How many Mondays are there in the year 2029?") == "53",
         _dr("A plan starts on 31 January 2027 and renews every month. On what date is the first renewal?") is None,
         _dr("Which painter moved to Arles in 1888?") is None,
         _dr("What weekday is 2 March 2027 if counted 3 days later?") is None]
check("calendar reader: shift, span with each end rule, weekday, weekday count; silent on month steps, no ask, a mixed ask", all(_p222), _p222)
import exact_solvers as _XS85
check("exact calendar span says nothing when neither end is counted",
      _XS85.solve_calendar("how many days are there from 10 november 2026 to 3 february 2027, counting neither end?") is None)


fails =[x for x in results if not x[1]]
for n, ok, d in results:
    print(("PASS " if ok else "FAIL ") + n + (f"  [{d}]" if d and not ok else ""))
print(f"{len(results) - len(fails)}/{len(results)} passed")
sys.exit(1 if fails else 0)
