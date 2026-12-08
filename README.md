# MRCE

MRCE (Modular Retrieval-Compositional Engine) answers questions with rules, solvers and checked facts instead of a large language model.
When it cannot check an answer, it says it does not know instead of guessing.

## What it does

    Math: arithmetic, equations, number facts, word problems
    Logic: truth tables, implications, order and seating puzzles
    Units and dates: conversions, calendar and clock questions
    Facts: a small built-in fact list, plus Wikipedia if you add it
    Every answer says which part made it and what it checked

## Score

    Measured on the three fixed question sets that ship in mrce/ (64 questions), run from a fresh copy of this folder:
        With no extra data: 55 of 64 right (core 30 of 30, hard 21 of 22, fresh 4 of 12)
        With the offline Wikipedia data folder: 58 of 64 right (core 30 of 30, hard 21 of 22, fresh 7 of 12)
    Every miss in both runs was an "I don't know yet" answer, not a wrong guess.
    Run it yourself: mrce bench

## Run it

    pip install .
    mrce ask "what is 17 times 23"
    mrce bench

Without installing:

    pip install numpy psutil sympy
    python mrce/cli.py ask "convert 3 feet to inches"
    python mrce/cli.py bench core hard fresh

## Tests

    python tests/test_engine.py

    136 of 137 tests pass with no extra data; the one left needs the Wikipedia data folder.

## Optional data

    The engine runs with no extra data.
    Fact questions get much better with an offline Wikipedia index.
    Put the data folder anywhere and point MRCE_DATA at it:
        MRCE_DATA/sources/simplewiki/wiki_fts.sqlite
        MRCE_DATA/library/library.sqlite (build it with mrce/library_build.py)
        MRCE_DATA/rules
    MRCE_LIBRARY overrides the library file alone.

## Docker

    docker build -t mrce .
    docker run --rm mrce ask "what is 2 to the power 10"

## License

GPL 3.0 with the section 7 terms in NOTICE.md. See LICENSE.
