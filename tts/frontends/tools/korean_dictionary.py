"""Generate isolated word pronunciations with g2p's pinned Korean environment.

Input is validation-excluded JSONL. Only word spellings enter the engine.
Only words whose pronunciation differs from the spelling need an entry.
Run with g2p/python/<language> on PYTHONPATH in its own pinned environment.
"""
import contextlib
import json
import re
import sys

from g2p_korean import Phonemizer
words = {w for row in map(json.loads, sys.stdin) for w in re.findall(r"[가-힣]+", row["text"])}
with contextlib.redirect_stdout(sys.stderr):
    engine = Phonemizer()
for word in sorted(words):
    try:
        pron, = engine.clause([word])
    except ValueError:
        continue
    if pron != word:
        print(word, pron, sep="\t")
