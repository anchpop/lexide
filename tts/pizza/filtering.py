"""Train-only local speech checks. No language-specific corrections or learned weights.

The greedy path can hear speech hidden in CTC blanks by forced alignment. Compare both
paths *before* trimming silence. Disagreements are review evidence, not transcriptions.
"""

from dataclasses import asdict, dataclass
import hashlib
import itertools
import math
from pathlib import Path
import unicodedata

import numpy as np

from .align import token_spans
from .text import LANGUAGE, PHONE_IDS, SYMBOLS

VERSION = 1
PROFILES = {"recall": (0., 8.), "balanced": (8., 18.), "audit": (0., 8.), "legacy": (0., 8.)}


@dataclass(frozen=True)
class Policy:
    profile: str = "recall"
    gap: int = 2
    gap_regret: float = 0.
    pair_regret: float = 8.
    weak_probability: float = .10
    window: int = 15
    cap: float = 8.

    def __post_init__(self):
        if (self.profile not in PROFILES or self.gap < 1 or self.window < 1 or self.cap <= 0
                or not 0 < self.weak_probability < 1
                or not all(math.isfinite(x) and x >= 0 for x in (self.gap_regret, self.pair_regret, self.cap))):
            raise ValueError("invalid local filter settings")

    def settings(self):
        return {"version": VERSION, "language": LANGUAGE, **asdict(self)}

    def reasons(self, length, kind, weak, risk):
        reasons = []
        if length >= self.gap and risk >= self.gap_regret:
            reasons.append("extra_candidate" if kind == "i" else "missing_candidate")
        if risk >= self.pair_regret and any(b == a+1 for a, b in zip(weak, weak[1:])):
            reasons.append("adjacent_weak_targets")
        return reasons


def arguments(parser):
    parser.add_argument("--filter-policy", choices=PROFILES, default="recall")
    parser.add_argument("--min-gap", type=int, default=2)
    parser.add_argument("--gap-regret", type=float)
    parser.add_argument("--pair-regret", type=float)
    parser.add_argument("--weak-probability", type=float, default=.10)
    parser.add_argument("--frame-cache", type=Path, help="verified content-addressed frame store")
    parser.add_argument("--allow-legacy-frames", action="store_true", help="explicitly trust unverified per-set frame files")


def policy_from(args):
    if args.frame_cache and args.allow_legacy_frames:
        raise ValueError("cannot mix a verified store with unverified legacy frames")
    gap, pair = PROFILES[args.filter_policy]
    return Policy(args.filter_policy, args.min_gap, gap if args.gap_regret is None else args.gap_regret,
                  pair if args.pair_regret is None else args.pair_regret, args.weak_probability)


def spelling(phone):
    """The recognizer's existing spelling equivalences, shared with pizza.build."""
    return unicodedata.normalize("NFD", phone).replace("͡", "").replace("i̯", "ɪ").replace("u̯", "ʊ")


def phones_and_words(tokens, words):
    """Use the duration-aligned token IDs, not potentially newer text analyses."""
    phones, owners = [], []
    last_phone = False
    owner = -1
    for token in tokens:
        phone = token in PHONE_IDS
        if phone:
            if not last_phone:
                owner += 1
            phones.append(SYMBOLS[token])
            owners.append(owner)
        last_phone = phone
    if not phones or owner + 1 != len(words):
        raise ValueError("word groups disagree with duration-aligned phones")
    return phones, owners


def operations(expected, heard):
    """Unit-cost edit path, favor diagonal on ties. Target offsets index phones, not words."""
    n, m = len(expected), len(heard)
    cost = [list(range(m+1))] + [[i]+[0]*m for i in range(1,n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            cost[i][j] = min(cost[i-1][j-1] + (heard[j-1] != expected[i-1]),
                             cost[i-1][j]+1, cost[i][j-1]+1)
    i, j = n, m
    path = []
    while i or j:
        if i and j and cost[i][j] == cost[i-1][j-1] + (heard[j-1] != expected[i-1]):
            i -= 1
            j -= 1
            path.append(('=' if heard[j] == expected[i] else 's', i))
        elif i and cost[i][j] == 1 + cost[i-1][j]:
            i -= 1
            path.append(('d', i))
        else:
            j -= 1
            path.append(('i', i))
    return path[::-1]


def inspect(rec, record, tokens, words, policy, spans=None):
    phones, owners = phones_and_words(tokens, words)
    labels = [rec.label(p) for p in phones]
    lp = rec.matrix
    if record["frame_rate_ms"] != 20 or not np.isfinite(lp).all():
        raise ValueError("expected finite 20ms phone scores")
    if spans is None:
        spans = token_spans(lp, labels, rec.blank)
    forced = np.full(len(lp), rec.blank)
    weak = []
    for i, ((a, b), label) in enumerate(zip(spans, labels, strict=True)):
        forced[a:b+1] = label
        if np.exp(lp[a:b+1, label]).mean() < policy.weak_probability:
            weak.append(i)
    loss = lp.max(1) - lp[np.arange(len(lp)), forced]
    w = min(policy.window, len(lp))
    regret = np.convolve(np.minimum(loss, policy.cap), np.ones(w), 'valid')
    t = int(regret.argmax())
    risk = round(float(regret[t]), 3)
    peak = int(loss[t:t+w].argmax()) + t
    idx = min(range(len(spans)), key=lambda i: max(0, spans[i][0]-peak, peak-spans[i][1]))
    names = {i: name for name, i in rec.index.items()}
    heard = [names[k] for k, _ in itertools.groupby(lp.argmax(1)) if k != rec.blank]
    path = operations(list(map(spelling, phones)), list(map(spelling, heard)))
    runs = [(op, list(run)) for op, run in itertools.groupby(path, key=lambda pair: pair[0]) if op in 'di']
    length, kind, at = max([(len(run), op, run[0][1]) for op, run in runs] + [(0, '', 0)])
    # Peak and longest gap need not coincide. A trailing insertion has offset == len(phones).
    return dict(reasons=policy.reasons(length, kind, weak, risk), regret=risk, window_ms=[20*t, 20*(t+w)],
                peak_phone=idx, peak_word=owners[idx], gap=length, kind=kind, offset=at, weak=weak,
                weak_words=sorted({owners[i] for i in weak}), operations=''.join(op for op, _ in path),
                heard=heard, identity=record["identity"], cache=record.get("cache"),
                matrix_sha256=hashlib.sha256(record['phone']['data'].encode('ascii')).hexdigest())
