"""python -m pizza.bert.text LANG ROOT PARQUET YAP: FineWeb-2 pages and yap's sentences -> passages of 1-3 sentences (text/passages/), our own word pieces (bert/), and packed token ids
for the teacher (bge-m3) and the student, each piece with its word (text/packed/). The student reads what
pizza.tiny gives it: lowercase, accents kept, marks spelled as Pizza spells them, and in Japanese, Chinese and Thai a space between words."""

import json, os, random, subprocess, sys, unicodedata
import numpy as np, regex as re
from multiprocessing import Pool
from pathlib import Path
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, BertWordPieceTokenizer
from pizza.text import _PUNCTUATION_ALIASES, tokenize

LANG, R, PARQUET, YAP = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
P, Q, B = R / "text/passages", R / "text/packed", R / "bert"
VOCAB, GOAL = 30000, 200_000_000
JOINED = dict(jpn=2, tha=4).get(
    LANG, 1.6 if LANG == "zho-hans" else 0
)  # letters a word, in languages written without spaces
SCRIPT = {
    "rus": r"\p{Cyrillic}",
    "jpn": r"[\p{Hiragana}\p{Katakana}\p{Han}ー]",
    "kor": r"\p{Hangul}",
    "zho-hans": r"\p{Han}",
    "hin": r"\p{Devanagari}",
    "tha": r"\p{Thai}",
}.get(LANG, r"\p{Latin}")
WORD = re.compile(
    r"[\p{L}\p{M}\p{N}]+(?:['’.,&\-][\p{L}\p{M}\p{N}]+)*['’]?"
    if LANG == "ita"
    else r"[\p{L}\p{M}\p{N}]+(?:['’.,&\-][\p{L}\p{M}\p{N}]+)*"
)
LETTER = re.compile(r"[\p{L}\p{M}]")
OURS = re.compile(SCRIPT)
SPLIT = re.compile(
    {"jpn": r'[。！？!?]+[」』”）"]*', "zho-hans": r'[。！？!?]+[」』”）"]*', "tha": r" +"}.get(
        LANG, r'(?<=[.!?…।])["\'”’»)]*\s+(?=["\'“‘«„¿¡(—–\-]*[\p{Lu}\p{Lo}\p{N}])'
    )
)
LAST = '.?!…"”»“।。！？」』'
ODD = re.compile(
    r"[^\p{L}\p{M}\p{N}\s.,?!;:\"'()—–…\-‘’‚“”„«»‹›¿¡$€£%&।、。，．？！：；（）「」『』《》・·ー～%]|\.{4}|http|www\."
)
TRADITIONAL = re.compile("[們這個來說時會學國對為過還沒發麼後開關點種樣]") if LANG == "zho-hans" else None
MARKS = {
    ord(a): b for a, b in _PUNCTUATION_ALIASES.items() if len(a) == len(b) == 1 and a not in "-－"
} | dict.fromkeys(map(ord, "¿¡・·"), " ")


def sentences(line):
    at = 0
    for m in SPLIT.finditer(line):
        yield line[at : m.end()]
        at = m.end()
    yield line[at:]


def passages(g):
    import pyarrow.parquet as pq

    rng = random.Random(f"fineweb{g}")
    n = 0
    f = P / f"fineweb-{g:04}.txt"
    with open(f, "w") as o:
        for text in pq.ParquetFile(PARQUET).read_row_group(g, columns=["text"])["text"].to_pylist():
            for line in unicodedata.normalize("NFC", text).split("\n"):
                line = " ".join(line.split())
                if len(line) < (10 if JOINED else 20) or LANG != "tha" and line[-1] not in LAST or line[0] in "#|*-•":
                    continue
                s = [x for x in sentences(line) if x.strip()]
                i = 0
                while i < len(s):
                    k = rng.choices((1, 2, 3), (0.6, 0.25, 0.15))[0] * (2 if LANG == "tha" else 1)
                    p = "".join(s[i : i + k]).strip()
                    i += k
                    if not p or len(p) > 700 or ODD.search(p) or TRADITIONAL and TRADITIONAL.search(p) or p.isupper():
                        continue
                    a = len(LETTER.findall(p))
                    w = int(a / JOINED) if JOINED else len(WORD.findall(p))
                    if (
                        2 <= w <= 70
                        and a + p.count(" ") > 0.85 * len(p)
                        and len(OURS.findall(p)) > 0.8 * sum(c.isalpha() for c in p)
                    ):
                        o.write(p + "\n")
                        n += w
    if JOINED:
        subprocess.run(
            [
                "node",
                Path(__file__).with_name("segment.mjs"),
                LANG.replace("zho-hans", "zh").replace("jpn", "ja").replace("tha", "th"),
                f,
            ],
            check=True,
        )
    return str(f), n


def spoken(row):  # yap's sentence cut at yap's own words
    text = " ".join(row["text"].split())
    if not JOINED:
        return text
    at, out, low = 0, [], text.lower()
    if len(low) != len(text):
        return text
    for w in tokenize(row["grams"]).words:
        i = low.find(w, at) if w else -1
        if i >= 0:
            out += [text[at:i], text[i : i + len(w)]]
            at = i + len(w)
    return "\x1f".join(x for x in (*out, text[at:]) if x)


def both(line):  # -> teacher's text, student's text, and the words' places in each
    if not JOINED:
        m = [x.span() for x in WORD.finditer(line)]
        return line, line.translate(MARKS), m, m
    a = b = 0
    big, small = [], []
    for x in line.split("\x1f"):
        if LETTER.search(x) or any(c.isalnum() for c in x):
            big.append((a, a + len(x)))
            small.append((b, b + len(x)))
        a += len(x)
        b += len(x) + 1
    return line.replace("\x1f", ""), line.replace("\x1f", " ").translate(MARKS), big, small


def side(enc, m, strict):  # strict: only pieces inside the word; else the punctuation after it too
    starts, ends = np.array(m).T
    o = np.array(enc.offsets)
    real = o[:, 1] > o[:, 0]
    w = np.searchsorted(starts, o[:, 0], side="right") - 1
    return np.array(enc.ids), np.where(real & (w >= 0) & (~strict | (o[:, 1] <= ends[np.maximum(w, 0)])), w, -1)


pieces = lambda *a: BertWordPieceTokenizer(*a, lowercase=True, strip_accents=False)


def pack(f):
    f = Path(f)
    T = Tokenizer.from_file(hf_hub_download("BAAI/bge-m3", "tokenizer.json"))
    T.no_truncation()
    T.no_padding()
    S = pieces(str(B / "vocab.txt"))
    out = dict(ti=[], tw=[], si=[], sw=[])
    n = []
    lines = [l.rstrip("\n") for l in open(f)]
    for j in range(0, len(lines), 2000):
        L = [x for x in map(both, lines[j : j + 2000]) if x[2]]
        if not L:
            continue
        for (_, _, a, b), t, s in zip(L, T.encode_batch([x[0] for x in L]), S.encode_batch([x[1] for x in L])):
            (ti, tw), (si, sw) = side(t, a, np.False_), side(s, b, np.True_)
            if len(ti) > 160 or len(si) > 160:
                continue
            out["ti"].append(ti)
            out["tw"].append(tw)
            out["si"].append(si)
            out["sw"].append(sw)
            n.append((len(ti), len(si), len(a)))
    np.savez(
        Q / f.stem,
        n=np.array(n, np.int16),
        **{k: np.concatenate(v).astype(dict(ti=np.int32, si=np.uint16).get(k, np.int16)) for k, v in out.items()},
    )
    return f.stem, len(n), int(np.sum(n, 0)[2])


if __name__ == "__main__":
    import pyarrow.parquet as pq

    for d in (P, Q, B):
        d.mkdir(exist_ok=True, parents=True)
    with open(P / "yap.txt", "w") as o:
        for l in open(YAP):
            try:
                t = spoken(json.loads(l))
            except (KeyError, IndexError, ValueError):
                continue
            if LETTER.search(t):
                o.write(t + "\n")
    files, have = [str(P / "yap.txt")], 0
    with Pool(8) as pool:
        for f, n in pool.imap(passages, range(pq.ParquetFile(PARQUET).num_row_groups)):
            files.append(f)
            have += n
            if have >= GOAL:
                break
        pool.terminate()
    print("web", have, "words in", len(files) - 1, "files", flush=True)
    sample = R / "text/vocab-sample.txt"
    rng = random.Random(0)
    share = min(1, 60_000_000 / have)
    with open(sample, "w") as o:
        for f in files:
            for l in open(f):
                if f.endswith("yap.txt"):
                    o.write(both(l)[1] * 4)  # speech-like text counts more
                elif rng.random() < share:
                    o.write(both(l)[1])
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    t = pieces()
    t.train(
        str(sample),
        vocab_size=VOCAB,
        limit_alphabet=8000 if LANG in ("jpn", "zho-hans", "kor") else 200,
        min_frequency=20,
    )
    t.save_model(str(B))
    print("vocab", t.get_vocab_size(), flush=True)
    sample.unlink()
    (B / "tokenizer_config.json").write_text(
        json.dumps(
            dict(
                tokenizer_class="BertTokenizer",
                do_lower_case=True,
                strip_accents=False,
                tokenize_chinese_chars=True,
                model_max_length=256,
            )
        )
    )
    tot = 0
    with Pool(8) as pool:
        for s, n, w in pool.imap_unordered(pack, files):
            tot += w
    print("packed", len(files), "files", tot, "words", flush=True)
    json.dump([Path(f).stem for f in files], open(Q / "files.json", "w"))
