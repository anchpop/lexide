"""Phonemes for the public models from stock espeak-ng. Set LANGUAGE_CODE to the model language (default eng).

espeak-ng (upstream, commit ee9fa7cc of 2026-11-19 or later: earlier releases print a linking ʲ; with web-espeak's phrases.patch) is run as
    espeak-ng -v en-us -q --ipa --sep=_ -- "<text>"
for English on each stretch of text between punctuation marks; its words are space-separated, its phonemes `_`-separated, with
ˈ/ˌ before a stressed vowel. ``tokens`` turns that into the model's phones: ɐ and ᵻ are ə, as in the training labels.
Punctuation is kept as its own gram, so the model hears where the text pauses.

    python plain/stock_espeak.py rows.jsonl out.jsonl      # rows with "text" -> the same rows with "grams"
"""
import json, os, re, subprocess, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor

ESPEAK = os.environ.get("ESPEAK", "espeak-ng")
LETTER = r"[^\W\d_]"     # any script's letter: l’école is one word
MARKS = rf"(?:[.,;:!?…—–()\"“”‘«»\[\]]|(?<!{LETTER})['’]|['’](?!{LETTER})|(?<=\s)-+(?=\s))+"
POR_DIPHTHONGS = {"eʊ", "oɪ", "iʊ", "uʊ", "ɛʊ", "uɪ", "ɔʊ", "ɛɪ", "ɔɪ"}
# Per language (our code: its espeak voice and how g2p's labels differ from espeak's units, see g2p's README):
# vowel units kept whole (g2p merges these; other vowel sequences are separate phones), vowels folded, and
# espeak units split in two.
LANGUAGES = {
    "eng": ("en-us", {"eɪ", "aɪ", "ɔɪ", "aʊ", "oʊ", "əʊ"}, {"ɐ": "ə", "ᵻ": "ə"},
            {"əl": ("ə", "l"), "iə": ("i", "ə"), "aɪə": ("aɪ", "ə"), "aɪɚ": ("aɪ", "ɚ"), "aʊɚ": ("aʊ", "ɚ")}),
    "ita": ("it", set(), {"ɪ": "i", "ʊ": "u"}, {}),
    "fra": ("fr-fr", set(), {"uː": "u", "ʊ": "u", "ɔː": "ɔ", "ɒ": "ɔ", "ɑː": "a", "aː": "a", "ʌ": "a", "ɐ": "a", "oː": "o",
                             "iː": "i", "ɪ": "i", "yː": "y", "eː": "e", "ɜː": "œ"}, {}),
    "deu": ("de", {"aɪ", "aʊ", "ɔʏ", "ɔø"}, {}, {}),
    "spa-es": ("es", set(), {}, {}),
    "spa": ("es-419", set(), {}, {}),
    "por": ("pt-br", {"aʊ", "eɪ", "oʊ", "aɪ", "ɐ̃ʊ̃", "ɐ̃ɪ̃", "ɐ̃j", "õɪ̃", "ũɪ̃", *POR_DIPHTHONGS}, {}, {}),
    "rus": ("ru", set(), {}, {}),
}
LANGUAGE = os.environ.get("LANGUAGE_CODE", "eng")
VOICE, KEEP, FOLD, SPLIT = LANGUAGES[LANGUAGE]
EN_RHOTIC = {"ɑː", "ɔː", "ɪ", "ɛ", "ʊ"}
RHOTIC = EN_RHOTIC if LANGUAGE == "eng" else set()   # English coda vowel + ɹ: one phone (more, ear, care, tour, car)
VOWELS = set("aeiouyæɑɒɔəɚɛɜɪʊʌøœɐɨʉɯɤ")
# Stock espeak's spelling of a phone our labels spell otherwise (the fork renamed them; same sound).
RENAMES = {"rus": {"y": "ɨ", "ɭ": "ɫ", "ɭʲ": "ɫʲ", "ɭː": "ɫː", 'u"': "ʉ", "ɪ^": "ɪ"}, "por": {"æ": "ɐ", "y": "ɪ"}}
RENAME = RENAMES.get(LANGUAGE, {})
INVENTORIES = {language: set(json.load(open(os.path.join(os.path.dirname(__file__), "..", "pizza", "inventories", f"{language}.json")))["phones"])
               for language in LANGUAGES}
INVENTORY = INVENTORIES[LANGUAGE]
# Voices trained on g2p 0.10 labels: a stress mark is on one vowel. The earlier labels repeat it on each vowel that
# follows directly.
ONE_STRESS = {"deu", "ita", "por", "spa", "spa-es"}


# Voices whose labels stress only the last word before a pause.
PHRASE_STRESS = {"fra"}


def vowel(p):
    return bool(p) and p[0] in VOWELS


def portuguese():
    """Falling diphthongs are one phone, r is ɾ, final glides are vowels, a nasal vowel is one phone, with a nasal
    consonant after it only before a stop, at the stop's place. A final s is voiced before a vowel."""
    out = [[["w", "i", "ŋ"], ["ũɪ̃"]], [["l", "j"], ["ʎ"]], [["r"], ["ɾ"]], [["ə"], []], [["ɐ̃", "ɪ", "#"], ["ɐ̃j", "#"]], [["õ", "j", "s"], ["õɪ̃", "s"]]]
    out += [[[d[0], glide], [d]] for d in sorted(POR_DIPHTHONGS | {"aʊ", "oʊ"}) if d[1] == "ʊ" for glide in "ʊw"]
    for oral, nasal in {"eɪ": "ẽ", "o": "õ", "i": "ĩ", "ũ": "ũ", "ɐ̃": "ɐ̃"}.items():
        out += [[[oral, "ŋ", stop], [nasal, n, stop]] for n, stops in {"n": ["t", "d", "tʃ", "dʒ"], "m": "pb", "ŋ": "kɡ"}.items()
                for stop in stops]
        out += [[[oral, "m", stop], [nasal, "m", stop]] for stop in "pb" if oral != nasal]
        out += [[[oral, "ŋ", "#"], [nasal, "j", "#"]]] if nasal == "ẽ" else []
        out += [[[oral, "ŋ"], [nasal]]]
    out += [[["o", "ɲ"], ["õ", "ɲ"]], [["w", "#"], ["ʊ", "#"]], [["j", "#"], ["ɪ", "#"]]]
    vowels = sorted(p for p in INVENTORIES["por"] if vowel(p))
    return out + [[["s", "#", v], ["z", "#", v]] for v in vowels]


def spanish():
    """n takes the place of the consonant after it, in the next word too. d stays a stop after l."""
    out = [[["j", "j"], ["ʝ"]], [["l", "#", "ð"], ["l", "#", "d"]]]
    for place, consonants in {"ŋ": "kɡx", "m": "mf"}.items():
        out += [[["n", *gap, c], [place, *gap, c]] for c in consonants for gap in ([], ["#"]) if gap or c != "m"]
    return out


def russian():
    """A final obstruent is voiced before a voiced one."""
    pairs = {"p": "b", "t": "d", "k": "ɡ", "s": "z", "ʃ": "ʒ", "f": "v", "pʲ": "bʲ", "tʲ": "dʲ", "kʲ": "ɡʲ", "sʲ": "ʑ", "fʲ": "vʲ"}
    voiced = [v for v in pairs.values() if v[0] != "v"]
    return [[[a, "#", v], [b, "#", v]] for a, b in pairs.items() for v in voiced]


# Where the labels write a sequence of stock espeak's phones otherwise: [phones, phones], "#" the word's end.
# At each place the first that fits applies.
REWRITES = {"por": portuguese, "spa": spanish, "spa-es": spanish, "rus": russian}
RULES = REWRITES.get(LANGUAGE, list)()


def parser_spec(language):
    voice, keep, fold, split = LANGUAGES[language]
    return dict(voice=voice, keep=sorted(keep), fold=fold, split=split, vowels=sorted(VOWELS),
                rhotic=sorted(EN_RHOTIC) if language == "eng" else [], rename=RENAMES.get(language, {}),
                one_stress=language in ONE_STRESS, phrase_stress=language in PHRASE_STRESS, rewrites=REWRITES.get(language, list)())


def in_inventory(p):
    """``p`` as the inventory spells it (Unicode composition, renames), or split into inventory phones, or as it is."""
    p = RENAME.get(p, p)
    for form in (p, unicodedata.normalize("NFD", p), unicodedata.normalize("NFC", p)):
        if form in INVENTORY: return [form]
    out, i = [], 0                                   # greedy longest split ("ja" -> j a)
    while i < len(p):
        for j in range(len(p), i, -1):
            if p[i:j] in INVENTORY: out.append(p[i:j]); i = j; break
        else: return [p]
    return out


def espeak(text):
    out = subprocess.run([ESPEAK, "-v", VOICE, "-q", "--ipa", "--sep=_", "--", text], capture_output=True, text=True, check=True).stdout
    return re.sub(r"\([a-z-]+\)", "", out).split()       # language-switch markers


def pieces(p):
    """One espeak unit -> our phones: folded, split where g2p's labels split it, a vowel sequence not kept whole as
    separate vowels, a doubled consonant (Italian ss) as a long one."""
    p = FOLD.get(p, p)
    if p in SPLIT:
        return [FOLD.get(q, q) for q in SPLIT[p]]
    if len(p) == 2 and p[0] == p[1] and not vowel(p):
        return [p[0] + "ː"]
    if vowel(p) and p not in KEEP:
        out = []
        for ch in p:
            if ch in VOWELS or not out: out.append(FOLD.get(ch, ch))
            else: out[-1] += ch                              # a length or diacritic stays on its vowel
        return [FOLD.get(q, q) for q in out]
    return [p]


def rewritten(units):
    """``units`` with the language's REWRITES applied. What a rule leaves as it was at its end is only context. A stress
    stays in its place, or goes on the first vowel if the rule changes the number of phones."""
    out, i = [], 0
    while i < len(units):
        phones = [p for _, p in units[i:]]
        old, new = next(((old, new) for old, new in RULES if phones[:len(old)] == old), (phones[:1], phones[:1]))
        context = 0
        while context + 1 < len(old) and context < len(new) and old[-1 - context] == new[-1 - context]: context += 1
        old, new = old[:len(old) - context], new[:len(new) - context]
        stresses = [s for s, _ in units[i:i + len(old)]]
        if len(old) != len(new):
            carrier = next((k for k, p in enumerate(new) if vowel(p)), 0)
            stresses = ["".join(stresses) if k == carrier else "" for k in range(len(new))]
        out.extend([s, p] for s, p in zip(stresses, new))
        i += len(old)
    return out


def word_units(word):
    """One espeak word ('k_ˈɛɹ_z') -> [stress, phone] units, split the way g2p labels are, and its end."""
    units = []
    for p in word.split("_"):
        stress = "".join(c for c in p if c in "ˈˌ")
        for q in pieces(p.replace("ˈ", "").replace("ˌ", "").replace("-", "")):    # French writes ə- for a dropped schwa
            split = in_inventory(q) if q else []
            carrier = next((k for k, r in enumerate(split) if vowel(r)), 0)     # the stress goes on the split's vowel
            units.extend([stress if k == carrier else "", r] for k, r in enumerate(split))
            if LANGUAGE in ONE_STRESS and any(map(vowel, split)): stress = ""
    return units + [["", "#"]]


def merged(units):
    """A word's units in our notation ('k ˈɛɹ z'): a vowel sharing the stress of the vowel before it (unless ONE_STRESS),
    English coda vowel + ɹ as one phone, a doubled consonant as one long one."""
    for i in range(1, len(units)) if LANGUAGE not in ONE_STRESS else ():
        if vowel(units[i][1]) and vowel(units[i - 1][1]) and units[i - 1][0] and not units[i][0]:
            units[i][0] = units[i - 1][0]
    out = []
    for i, (s, p) in enumerate(units):
        after = units[i + 1][1] if i + 1 < len(units) else None
        if p == "ɹ" and out and out[-1][1] in RHOTIC and (after is None or not vowel(after)):
            out[-1][1] += "ɹ"; continue
        if out and p == out[-1][1] and not vowel(p) and not s:
            out[-1][1] += "ː"; continue
        out.append([s, p])
    return " ".join(s + p for s, p in out)


def phrase_phones(words):
    """espeak's words of one stretch between pauses -> each word's phones."""
    out = [[]]
    for unit in rewritten([u for w in words for u in word_units(w)]):
        if unit[1] == "#": out.append([])
        else: out[-1].append(unit)
    out = [merged(units) for units in out if units]
    if LANGUAGE in PHRASE_STRESS: out[:-1] = [re.sub("[ˈˌ]", "", w) for w in out[:-1]]
    return out


def grams(text):
    out, at = [], 0
    for m in list(re.finditer(MARKS, text)) + [None]:
        chunk = text[at:m.start() if m else len(text)]
        if re.search(r"\w", chunk):
            words = espeak(re.sub(rf"(?<={LETTER})’(?={LETTER})", "'", chunk))
            out.append({"words": chunk.split(), "pos": ["X"] * len(chunk.split()), "count": 0,
                        "phonemes": " # ".join(phrase_phones(words))})
        if m:
            out.append({"words": [m.group()], "pos": ["PUNCT"], "count": 0, "phonemes": ""}); at = m.end()
    return out


def check_word_breaks():
    """Without web-espeak's phrases.patch, espeak says these phrases as one word, and their whole stretch loses its
    spellings. The hyphenated ones are one word only when the executable is patched as well as the dictionaries."""
    for phrase, words in {"eng": {"in the": 2, "no-one": 1}, "deu": {"es ist": 2, "es-ist": 1}}.get(LANGUAGE, {}).items():
        if len(espeak(phrase)) != words:
            sys.exit(f"{ESPEAK} doesn't say {phrase!r} as {words} word(s): build it and its data with web-espeak/phrases.patch (see web-espeak/README.md)")


if __name__ == "__main__":
    check_word_breaks()
    rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]
    with ThreadPoolExecutor(int(os.environ.get("WORKERS", "16"))) as pool:
        done = list(pool.map(lambda r: {**r, "grams": grams(r["text"])}, rows))
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in done)
