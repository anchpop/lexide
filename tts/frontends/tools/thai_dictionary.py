"""Build Pizza's Thai dictionary from the Kaikki English Wiktionary Thai extract.
Usage: python thai_dictionary.py kaikki.org-dictionary-Thai.jsonl < train.jsonl
The training corpus supplies surface frequencies only. IPA comes from Wiktionary.
"""
import json
import re
import sys
from collections import Counter

counts = Counter(w for row in map(json.loads, sys.stdin) for g in row["grams"] for w in g["words"])
tones = {"˧": "1", "˨˩": "2", "˥˩": "3", "˦˥": "4", "˩˩˦": "5"}
phones = re.compile(r"tɕʰ?|[kpt]ʰ|[iuɯ]ə|[aiuɯeɛoɔə]ː?|[bpmfdtnsrlkŋwjhʔ]")
def transcribe(ipa):
    result = []
    last_vowel = None
    for syllable in ipa.strip("/.").split("."):
        match = re.fullmatch(r"(.+?)([˧˨˩˦˥]+)", syllable)
        if not match or match[2] not in tones:
            return
        bare = match[1].replace("͡", "").replace("̚", "").replace("ɤ", "ə")
        bare = re.sub("([iuɯ])a̯", r"\1ə", bare)
        # The training label set omits the predictable final glottal closure.
        bare = bare.removesuffix("ʔ") if len(bare) > 1 else bare
        units = phones.findall(bare)
        if "".join(units) != bare:
            return
        for unit in units:
            if unit[0] in "aiuɯeɛoɔə":
                last_vowel = len(result)
                result.append(unit + tones[match[2]])
            elif result and result[-1] == unit:
                result[-1] += "ː"
            else:
                result.append(unit)
    if last_vowel is not None:
        result[last_vowel] = "ˈ" + result[last_vowel]
        return " ".join(result)
entries = {}
syllables = {}
with open(sys.argv[1]) as f:
    for row in map(json.loads, f):
        word = row["word"]
        if not re.fullmatch("[ก-๙]+", word):
            continue
        sounds = row.get("sounds", [])
        ipa = next((s["ipa"] for s in sounds if s.get("ipa", "").startswith("/")), "")
        labels = transcribe(ipa)
        if not labels:
            continue
        entries.setdefault(word, labels)
        spelling = next((s.get("other", "") for s in sounds if "Phonemic" in s.get("raw_tags", [])), "")
        parts = re.split("[- ]+", spelling)
        readings = ipa.strip("/.").split(".")
        if len(parts) == len(readings):
            for part, reading in zip(parts, readings):
                if re.fullmatch("[ก-๙]+", part) and (labels := transcribe(reading)):
                    syllables.setdefault(part, labels)
for word, labels in sorted((syllables | entries).items()):
    print(word, labels, max(1, counts[word]), sep="\t")
