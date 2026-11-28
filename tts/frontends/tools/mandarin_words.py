"""Build the Mandarin segmentation vocabulary from validation-excluded teacher rows."""
import json
import sys

words = {word for line in sys.stdin for gram in json.loads(line)["grams"] for word in gram["words"]
         if 1 < len(word) <= 12 and all("\u3400" <= ch <= "\u9fff" for ch in word)}
print("\n".join(sorted(words)))
