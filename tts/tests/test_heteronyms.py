"""Exercise the trainer without eSpeak, a voice download or paid compute."""
import json
import tempfile
from pathlib import Path
import unittest

from scripts.train_heteronyms import examples, publish, train


def contrast(stock_perfect=False):
    for split in ('train', 'dev', 'test'):
        for i in range(60):
            phone = 'a' if i % 3 else 'b'
            yield split, phone, phone if stock_perfect else 'a', [1 if phone == 'a' else -1] * 128


class HeteronymTests(unittest.TestCase):
    def test_split_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cells.jsonl'
            rows = [dict(text=text, grams=[dict(words=text.rstrip('!').split(), phonemes=phones)])
                    for text, phones in [('Ab cd', 'a # b'), ('Ab cd', 'a # b'),
                                         ('ab cd!', 'a # b'), ('A b', 'a')]]
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            first, second = examples(path)
            self.assertEqual(first[1:], second[1:])
            self.assertEqual(first[2:], (['ab', 'cd'], ['a', 'b']))

    def test_winner(self):
        head, report = train(list(contrast()))
        self.assertEqual(head['phones'], ['a', 'b'])
        self.assertEqual(report['test']['baseline'], 40)
        self.assertEqual(report['test']['corrected'], 60)
        self.assertEqual(report['test']['losses'], 0)
        # Test labels must not change admission, the head or its threshold.
        flipped = [(s, 'a' if s == 'test' else g, b, x) for s, g, b, x in contrast()]
        self.assertEqual(head, train(flipped)[0])

    def test_fallback(self):
        self.assertIsNone(train(list(contrast(True)))[0])
        constant = [(s, g, 'c', [1.] * 128) for s, g, b, x in contrast()]
        self.assertIsNone(train(constant)[0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'heads.json'
            publish({'x': list(contrast())}, {}, 'eng', path, 257)
            self.assertEqual(json.loads(path.read_text())['heads'], {})
