"""Exercise the trainer without eSpeak, a voice download or a labelling model."""
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.train_heteronyms import NAMES, ROOT, heads, label, spans

TABLE = {'read': [dict(gloss='present', readings=['ɹ ˈiː d']), dict(gloss='past', readings=['ɹ ˈɛ d', 'ɹ ɛ d'])]}


def rows(stock):
    for i in range(200):
        yield dict(text=f'sentence {i}', word='read', span=(0, 4), sense=i % 2, stock=stock(i % 2))


class HeteronymTests(unittest.TestCase):
    def test_corrects_the_front_end(self):
        found = list(rows(lambda sense: 'ɹ ˈiː d'))
        features = np.array([[1, 0] if r['sense'] else [-1, 0] for r in found], 'f2')
        (word,), (weight,), report = heads(TABLE, found, features)
        self.assertEqual(word['readings'], [s['readings'] for s in TABLE['read']])
        self.assertEqual([int((weight @ x + word['bias']).argmax()) for x in ([-1, 0], [1, 0])], [0, 1])
        self.assertEqual(report['read']['after'], report['read']['held'])

    def test_leaves_a_front_end_that_is_right(self):
        found = list(rows(lambda sense: TABLE['read'][sense]['readings'][-1]))
        self.assertEqual(heads(TABLE, found, np.ones((200, 2), 'f2'))[0], [])

    def test_people_overrule_the_model(self):
        row = dict(text='I read it', word='read', span=(2, 6))
        self.assertEqual(label(TABLE, [row], {('I read it', 'read', 2, 6): 'ɹ ˈɛ d'}, 'eng', 'http://nowhere.invalid'), [1])

    def test_spans(self):
        self.assertEqual(spans('I read, then READ', ['i', 'read', 'then', 'read']), [(0, 1), (2, 6), (8, 12), (13, 17)])

    def test_lists(self):
        for language in NAMES:
            for word, senses in json.loads((ROOT / f'pizza/heteronyms/{language}.json').read_text(encoding='utf-8')).items():
                readings = [r for s in senses for r in s['readings']]
                self.assertGreater(len(senses), 1, word)
                self.assertEqual(len(readings), len(set(readings)), word)
                self.assertLessEqual(sum(not s['readings'] for s in senses), 1, word)
