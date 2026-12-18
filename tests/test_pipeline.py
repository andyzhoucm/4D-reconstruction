'''Offline tests for the public Agent4D input contract.'''
import json
import tempfile
import unittest
from pathlib import Path
from experiments.agent4d.universal.pipeline.run import validate


class ManifestTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / 'manifest.json'
        self.job = dict(id='0123', frames='.', count=3, scene='A cover moves.',
                        targets=['cover', 'object'])
        for i in range(3):
            (self.root / f'{i:06}.png').touch()

    def check(self, *rows):
        self.path.write_text(json.dumps(rows))
        return validate(self.path)

    def test_complete(self):
        self.assertEqual(self.check(self.job)[0]['frames'], str(self.root.resolve()))

    def test_incomplete_or_shifted(self):
        with self.assertRaises(ValueError):
            self.check(dict(self.job, count=4))
        (self.root / '000000.png').rename(self.root / '000003.png')
        with self.assertRaises(ValueError):
            self.check(self.job)

    def test_duplicates_and_empty_subjects(self):
        with self.assertRaises(ValueError):
            self.check(self.job, self.job)
        with self.assertRaises(ValueError):
            self.check(dict(self.job, targets=[]))
