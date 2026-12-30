import tempfile
import unittest
from pathlib import Path

from src.tokenizer import BASE_VOCAB, BPETokenizer

TEXTS = [
    "বাংলা ভাষা আমাদের মাতৃভাষা। বাংলা ভাষায় আমরা কথা বলি।",
    "বর্ণবুনন একটি ছোট্ট বাংলা ভাষার মডেল। যুক্তাক্ষর আর কার শেখা কঠিন।",
    "খুলনা শহরে রূপসা নদী বয়ে গেছে। নদীর পাড়ে মানুষের ভিড়।",
] * 8


class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.train(TEXTS, vocab_size=420)

    def test_vocab_size(self):
        self.assertLessEqual(self.tok.vocab_size, 420)
        self.assertGreater(self.tok.vocab_size, BASE_VOCAB)

    def test_round_trip_bengali(self):
        for text in TEXTS + ["অজানা শব্দ ঝঞ্ঝাট! ১২৩৪৫", "Hello বাংলা 🙂 mixed 42"]:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_no_oov_for_unseen_characters(self):
        text = "ঞ্ঝঞ্ঝ ঋৃক্‌ষ্ণ ☃ 𝕳𝖊𝖑𝖑𝖔"
        self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_bos_eos(self):
        ids = self.tok.encode("বাংলা", add_bos=True, add_eos=True)
        self.assertEqual((ids[0], ids[-1]), (1, 2))
        self.assertEqual(self.tok.decode(ids), "বাংলা")

    def test_merges_compress(self):
        raw_bytes = len("বাংলা ভাষা".encode("utf-8"))
        self.assertLess(len(self.tok.encode("বাংলা ভাষা")), raw_bytes)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            self.tok.save(path)
            loaded = BPETokenizer.load(path)
            text = "বর্ণবুনন শেখে বুননের নিয়ম।"
            self.assertEqual(loaded.encode(text), self.tok.encode(text))
            self.assertEqual(loaded.vocab_size, self.tok.vocab_size)


if __name__ == "__main__":
    unittest.main()
