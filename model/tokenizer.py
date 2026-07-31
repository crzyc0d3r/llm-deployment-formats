"""Character-level tokenizer with a serializable vocabulary."""

from typing import Dict, List


class CharTokenizer:
    def __init__(self, vocab: List[str]):
        self.vocab = list(vocab)
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}
        self.fallback = self.stoi.get(" ", 0)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    def encode(self, text: str) -> List[int]:
        text = text.lower()
        return [self.stoi.get(ch, self.fallback) for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.vocab[int(i)] for i in ids)

    def __len__(self) -> int:
        return len(self.vocab)


# Metadata cargo for single-file bundles: how a chat message should be framed.
CHAT_TEMPLATE = "<|user|>\n{prompt}\n<|assistant|>\n"
