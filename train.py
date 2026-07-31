"""Train the tiny character LM on the bundled corpus and hand back its state."""

import os

from model.tinylm import TinyLM
from model.tokenizer import CharTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")


def train(epochs: int = 10, verbose: bool = True):
    with open(CORPUS, encoding="utf-8") as fh:
        text = fh.read().lower()
    tok = CharTokenizer.from_text(text)
    model = TinyLM(vocab_size=len(tok), seed=0)
    ids = tok.encode(text * 3)          # tile the corpus for more windows
    model.fit(ids, epochs=epochs, verbose=verbose)
    return model, tok


if __name__ == "__main__":
    model, tok = train()
    print()
    print(model.generate(tok, "the model ", n=160, temperature=0.7))
