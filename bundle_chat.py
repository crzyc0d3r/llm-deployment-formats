"""Chat with the single-file bundle on a "bare machine".

Deliberately imports only the bundle reader — no model/ package, no training
code — to prove the bundle really is self-contained.

Usage: python bundle_chat.py artifacts/model.tlmb "the model "
"""

import sys

from formats import f03_gguf_style


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python bundle_chat.py <bundle.tlmb> [prompt]")
    path = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else "the model "
    _params, _config, _vocab, template = f03_gguf_style.load(path)
    print(f"chat template shipped in the bundle: {template!r}")
    print(f3 := f03_gguf_style.generate(path, prompt, n=200, temperature=0.7))
    assert f3.startswith(prompt.lower())


if __name__ == "__main__":
    main()
