from mini_transformer.tokenizer import CharTokenizer


def test_vocab_size_matches_unique_chars():
    tok = CharTokenizer("abcabc")
    assert tok.vocab_size == 3


def test_encode_decode_roundtrip():
    tok = CharTokenizer("hello world")
    text = "hello"
    assert tok.decode(tok.encode(text)) == text


def test_save_and_load_roundtrip(tmp_path):
    tok = CharTokenizer("hello world")
    path = tmp_path / "vocab.json"
    tok.save(str(path))
    loaded = CharTokenizer.load(str(path))
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("hello") == tok.encode("hello")
