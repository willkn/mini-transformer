import torch

from mini_transformer.data import SequenceDataset, get_batch, load_text_dataset


def test_dataset_len_and_shapes():
    token_ids = list(range(20))
    ds = SequenceDataset(token_ids, block_size=4)
    x, y = ds[0]
    assert x.shape == (4,)
    assert y.shape == (4,)
    assert len(ds) == len(token_ids) - 4


def test_dataset_targets_are_shifted_by_one():
    token_ids = list(range(20))
    ds = SequenceDataset(token_ids, block_size=4)
    x, y = ds[0]
    assert torch.equal(y[:-1], x[1:])


def test_get_batch_shapes():
    token_ids = list(range(50))
    ds = SequenceDataset(token_ids, block_size=8)
    x, y = get_batch(ds, batch_size=5)
    assert x.shape == (5, 8)
    assert y.shape == (5, 8)


def test_load_text_dataset(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("abcdefghij" * 20)

    train_ds, val_ds, tokenizer = load_text_dataset(str(path), block_size=4, val_fraction=0.1)
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert tokenizer.vocab_size == 10
