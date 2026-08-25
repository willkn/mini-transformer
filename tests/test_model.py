import torch

from mini_transformer.model import TransformerLM


def test_forward_shape_without_targets(tiny_model, tiny_config):
    ids = torch.randint(0, tiny_config.vocab_size, (2, 6))
    logits, loss = tiny_model(ids)
    assert logits.shape == (2, 6, tiny_config.vocab_size)
    assert loss is None


def test_forward_computes_loss_with_targets(tiny_model, tiny_config):
    ids = torch.randint(0, tiny_config.vocab_size, (2, 6))
    targets = torch.randint(0, tiny_config.vocab_size, (2, 6))
    logits, loss = tiny_model(ids, targets=targets)
    assert loss is not None
    assert loss.dim() == 0
    assert loss.item() > 0


def test_num_parameters_positive(tiny_model):
    assert tiny_model.num_parameters() > 0


def test_tied_weights_share_storage(tiny_config):
    tiny_config.tie_weights = True
    model = TransformerLM(tiny_config)
    embed_weight = model.token_embedding.embedding.weight
    head_weight = model.lm_head.weight
    assert embed_weight.data_ptr() == head_weight.data_ptr()


def test_causal_masking_ignores_future_tokens(tiny_model, tiny_config):
    tiny_model.eval()
    ids = torch.randint(0, tiny_config.vocab_size, (1, 6))
    ids_modified = ids.clone()
    ids_modified[:, -1] = (ids_modified[:, -1] + 1) % tiny_config.vocab_size

    with torch.no_grad():
        logits, _ = tiny_model(ids)
        logits_modified, _ = tiny_model(ids_modified)

    assert torch.allclose(logits[:, :-1], logits_modified[:, :-1], atol=1e-4)


def test_incremental_decoding_matches_full_forward(tiny_model, tiny_config):
    """KV-cache equivalence: step-by-step decoding must match a single full pass.

    This is the test to green-light once KV caching is implemented — it's the
    contract that lets `generate(..., use_cache=True)` be a drop-in speedup
    rather than a behavior change.
    """
    tiny_model.eval()
    ids = torch.randint(0, tiny_config.vocab_size, (1, 5))

    with torch.no_grad():
        full_logits, _ = tiny_model(ids)

        caches = tiny_model.init_kv_caches(max_batch_size=1, max_seq_len=5)
        step_logits = []
        for t in range(ids.shape[1]):
            logits, _ = tiny_model(ids[:, t : t + 1], kv_caches=caches, start_pos=t)
            step_logits.append(logits)
        incremental_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, incremental_logits, atol=1e-4)
