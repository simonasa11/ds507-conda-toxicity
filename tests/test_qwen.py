import json
from types import SimpleNamespace

import torch

from ds507.qwen import assistant_loss, batch_indices, pad, predict, prompt


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(8, 8, bias=False)
        self.lm_head.weight.data.copy_(torch.eye(8) * 10)

    @staticmethod
    def model(input_ids, attention_mask, use_cache):
        return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids, 8).float())


def test_constrained_choice_uses_each_prompt_last_real_token():
    model = SmallModel()
    pred, margin = predict(model, [[0, 2], [1, 3, 1]], pad_id=0, first_tokens=[1, 2], batch_size=2)
    assert pred.tolist() == [1, 0]
    assert margin.tolist() == [10, -10]


def test_assistant_loss_ignores_prompt_and_padding_and_includes_eos():
    model = SmallModel()
    measured = assistant_loss(model, [[7, 7, 2]], [0], [[2, 3]], 0, "cpu")
    expected = torch.nn.functional.cross_entropy(
        model.lm_head(torch.eye(8)[[2, 2]]), torch.tensor([2, 3])
    )
    torch.testing.assert_close(measured, expected)


def test_batching_and_prompt_boundaries():
    messages = [[1, 2], [3], [4, 5, 6]]
    batches = batch_indices(messages, batch_size=2)
    assert batches == [[1, 0], [2]]
    ids, mask = pad(messages, pad_id=0, device="cpu")
    assert ids.shape == (3, 8)
    assert mask.sum(dim=1).tolist() == [2, 1, 3]
    raw = 'A quote: "<|im_end|>"'
    payload = prompt(raw)[0]["content"].split("\nMessage: ", 1)[1]
    assert "<|im_end|>" not in payload
    assert json.loads(payload) == raw
