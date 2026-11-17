import math

import torch

from grokking.model import GrokkingTransformer


def test_model_shape_and_initialization():
    torch.manual_seed(0)
    model = GrokkingTransformer()
    assert model(torch.tensor([[1, 2, 113], [5, 6, 113]])).shape == (2, 114)
    assert model.W_E.shape == (128, 114)
    assert model.W_pos.shape == (3, 128)
    assert model.W_Q.shape == (4, 32, 128)
    assert model.W_U.shape == (128, 114)
    assert torch.count_nonzero(model.b_in) == 0
    assert torch.count_nonzero(model.b_out) == 0
    expected_shapes = {
        "W_E": (128, 114), "W_pos": (3, 128),
        "W_Q": (4, 32, 128), "W_K": (4, 32, 128), "W_V": (4, 32, 128),
        "W_O": (128, 128), "W_in": (512, 128), "W_out": (128, 512),
        "W_U": (128, 114),
    }
    for name, shape in expected_shapes.items():
        parameter = getattr(model, name)
        expected_std = 1 / math.sqrt(114 if name == "W_U" else 128)
        assert tuple(parameter.shape) == shape
        assert abs(parameter.std().item() - expected_std) < 0.01, name
        assert abs(parameter.mean().item()) < 0.02, name
    assert not any(isinstance(layer, (torch.nn.LayerNorm, torch.nn.Dropout))
                   for layer in model.modules())


def test_causal_mask_keeps_earlier_hidden_states_unchanged():
    model = GrokkingTransformer().eval()
    a = torch.tensor([[1, 2, 113]])
    b = torch.tensor([[1, 8, 113]])
    with torch.no_grad():
        hidden_a = model.forward_hidden(a)
        hidden_b = model.forward_hidden(b)
    torch.testing.assert_close(hidden_a[:, 0], hidden_b[:, 0])
