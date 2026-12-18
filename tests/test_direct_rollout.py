from types import SimpleNamespace

import pytest
import torch
from torch import nn

from jepa import JEPA


class _Encoder(nn.Module):
    def forward(self, pixels, **kwargs):
        return SimpleNamespace(last_hidden_state=pixels[:, None])


class _Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, 3, 1))
        self.windows = []

    def forward(self, states, actions):
        self.windows.append(actions.clone())
        return states + actions.cumsum(dim=1)


class _Actor(nn.Module):
    action_dim = 1

    def action_mean(self, current, intent, previous):
        return previous + 1


@pytest.mark.parametrize("prefix_length", [0, 2])
def test_direct_uses_the_same_action_windows_as_candidate_rollout(prefix_length):
    model = JEPA(_Encoder(), _Predictor(), nn.Identity(), intent_actor=_Actor())
    info = {
        "pixels": torch.zeros(1, 1, 1),
        "action": torch.tensor([[[10.0]]]),
        "goal": torch.zeros(1, 1, 1),
    }
    actions = torch.arange(11.0, 16.0).view(1, 5, 1)
    prefix = actions[:, :prefix_length] if prefix_length else None
    plan = model.get_action(info, horizon=5 - prefix_length, prefix_actions=prefix)

    # The actor sees the previous action. The predictor sees outgoing actions.
    torch.testing.assert_close(plan, actions[:, prefix_length:])
    windows = model.predictor.windows
    assert len(windows) == 5
    for end, window in enumerate(windows, start=1):
        torch.testing.assert_close(window, actions[:, max(0, end - 3) : end])

    expanded = {key: value[:, None] for key, value in info.items()}
    replay = model.rollout(expanded, actions[:, None])
    terminal = replay["predicted_emb"][0, 0, -1, 0].item()
    assert model.last_direct_diagnostics["terminal_latent_error"] == abs(terminal)
    assert model.last_direct_diagnostics["forward_calls"] == 5
