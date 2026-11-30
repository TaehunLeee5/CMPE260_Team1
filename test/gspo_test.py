import torch

from training.gspo import clipped_route_loss


def test_route_ratio():
    current = torch.tensor([0.8, 1.25]).log()
    old = torch.zeros_like(current)

    loss, ratio = clipped_route_loss(
        current, old, advantage=1.0, clip_range=0.2
    )

    torch.testing.assert_close(ratio, torch.tensor(1.0))
    torch.testing.assert_close(loss, torch.tensor(-1.0))
