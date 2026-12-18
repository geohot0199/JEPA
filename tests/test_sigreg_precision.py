import pytest
import torch

from module import SIGReg


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sigreg_matches_fp32_computation_under_autocast(dtype):
    regularizer = SIGReg(num_proj=128)
    inputs = torch.randn(
        8, 32, 192, dtype=dtype, generator=torch.Generator().manual_seed(102)
    )

    def compute(autocast):
        proj = inputs.detach().requires_grad_()
        # Compare the same random directions without changing the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                loss = regularizer(proj)
        return loss.detach(), torch.autograd.grad(loss, proj)[0]

    reference_loss, reference_grad = compute(False)
    loss, grad = compute(True)
    assert loss.dtype == dtype
    torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
    torch.testing.assert_close(grad, reference_grad, rtol=0, atol=0)
