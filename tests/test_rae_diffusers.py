import pytest

torch = pytest.importorskip("torch")

from diffusers.models.transformers import RAEDDTTransformer2DModel
from diffusers.schedulers import RAEFlowMatchScheduler


def test_rae_ddt_transformer_forward():
    model = RAEDDTTransformer2DModel(
        in_channels=4,
        hidden_size=[32, 64],
        depth=[2, 1],
        num_heads=[4, 4],
        input_size=4,
        num_classes=10,
    )
    latents = torch.randn(2, 4, 4, 4)
    timesteps = torch.tensor([1.0, 0.5])
    class_labels = torch.tensor([1, 2])
    output = model(latents, timesteps, class_labels)
    assert output.sample.shape == latents.shape


def test_scheduler_ode_step():
    scheduler = RAEFlowMatchScheduler(mode="ode", time_dist_shift=4.0)
    sample = torch.ones(2, 4, 4, 4)
    velocity = torch.full_like(sample, 2.0)
    output = scheduler.step(velocity, torch.tensor([1.0]), sample, torch.tensor([0.5]))
    assert output.prev_sample.shape == sample.shape


def test_scheduler_time_shift():
    scheduler = RAEFlowMatchScheduler(time_dist_shift=4.0)
    timesteps = scheduler.set_timesteps(10)
    assert timesteps[0] == pytest.approx(1.0)
    assert timesteps[-1] == pytest.approx(0.0)
