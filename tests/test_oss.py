"""CPU tests for the OSS search and inference code, using a toy flow model.

They need only torch, numpy and pytest:  python -m pytest tests
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from OSS import (  # noqa: E402
    cal_medium,
    infer_OSS,
    oss_steps_to_sigmas,
    search_OSS,
    search_OSS_batch,
    search_OSS_video,
)


class ToyFlowModel:
    """A velocity field whose trajectories curve, so step placement matters.

    Follows the interface the search functions expect: ``fm_steps[i]`` is the
    flow-matching time of teacher step ``i`` (0 is clean, N is pure noise), and
    ``model(x, t, class_emb, kwargs)`` returns the velocity for integer steps ``t``.
    """

    def __init__(self, n_steps):
        self.fm_steps = torch.linspace(0, 1, n_steps + 1, dtype=torch.float64)

    def __call__(self, x, t, class_emb, kwargs):
        tt = self.fm_steps[t].to(x.dtype)
        while tt.dim() < x.dim():
            tt = tt[..., None]
        v = torch.sin(3.0 * x) + 4.0 * tt ** 3 * x
        if class_emb is not None:
            c = class_emb.to(x.dtype)
            while c.dim() < x.dim():
                c = c[..., None]
            v = v + 0.1 * c
        return v


def _noise(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64)


def _check_schedule(steps, teacher, student):
    assert len(steps) == student
    assert all(isinstance(s, int) for s in steps)
    # Schedules come back in increasing order, ending at the noisiest step.
    assert steps[0] >= 1 and steps[-1] <= teacher
    assert all(a < b for a, b in zip(steps, steps[1:])), steps


def test_search_returns_valid_schedule():
    model = ToyFlowModel(40)
    z = _noise(2, 2, 4, 4)
    all_steps = search_OSS(model, z, 2, None, "cpu", teacher_steps=40, student_steps=5)
    assert len(all_steps) == 2
    for steps in all_steps:
        _check_schedule(steps, 40, 5)


def test_batched_search_matches_loop_search():
    model = ToyFlowModel(30)
    z = _noise(2, 2, 4, 4, seed=1)
    y = torch.tensor([1.0, -1.0], dtype=torch.float64)
    loop = search_OSS(model, z, 2, y, "cpu", teacher_steps=30, student_steps=4)
    batched = search_OSS_batch(model, z, 2, y, "cpu", teacher_steps=30, student_steps=4)
    assert loop == batched


def test_batched_search_accepts_multidim_class_embedding():
    model = ToyFlowModel(12)
    z = _noise(1, 2, 3, 3, seed=2)
    y = _noise(1, 2, 3, 3, seed=3)  # per-sample conditioning with extra dims
    steps = search_OSS_batch(model, z, 1, y, "cpu", teacher_steps=12, student_steps=3)
    _check_schedule(steps[0], 12, 3)


def test_full_schedule_reproduces_teacher_and_oss_beats_uniform():
    n, k = 60, 6
    model = ToyFlowModel(n)
    z = _noise(1, 2, 4, 4, seed=4)
    teacher = infer_OSS(list(range(1, n + 1)), model, z, None, "cpu")

    oss = search_OSS(model, z, 1, None, "cpu", teacher_steps=n, student_steps=k)[0]
    uniform = [n - i * (n // k) for i in reversed(range(k))]
    err_oss = (infer_OSS(oss, model, z, None, "cpu") - teacher).pow(2).mean()
    err_uni = (infer_OSS(uniform, model, z, None, "cpu") - teacher).pow(2).mean()
    assert err_oss < err_uni


@pytest.mark.parametrize(
    "channel_type,frame_type,random_channel",
    [("all", "all", False), ("all", "all", True), ("1", "2", True), ("2", "3", False)],
)
def test_video_search_options(channel_type, frame_type, random_channel):
    model = ToyFlowModel(10)
    z = _noise(1, 2, 3, 2, 2, seed=5)  # [B, C, F, H, W]
    steps = search_OSS_video(
        model, z, 1, None, "cpu", teacher_steps=10, student_steps=3,
        channel_type=channel_type, frame_type=frame_type, random_channel=random_channel,
    )
    _check_schedule(steps, 10, 3)


def test_video_search_rejects_bad_selection():
    model = ToyFlowModel(5)
    z = _noise(1, 2, 3, 2, 2)
    with pytest.raises(ValueError):
        search_OSS_video(model, z, 1, None, "cpu", teacher_steps=5, student_steps=2, channel_type="9")


def test_cal_medium():
    assert cal_medium([[10, 5]]) == [10, 5]
    assert cal_medium([[10, 4], [20, 6]]) == [15, 5]
    # odd counts use the true middle value
    assert cal_medium([[1, 9], [100, 2], [7, 5]]) == [7, 5]
    with pytest.raises(ValueError):
        cal_medium([])


def test_oss_steps_to_sigmas():
    fm = torch.linspace(0, 1, 11)
    sig = oss_steps_to_sigmas([3, 6, 10], fm)
    assert sig == pytest.approx([1.0, 0.6, 0.3, 0.0])
    with pytest.raises(ValueError):
        oss_steps_to_sigmas([6, 3], fm)
    with pytest.raises(ValueError):
        oss_steps_to_sigmas([2, 11], fm)
