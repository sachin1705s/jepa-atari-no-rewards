"""Regression tests: calibration must not erase an unvisited EMA teacher."""
import copy
import pytest
import torch
from torch import nn
from aqmario.model import recalibrate_bn


class SmallEncoder(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.bn = nn.BatchNorm1d(2)
        self.dropout = nn.Dropout(.5)

    def forward(self, x):
        return self.bn(self.dropout(x * self.scale))


class SmallEMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SmallEncoder(1)
        self.target_encoder = SmallEncoder(2)


def batches():
    return [torch.tensor([[1., 3.], [3., 7.]]), torch.tensor([[5., 1.], [7., 5.]])]


def test_student_and_teacher_calibrate_on_their_own_activations():
    m = SmallEMA().eval()
    parameters = {k: v.clone() for k, v in m.named_parameters()}
    assert recalibrate_bn(m, batches()) == 2
    assert m.encoder.bn.num_batches_tracked.item() == 2
    assert m.target_encoder.bn.num_batches_tracked.item() == 2
    torch.testing.assert_close(m.encoder.bn.running_mean, torch.tensor([4., 4.]))
    torch.testing.assert_close(m.target_encoder.bn.running_mean, torch.tensor([8., 8.]))
    torch.testing.assert_close(m.target_encoder.bn.running_var, 4 * m.encoder.bn.running_var)
    for name, p in m.named_parameters():
        torch.testing.assert_close(p, parameters[name], rtol=0, atol=0)


def test_modes_momenta_and_non_bn_state_are_preserved():
    m = SmallEMA().train()
    m.target_encoder.eval()
    m.encoder.bn.momentum = .23
    modes = [x.training for x in m.modules()]
    recalibrate_bn(m, batches(), max_batches=1)
    assert modes == [x.training for x in m.modules()]
    assert m.encoder.bn.momentum == .23
    assert m.target_encoder.bn.momentum == .1
    assert m.target_encoder.bn.num_batches_tracked.item() == 1


def test_empty_stream_does_not_erase_existing_statistics():
    m = SmallEMA()
    m.target_encoder.bn.running_mean.fill_(9)
    old = copy.deepcopy(m.state_dict())
    assert recalibrate_bn(m, []) == 0
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, old[k], rtol=0, atol=0)


def test_failed_calibration_rolls_back_statistics_and_modes():
    m = SmallEMA().train()
    m.target_encoder.eval()
    old = copy.deepcopy(m.state_dict())
    modes = [x.training for x in m.modules()]

    def broken():
        yield batches()[0]
        raise RuntimeError('input failed')

    with pytest.raises(RuntimeError, match='input failed'):
        recalibrate_bn(m, broken())
    assert modes == [x.training for x in m.modules()]
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, old[k], rtol=0, atol=0)
