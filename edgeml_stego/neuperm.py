"""NeuPerm-style permutation-symmetry sanitizer, for the defense closer.

NeuPerm (arXiv:2510.20367; and arXiv:2509.20399, "Defending against Stegomalware
in DNNs with Permutation Symmetry") observes that a DNN's neurons can be permuted
within a layer -- with a matching permutation of the next layer's inputs -- without
changing the function it computes. Any payload whose recovery depends on a fixed
*weight ordering* (LSB, EvilModel, QIM, and this project's quantization-native
codebook carrier are all position-dependent) is scrambled by that permutation,
while the model still runs. It is a zero-cost defender transform applied before
deployment.

This module reproduces that mechanism on the TinyML full-integer setting the
reframing asks about: a tiny, known-connectivity model (:class:`~edgeml_stego.
tinyml_zoo.TinyKWS`) where the matched permutation is exact. The defense-closer
finding it supports:

* Permutation sanitization **remains effective** against the quantization-native
  carrier on a tiny full-integer model -- it is a pure reindexing of the int8
  codes, so the deployed (quantized) function is preserved *bit-exactly* while
  the carrier's recovery collapses to chance.
* Therefore *passive* compression-as-sanitizer does **not** catch the
  quantization-native carrier (that is the whole point of the attack), but an
  *active* permutation pass does -- a concrete, deployable defender
  recommendation.

The arms race (future work): a permutation-*invariant* embedding would evade this
sanitizer. Not implemented; noted as the open direction.
"""

from __future__ import annotations

import numpy as np
import torch

from edgeml_stego.tinyml_zoo import TinyKWS


def _perm(n: int, rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy(rng.permutation(n).astype(np.int64))


@torch.no_grad()
def permute_tinykws(model: TinyKWS, seed: int = 0) -> TinyKWS:
    """Return a function-equivalent TinyKWS with permuted hidden channels.

    Applies matched permutations P1 (conv1 out / conv2 in), P2 (conv2 out /
    fc1 in) and P3 (fc1 out / fc2 in). The output layer is untouched, so the
    model computes exactly the same function (up to float round-off, which is
    zero here because only reindexing happens).
    """
    rng = np.random.default_rng(int(seed))
    out = TinyKWS(model.config)
    out.load_state_dict(model.state_dict())
    out.eval()

    p1 = _perm(model.config.conv1, rng)
    p2 = _perm(model.config.conv2, rng)
    p3 = _perm(model.config.fc1, rng)

    # conv1 output channels -> conv2 input channels
    out.conv1.weight.copy_(out.conv1.weight[p1])
    out.conv1.bias.copy_(out.conv1.bias[p1])
    out.conv2.weight.copy_(out.conv2.weight[:, p1])

    # conv2 output channels -> fc1 input features (GAP+flatten preserves order)
    out.conv2.weight.copy_(out.conv2.weight[p2])
    out.conv2.bias.copy_(out.conv2.bias[p2])
    out.fc1.weight.copy_(out.fc1.weight[:, p2])

    # fc1 output units -> fc2 input features
    out.fc1.weight.copy_(out.fc1.weight[p3])
    out.fc1.bias.copy_(out.fc1.bias[p3])
    out.fc2.weight.copy_(out.fc2.weight[:, p3])

    return out


sanitize = permute_tinykws


@torch.no_grad()
def function_preserved(
    model: TinyKWS, permuted: TinyKWS, *, trials: int = 4, atol: float = 1e-5
) -> bool:
    """Check the permuted model computes the same function on random inputs."""
    model.eval()
    permuted.eval()
    for t in range(trials):
        torch.manual_seed(100 + t)
        x = torch.randn(3, model.config.in_channels, 16, 16)
        if not torch.allclose(model(x), permuted(x), atol=atol):
            return False
    return True
