"""Declared neural pooling and activation parameters must affect execution."""

import pytest

from nirs4all.utils import is_available


def test_torch_pooling_matches_declared_tokens():
    torch = pytest.importorskip("torch")
    from nirs4all.operators.models.pytorch.spectral_transformer import SpectralTransformer

    model = SpectralTransformer((1, 32), embed_dim=8, depth=0, num_heads=2, patch_size=8,
                                dropout=0, drop_path=0, pool="mean")
    model.eval()
    x = torch.arange(64, dtype=torch.float32).reshape(2, 1, 32) / 64
    tokens = model.patch_embed(x)
    tokens = torch.cat([model.cls_token.expand(2, -1, -1), tokens], dim=1)
    tokens = model.norm(model.pos_embed(tokens))
    expected = model.head(tokens[:, 1:].mean(dim=1))
    with torch.no_grad():
        assert torch.allclose(model(x), expected)
        model.pool = "cls"
        assert torch.allclose(model(x), model.head(tokens[:, 0]))
    with pytest.raises(ValueError, match="pool"):
        SpectralTransformer((1, 32), pool="other")


def test_torch_identity_activation_and_unknown_names():
    torch = pytest.importorskip("torch")
    from nirs4all.operators.models.pytorch.nicon import get_activation

    x = torch.tensor([-1., 2.])
    assert torch.equal(get_activation(None)(x), x)
    with pytest.raises(ValueError, match="Unknown activation"):
        get_activation("misspelled")


def test_jax_identity_activation_and_unknown_names():
    pytest.importorskip("flax")
    from nirs4all.operators.models.jax.nicon import get_activation

    marker = object()
    assert get_activation(None)(marker) is marker
    with pytest.raises(ValueError, match="Unknown activation"):
        get_activation("misspelled")


@pytest.mark.tensorflow
@pytest.mark.skipif(not is_available("tensorflow"), reason="TensorFlow not available")
def test_the_keras_networks_have_an_output_for_each_class_and_the_shape_of_the_spectra():
    from nirs4all.operators.models.tensorflow import generic
    from nirs4all.operators.models.tensorflow.nicon import decon_Sep_classification

    network = decon_Sep_classification((256, 1), num_classes=3)
    assert network.output_shape == (None, 3) and network.layers[-1].activation.__name__ == "softmax"
    for build, shape in ((generic.inception1D, (256, 1)), (generic.SEResNet_model, (512, 1))):
        assert build(shape, {}).input_shape == (None, *shape)


@pytest.mark.jax
@pytest.mark.skipif(not is_available("jax"), reason="JAX not available")
@pytest.mark.parametrize("classes", [2, 3])
def test_the_jax_classifiers_end_in_logits(classes):
    """The host of a run applies the sigmoid or the softmax: a second one would give other probabilities."""
    from flax import linen as nn

    from nirs4all.operators.models.jax import nicon

    names = [name for name, build in vars(nicon).items() if name.endswith("_classification") and callable(build)]
    assert len(names) == 10
    for name in names:
        last = getattr(nicon, name)((256, 1), num_classes=classes).layers[-1]
        assert isinstance(last, nn.Dense) and last.features == (1 if classes == 2 else classes), name
