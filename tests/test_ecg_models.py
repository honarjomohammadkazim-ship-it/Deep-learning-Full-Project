import numpy as np
import torch

from ml.ecg.metrics import evaluate_probs, tune_thresholds
from ml.ecg.models import MODELS, build_model, count_params
from ml.ecg.train import augment


def test_every_model_gives_one_logit_per_class():
    x = torch.randn(2, 12, 1000)
    for name in MODELS:
        m = build_model(name, n_leads=12, n_classes=5).eval()
        with torch.no_grad():
            assert m(x).shape == (2, 5), name
        assert count_params(m) > 10_000


def test_single_lead_model():
    m = build_model("seresnet1d", n_leads=1, n_classes=5).eval()
    with torch.no_grad():
        assert m(torch.randn(1, 1, 1000)).shape == (1, 5)


def test_attention_weights_sum_to_one():
    m = build_model("seresnet1d").eval()
    with torch.no_grad():
        m(torch.randn(1, 12, 1000))
    assert torch.allclose(m.last_attention.sum(-1), torch.ones(1), atol=1e-5)


def test_metrics_perfect_and_threshold_tuning():
    rng = np.random.default_rng(0)
    y = (rng.random((200, 3)) > 0.6).astype(float)
    p = y * 0.8 + 0.1
    m = evaluate_probs(y, p, ["a", "b", "c"], tune_thresholds(y, p))
    assert m["macro_auc"] == 1.0 and m["macro_f1"] == 1.0


def test_augment_keeps_shape_and_is_finite():
    x = np.random.randn(12, 1000).astype(np.float32)
    a = augment(x.copy())
    assert a.shape == x.shape and np.isfinite(a).all()
