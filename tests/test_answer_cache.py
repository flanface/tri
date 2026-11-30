import numpy as np
import pytest

from tri.api import Catalog, Tri
from tri.infer.focus import ClassPrior


def test_answer_cache_checks_object_identity_and_configuration(monkeypatch):
    class Data:
        def __eq__(self, other):
            return True

    seen = []

    def class_prior(data, coords, catalog, k):
        seen.append((data, k))
        return object()

    monkeypatch.setattr(ClassPrior, "from_matrix", staticmethod(class_prior))
    tri = Tri(Catalog({}))
    tri.data, tri._Zdata = Data(), np.ones((1, 1))
    first = tri._class_prior()
    assert tri._class_prior() is first
    tri.data = Data()
    second = tri._class_prior()
    assert second is not first
    tri.cfg.infer.focus_k += 1
    assert tri._class_prior() is not second
    assert len(seen) == 3


def test_class_prior_lets_unexpected_errors_reach_caller(monkeypatch):
    def broken(*args):
        raise ValueError("invalid coordinates")

    monkeypatch.setattr(ClassPrior, "from_matrix", staticmethod(broken))
    tri = Tri(Catalog({}))
    tri.data, tri._Zdata = object(), np.ones((1, 1))
    with pytest.raises(ValueError, match="invalid coordinates"):
        tri._class_prior()
