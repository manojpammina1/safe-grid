from types import SimpleNamespace

import numpy as np

from safegrid.federated.donor_identity import donor_fingerprint


def test_donor_cache_identity_binds_exact_arrays_ba_order_and_feature_order():
    a = SimpleNamespace(
        feature_cols=["lag", "temperature"],
        x_train=np.array([[1.0, 2.0]], dtype=np.float32),
        y_train=np.array([3.0], dtype=np.float32),
        base_train=np.array([4.0], dtype=np.float32),
    )
    original = donor_fingerprint({"A": a})
    assert original == donor_fingerprint({"A": a})
    assert original != donor_fingerprint({"B": a})
    a.y_train[0] = 30.0
    assert original != donor_fingerprint({"A": a})
    a.y_train[0] = 3.0
    a.feature_cols.reverse()
    assert original != donor_fingerprint({"A": a})
