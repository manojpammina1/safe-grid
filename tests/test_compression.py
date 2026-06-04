import numpy as np

from safegrid.federated.compression import (
    CompressionConfig,
    compress_client_upload,
    fraction_nonzero,
    magnitude_prune,
    parse_method_spec,
    sparse_payload_bytes,
    topk_mask_update,
    topk_payload_bytes,
)
from safegrid.models.fed_residual_mlp import parameter_bytes


def test_magnitude_prune_sparsity():
    params = [np.random.randn(500).astype(np.float32)]
    pruned = magnitude_prune(params, ratio=0.9)
    assert fraction_nonzero(pruned) < 0.15
    assert sparse_payload_bytes(pruned) < parameter_bytes(params)


def test_topk_keeps_large_deltas():
    global_p = [np.zeros(20, dtype=np.float32)]
    local = [np.arange(20, dtype=np.float32)]
    out = topk_mask_update(local, global_p, fraction=0.1)
    assert np.count_nonzero(out[0]) <= 4


def test_topk_payload_smaller_than_dense():
    global_p = [np.zeros(1000, dtype=np.float32)]
    local = [np.random.randn(1000).astype(np.float32)]
    assert topk_payload_bytes(local, global_p, 0.1) < parameter_bytes(local)


def test_compress_none_unchanged():
    p = [np.random.randn(8).astype(np.float32)]
    g = [np.zeros(8, dtype=np.float32)]
    out, stats = compress_client_upload(p, g, CompressionConfig(enabled=False))
    assert stats["compression_method"] == "none"
    assert np.allclose(out[0], p[0])


def test_parse_method_spec():
    c = parse_method_spec("magnitude:0.2")
    assert c.method == "magnitude"
    assert c.prune_ratio == 0.2


def test_quantize_reduces_upload_estimate():
    p = [np.random.randn(64).astype(np.float32)]
    g = [np.zeros(64, dtype=np.float32)]
    cfg = parse_method_spec("quantize:8")
    _, stats = compress_client_upload(p, g, cfg)
    assert stats["bytes_upload"] < parameter_bytes(p)
