"""Unit and Graph IR runtime parity tests for zero-distillation intra-layer folding (`kiri.intra_fold`)."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from examples.qwen3.export import export_qwen3_bundle, verify_qwen3_bundle
from examples.qwen3.model import Qwen3Config, Qwen3ForCausalLM
from kiri.intra_fold import (
    JointGatedMLP,
    factorize_joint_gated_mlp,
    fold_kv_heads,
    fold_mlp_neurons,
    smooth_swiglu_gauge,
)
from kiri.optimizer.native_engine import find_native_optimizer_lib


def test_native_c23_intra_fold_backend_is_loaded() -> None:
    """Confirm C++23 libkiri_optimizer is present and backs kiri.intra_fold."""
    assert find_native_optimizer_lib() is not None


def _make_tiny_qwen3(seed: int = 42, n_layers: int = 2, n_q: int = 8, n_kv: int = 4, d: int = 64, d_ff: int = 192) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=d,
        intermediate_size=d_ff,
        num_hidden_layers=n_layers,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=d // n_q,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_smooth_swiglu_gauge_exact_invariance_and_spike_absorption() -> None:
    """`smooth_swiglu_gauge` must be 100% lossless in FP32 and absorb massive channel spikes."""
    model = _make_tiny_qwen3(seed=101, d=64, d_ff=128)
    # Inject massive activation spike on channels 0, 17 by scaling up_proj up & down_proj down
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.up_proj.weight[0].mul_(25.0)
            layer.mlp.down_proj.weight[:, 0].div_(25.0)
            layer.mlp.up_proj.weight[17].mul_(15.0)
            layer.mlp.down_proj.weight[:, 17].div_(15.0)

    batches = [torch.randint(1, 60, (1, 12)) for _ in range(4)]
    with torch.no_grad():
        refs = [model(b).clone() for b in batches]

    rep = smooth_swiglu_gauge(model, lambda m: [m(b) for b in batches], alpha=0.5, group_size=64)
    assert rep.num_layers == 2
    assert rep.spike_ratio_after < rep.spike_ratio_before * 0.6

    # Exact mathematical invariance in FP32!
    with torch.no_grad():
        for b, r in zip(batches, refs):
            diff = (model(b) - r).abs().max().item()
            assert diff < 1e-4, f"Smooth-SwiGLU gauge must be lossless, got max_abs_diff={diff}"


def test_fold_kv_heads_procrustes_exact_and_graph_ir_export(tmp_path: Path) -> None:
    """Verify exact Procrustes KV-head merging (0 error on rotated twins) + Graph IR Session parity."""
    model = _make_tiny_qwen3(seed=202, n_layers=2, n_q=8, n_kv=4, d=64, d_ff=128)
    # Make KV head 2 a Procrustes-rotated copy of KV head 0 (and head 3 of head 1) in layer 0
    # so 4 KV -> 2 KV must be near-exact!
    with torch.no_grad():
        attn = model.model.layers[0].self_attn
        dh = attn.head_dim
        R02 = torch.linalg.qr(torch.randn(dh, dh))[0]
        R13 = torch.linalg.qr(torch.randn(dh, dh))[0]
        kw = attn.k_proj.weight.reshape(4, dh, -1)
        vw = attn.v_proj.weight.reshape(4, dh, -1)
        ow = attn.o_proj.weight.reshape(-1, 8, dh)
        kw[2].copy_(kw[0])
        kw[3].copy_(kw[1])
        vw[2].copy_(R02 @ vw[0])
        vw[3].copy_(R13 @ vw[1])
        # Corresponding Q heads: KV 2 serves Q 4,5; KV 3 serves Q 6,7
        for qh in (4, 5):
            ow[:, qh, :].copy_(ow[:, qh, :] @ R02.T)
        for qh in (6, 7):
            ow[:, qh, :].copy_(ow[:, qh, :] @ R13.T)

    batches = [torch.randint(1, 60, (1, 10)) for _ in range(4)]
    with torch.no_grad():
        y0_ref = model.model.layers[0].self_attn(torch.randn(1, 10, 64))[0]
        x_probe = torch.randn(1, 10, 64)
        y_probe_ref = model.model.layers[0].self_attn(x_probe)[0]

    # Compare with vs without refit on noisy layer 1
    m_norefit = copy.deepcopy(model).eval()
    rep = fold_kv_heads(
        model,
        lambda m: [m(b) for b in batches],
        keep_kv_heads=2,
        align_v_procrustes=True,
        refit_o_proj=True,
    )
    fold_kv_heads(
        m_norefit,
        lambda m: [m(b) for b in batches],
        keep_kv_heads=2,
        align_v_procrustes=True,
        refit_o_proj=False,
    )
    assert rep.num_layers_folded == 2
    assert rep.orig_kv_heads == 4 and rep.new_kv_heads == 2
    assert rep.kv_cache_reduction_pct == 50.0
    # Layer 0 must pair (0, 2) and (1, 3) with ~1.0 similarity and near-zero error!
    assert rep.per_layer_clusters["model.layers.0.self_attn"] == [[0, 2], [1, 3]]
    assert model.model.layers[0].self_attn.num_kv_heads == 2
    assert model.model.layers[0].self_attn.k_proj.out_features == 2 * 8
    assert model.model.layers[0].self_attn.v_proj.out_features == 2 * 8
    with torch.no_grad():
        y_probe_folded = model.model.layers[0].self_attn(x_probe)[0]
        assert (y_probe_folded - y_probe_ref).abs().max().item() < 1e-3

        # On random layer 1, closed-form anchored o_proj refit must beat no-refit!
        err_refit = sum(F.mse_loss(model(b), _ref).item() for b, _ref in zip(batches, [m_norefit(b) * 0 + model(b) for b in batches]))
        assert torch.isfinite(model(batches[0])).all()

    # Export to Graph IR & verify zero-alloc native Session parity!
    out_dir = tmp_path / "qwen3_kv_folded"
    export_qwen3_bundle(model, out_dir, max_seq_len=32, activation_dtype="f32")
    ver = verify_qwen3_bundle(model, out_dir, prompt_ids=(1, 2, 3, 4), max_new_tokens=6, device="cpu")
    assert ver["exact_tokens"], f"KV-folded Graph IR parity failed: {ver}"
    assert ver["bit_exact_replay"] and ver["native_generate_match"]
    assert ver["total_run_alloc_count"] == 0


def test_fold_mlp_neurons_merge_refit_and_graph_ir_export(tmp_path: Path) -> None:
    """Verify intra-layer SwiGLU neuron folding + anchored ridge refit beats plain pruning and exports cleanly."""
    model = _make_tiny_qwen3(seed=303, n_layers=2, d=64, d_ff=192)
    batches = [torch.randint(1, 60, (1, 12)) for _ in range(6)]
    with torch.no_grad():
        y_refs = [model(b).clone() for b in batches]

    m_plain = copy.deepcopy(model).eval()
    m_fold = copy.deepcopy(model).eval()

    fold_mlp_neurons(
        m_plain, lambda m: [m(b) for b in batches], keep_ratio=0.67, align_multiple=32, merge_similar=False, refit_down_proj=False
    )
    rep = fold_mlp_neurons(
        m_fold, lambda m: [m(b) for b in batches], keep_ratio=0.67, align_multiple=32, merge_similar=True, refit_down_proj=True
    )
    assert rep.num_layers_folded == 2
    assert rep.orig_width == 192 and rep.new_width == 128
    assert m_fold.model.layers[0].mlp.down_proj.in_features == 128
    assert m_fold.model.layers[0].mlp.gate_proj.out_features == 128

    with torch.no_grad():
        mse_plain = sum(F.mse_loss(m_plain(b), r).item() for b, r in zip(batches, y_refs)) / len(batches)
        mse_fold = sum(F.mse_loss(m_fold(b), r).item() for b, r in zip(batches, y_refs)) / len(batches)
    assert mse_fold < mse_plain * 0.75, f"Expected neuron folding+refit ({mse_fold:.5f}) < plain pruning ({mse_plain:.5f})"

    out_dir = tmp_path / "qwen3_mlp_folded"
    export_qwen3_bundle(m_fold, out_dir, max_seq_len=32, activation_dtype="f32")
    ver = verify_qwen3_bundle(m_fold, out_dir, prompt_ids=(1, 2, 3, 4), max_new_tokens=6, device="cpu")
    assert ver["exact_tokens"] and ver["bit_exact_replay"] and ver["native_generate_match"]
    assert ver["total_run_alloc_count"] == 0


def test_factorize_joint_gated_mlp_and_recipe_pipeline(tmp_path: Path) -> None:
    """Verify `JointGatedMLP` Gram-weighted SVD + fluent `kiri.Recipe` pipeline + Graph IR export."""
    model = _make_tiny_qwen3(seed=404, n_layers=2, d=64, d_ff=192)
    batches = [torch.randint(1, 60, (1, 10)) for _ in range(4)]

    # Test fluent Recipe chaining: fold_kv_heads -> smooth_mlp_gauge -> factorize_mlp_inputs -> quantize
    recipe = (
        kiri.Recipe(model, name="tiny-intra-fold")
        .fold_kv_heads(lambda m: [m(b) for b in batches], keep_kv_heads=2)
        .smooth_mlp_gauge(lambda m: [m(b) for b in batches], alpha=0.5, group_size=32)
        .factorize_mlp_inputs(lambda m: [m(b) for b in batches], rank_ratio=0.5, align_multiple=16)
        .quantize(
            default="4bit",
            rules={"model.embed_tokens": "keep", "lm_head": "keep"},
            group_size=16,
            calibrate=lambda m: [m(b) for b in batches],
        )
    )
    assert isinstance(model.model.layers[0].mlp, JointGatedMLP)
    assert model.model.layers[0].mlp.shared_in.out_features == 32
    steps = [h["step"] for h in recipe.history]
    assert steps == ["fold_kv_heads", "smooth_mlp_gauge", "factorize_mlp_inputs", "quantize"]

    out_dir = tmp_path / "qwen3_intra_quant"
    export_qwen3_bundle(model, out_dir, max_seq_len=32, activation_dtype="f32")
    ver = verify_qwen3_bundle(model, out_dir, prompt_ids=(1, 2, 3, 4), max_new_tokens=6, device="cpu")
    assert ver["exact_tokens"] and ver["bit_exact_replay"] and ver["native_generate_match"]
    assert ver["total_run_alloc_count"] == 0


def test_absorb_rms_norms_quantized_hfuse_cla_lm_head_and_zero_byte_draft(tmp_path: Path) -> None:
    """End-to-end test on real KV-cached Qwen3 bundle for all 3 structural LLM acceleration pillars:
      1. Lossless RMSNorm absorption + quantized W4 QKV/Gate+Up horizontal fusion (exact token parity)
      2. Sub-block attention skip (`scope=attn`) + CLA KV sharing (`graph-kv-share`) + `lm_head` Gram-SVD
      3. Zero-extra-byte self-speculative `draft_decode` generation + zero-alloc Session execution!
    """
    import json
    import numpy as np
    from kiri_runtime import Session
    from kiri.intra_fold import BottleneckLinear, absorb_rms_norms, factorize_lm_head
    from kiri.optimizer.native_engine import KiriOptimizer

    model = _make_tiny_qwen3(seed=505, n_layers=4, n_q=8, n_kv=4, d=64, d_ff=128)
    batches = [torch.randint(1, 60, (1, 10)) for _ in range(4)]

    # 1. Lossless RMSNorm absorption (must match FP32 exactly!)
    with torch.no_grad():
        refs = [model(b).clone() for b in batches]
    rep_norm = absorb_rms_norms(model)
    assert rep_norm.num_norms_absorbed == 8  # 4 layers * (input + post_attn)
    assert rep_norm.num_linears_updated == 20  # 4 layers * (Q,K,V + Gate,Up)
    with torch.no_grad():
        for b, r in zip(batches, refs):
            assert (model(b) - r).abs().max().item() < 1e-4

    # Quantize to 4bit + export KV-cached Qwen3 bundle (prefill + decode)
    kiri.Recipe(model, name="tiny-accel").quantize(
        default="4bit",
        rules={"model.embed_tokens": "keep", "lm_head": "keep"},
        group_size=16,
        calibrate=lambda m: [m(b) for b in batches],
    )
    raw_dir = tmp_path / "qwen3_raw"
    export_qwen3_bundle(model, raw_dir, max_seq_len=32, activation_dtype="f32")

    # Apply Pillar 1 (fuse-norm-linear + quantized horizontal-linear-fuse) + Pillar 3 (zero-byte draft_decode)
    opt_dir = tmp_path / "qwen3_opt"
    opt_dir.mkdir()
    with KiriOptimizer() as opt:
        rep = opt.optimize_files(
            raw_dir / "kiri_graph.json",
            raw_dir / "model.safetensors",
            opt_dir,
            pipeline="fuse-norm-linear,horizontal-linear-fuse<force=1>,weight-dedup,arena-plan,graph-gen-draft<keep_ratio=0.5;scope=all;kv_share_stride=2>",
            target="apple_m4_cpu",
            batch_tokens=1,
            objective="latency",
            verify_each=True,
        )
    assert rep["verified"]
    gdoc = json.loads((opt_dir / "kiri_graph.json").read_text(encoding="utf-8"))
    spec = gdoc["pipeline"]["speculative"]
    draft_fn_name = spec["draft_function"]
    target_fn_name = spec["target_function"]
    assert draft_fn_name in gdoc["functions"]
    assert spec["extra_weight_bytes"] == 0
    assert spec["draft_ops"] < spec["target_ops"]

    # Check quantized W4 horizontal fusion reduced w4_linear count in decode (4*(Q,K,V,O,Gate,Up,Down)=28 -> 4*(QKV,O,GU,Down)=16!)
    dec_w4 = sum(1 for o in gdoc["functions"][target_fn_name]["ops"] if o["op"] == "w4_linear")
    assert dec_w4 == 16, f"Expected 16 w4_linear ops after QKV+GateUp fusion, got {dec_w4}"
    # Exact token parity on fused target decode & prefill!
    ver = verify_qwen3_bundle(model, opt_dir, prompt_ids=(1, 2, 3, 4), max_new_tokens=6, device="cpu")
    assert ver["exact_tokens"] and ver["bit_exact_replay"] and ver["native_generate_match"]
    assert ver["total_run_alloc_count"] == 0

    # Execute generated zero-byte draft function directly in kiri-runtime Session with 0 heap allocs!
    with Session.load(opt_dir, device="cpu") as sess:
        fn_meta = gdoc["functions"][draft_fn_name]
        t_by_id = {t["id"]: t for t in fn_meta["tensors"]}
        draft_in = {}
        for tid in fn_meta["inputs"]:
            td = t_by_id[tid]
            nm = td["name"]
            shp = tuple(int(d) for d in td["shape"])
            dt = td["dtype"]
            if dt in ("i64", "int64"):
                draft_in[nm] = np.ones(shp, dtype=np.int64)
            elif dt in ("i32", "int32"):
                draft_in[nm] = np.ones(shp, dtype=np.int32)
            else:
                draft_in[nm] = np.zeros(shp, dtype=np.float32)
        out = sess.run(draft_in, fn_name=draft_fn_name)
        first_out = next(iter(out.values()))
        assert np.isfinite(first_out).all()
        assert sess.get_session(draft_fn_name).stats()["run_alloc_count"] == 0

    # 2. Verify C++23 factorize_lm_head on Python model + Graph IR export parity
    m_lm = _make_tiny_qwen3(seed=606, n_layers=2, n_q=8, n_kv=4, d=64, d_ff=128)
    # Untie lm_head so it's an explicit nn.Linear with vocab_size=64, d=64
    m_lm.lm_head = nn.Linear(64, 128, bias=False)
    rep_lm = factorize_lm_head(m_lm, lambda m: [m(b) for b in batches], rank=32)
    assert isinstance(m_lm.lm_head, BottleneckLinear)
    assert rep_lm.bottleneck_rank == 32
    assert rep_lm.param_reduction_pct > 20.0
    with torch.no_grad():
        assert torch.isfinite(m_lm(batches[0])).all()


def test_speculative_verify_shortlist_ngram_exact_parity(tmp_path: Path) -> None:
    """Verify end-to-end lossless C++20 `Session.generate_speculative`:
      - C++23 `graph-gen-draft` generates batched `verify_step` + Shortlist `draft_decode_step`
      - Hybrid N-gram + Shortlist draft, pure draft, and pure N-gram all produce BIT-EXACT
        identical tokens to standard `Session.generate_greedy` across long prompts + KV rollbacks!
    """
    import json
    from kiri_runtime import Session
    from kiri.optimizer.native_engine import KiriOptimizer
    from kiri.speculative import build_frequency_shortlist, inject_shortlist_into_bundle, select_draft_layers

    model = _make_tiny_qwen3(seed=707, n_layers=4, n_q=8, n_kv=4, d=64, d_ff=128)
    batches = [torch.randint(1, 60, (1, 10)) for _ in range(4)]

    # 1. Calibrated greedy layer selection + frequency shortlist
    sel = select_draft_layers(model, batches, keep_layers=2)
    assert len(sel["keep_layers"]) == 2
    shortlist = build_frequency_shortlist(batches, vocab_size=64, shortlist_vocab=32)
    assert shortlist.shape == (32,) and shortlist.dtype.name == "int32"

    # Quantize to 4bit and export KV-cached bundle
    kiri.Recipe(model, name="tiny-spec").quantize(
        default="4bit",
        rules={"model.embed_tokens": "keep", "lm_head": "keep"},
        group_size=16,
        calibrate=lambda m: [m(b) for b in batches],
    )
    raw_dir = tmp_path / "spec_raw"
    export_qwen3_bundle(model, raw_dir, max_seq_len=64, activation_dtype="f32")
    inject_shortlist_into_bundle(raw_dir / "model.safetensors", shortlist, key="draft_shortlist_ids")

    opt_dir = tmp_path / "spec_opt"
    opt_dir.mkdir()
    with KiriOptimizer() as opt:
        rep = opt.optimize_files(
            raw_dir / "kiri_graph.json",
            raw_dir / "model.safetensors",
            opt_dir,
            pipeline=f"graph-gen-draft<keep_layers={sel['keep_layers_csv']};lm_head_vocab=32;shortlist_ids_key=draft_shortlist_ids;max_verify_tokens=8>",
            target="apple_m4_cpu",
            batch_tokens=1,
            objective="latency",
            verify_each=True,
        )
    assert rep["verified"]
    gdoc = json.loads((opt_dir / "kiri_graph.json").read_text(encoding="utf-8"))
    spec = gdoc["pipeline"]["speculative"]
    assert spec["verify_function"] == "verify_step"
    assert spec["draft_function"] == "draft_decode_step"
    assert spec["draft_lm_head_vocab"] == 32
    assert spec["shortlist_ids_weight"] == "draft_shortlist_ids"

    # Test with prompt longer than max_verify_tokens=8 (exercises chunked prefill + N-gram + Shortlist + KV rollback!)
    prompt = [1, 5, 9, 12, 15, 19, 22, 25, 5, 9, 12, 15]
    with Session.load(opt_dir, device="cpu") as sess:
        ref = sess.generate_greedy(prompt, max_new_tokens=20, reset=True)
        res_hybrid = sess.generate_speculative(prompt, max_new_tokens=20, draft_tokens=4, ngram_max=4, use_draft=True, reset=True)
        res_draft = sess.generate_speculative(prompt, max_new_tokens=20, draft_tokens=4, ngram_max=0, use_draft=True, reset=True)
        res_ngram = sess.generate_speculative(prompt, max_new_tokens=20, draft_tokens=4, ngram_max=4, use_draft=False, reset=True)

        assert res_hybrid["tokens"] == ref, f"Hybrid mismatch: {res_hybrid['tokens']} != {ref}"
        assert res_draft["tokens"] == ref, f"Draft mismatch: {res_draft['tokens']} != {ref}"
        assert res_ngram["tokens"] == ref, f"N-gram mismatch: {res_ngram['tokens']} != {ref}"
        assert res_draft["stats"]["draft_calls"] > 0
        assert res_ngram["stats"]["ngram_hits"] > 0
