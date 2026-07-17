"""Functional tests for all optimizers in the dion package.

Tests cover:
- Basic operation: each optimizer can run multiple steps without error
- Determinism: same seed produces same results
- Parameter update: parameters actually change after a step
- Mixed param groups: matrix params (ortho) + vector params (scalar opt)
- All optimizer-specific options (nesterov, cautious_wd, base_opt, etc.)
- Step timing: optimizer step takes measurable wall-clock time
"""

import pytest
import time
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CUDA_AVAILABLE = torch.cuda.is_available()

# Bump torch.compile cache size to avoid recompilation failures
# when the same compiled function sees different input shapes across tests.
torch._dynamo.config.cache_size_limit = 64


def _make_params(shapes, device=DEVICE):
    """Create parameters with deterministic values."""
    torch.manual_seed(42)
    return [torch.nn.Parameter(torch.randn(s, device=device)) for s in shapes]


def _run_steps(optimizer_cls, params, opt_kwargs, n_steps=3):
    """Run n optimizer steps with deterministic gradients."""
    opt = optimizer_cls(params, **opt_kwargs)
    for step in range(n_steps):
        torch.manual_seed(100 + step)
        for p in params:
            p.grad = torch.randn_like(p)
        opt.step()
    return [p.data.clone() for p in params]


# ---------------------------------------------------------------------------
# Muon megabatch cap (constructor and task partitioning are CPU-testable)
# ---------------------------------------------------------------------------


class TestMuonMegabatchCap:
    @pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "2"])
    def test_validation_rejects_non_positive_or_non_integer_values(self, value):
        from dion import Muon

        params = [torch.nn.Parameter(torch.randn(4, 4))]
        with pytest.raises(ValueError, match="positive non-bool integer or None"):
            Muon(params, max_megabatch_params=value)

    @pytest.mark.parametrize("value", [None, 1, 8])
    def test_validation_accepts_none_and_positive_integers(self, value):
        from dion import Muon

        params = [torch.nn.Parameter(torch.randn(4, 4))]
        opt = Muon(params, max_megabatch_params=value)
        assert opt.max_megabatch_params == value

    @pytest.mark.parametrize(
        ("cap", "expected_chunk_sizes"),
        [(None, [5]), (8, [5]), (2, [2, 2, 1])],
    )
    def test_same_shape_groups_are_sliced_without_omissions(
        self, monkeypatch, cap, expected_chunk_sizes
    ):
        import importlib

        from dion import Muon

        muon_module = importlib.import_module("dion.muon")
        params = [torch.nn.Parameter(torch.randn(4, 4)) for _ in range(5)]
        for p in params:
            p.grad = torch.randn_like(p)

        captured = []

        def capture_megabatch(**kwargs):
            captured.append(kwargs["X"])
            if False:
                yield

        monkeypatch.setattr(
            muon_module, "muon_update_megabatch_async", capture_megabatch
        )
        opt = Muon(params, max_megabatch_params=cap)
        list(opt._create_ortho_tasks(opt.param_groups))

        assert [len(chunk) for chunk in captured] == expected_chunk_sizes
        captured_ids = [id(p) for chunk in captured for p in chunk]
        assert captured_ids == [id(p) for p in params]
        assert len(captured_ids) == len(set(captured_ids))
        assert all("momentum" in opt.state[p] for p in params)


# ---------------------------------------------------------------------------
# Muon
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestMuon:
    def test_basic(self):
        from dion import Muon
        params = _make_params([(64, 128), (128, 64)])
        _run_steps(Muon, params, dict(lr=0.01))

    def test_determinism(self):
        from dion import Muon
        p1 = _make_params([(64, 128)])
        r1 = _run_steps(Muon, p1, dict(lr=0.01))
        p2 = _make_params([(64, 128)])
        r2 = _run_steps(Muon, p2, dict(lr=0.01))
        assert torch.equal(r1[0], r2[0])

    def test_params_change(self):
        from dion import Muon
        params = _make_params([(64, 128)])
        before = params[0].data.clone()
        _run_steps(Muon, params, dict(lr=0.01), n_steps=1)
        assert not torch.equal(params[0].data, before)

    def test_nesterov(self):
        from dion import Muon
        params = _make_params([(64, 128)])
        _run_steps(Muon, params, dict(lr=0.01, nesterov=True))

    def test_cautious_wd(self):
        from dion import Muon
        params = _make_params([(64, 128)])
        _run_steps(Muon, params, dict(lr=0.01, cautious_wd=True))

    def test_adjust_lr_options(self):
        from dion import Muon
        for adjust_lr in ["spectral_norm", "rms_norm", None]:
            params = _make_params([(64, 128)])
            _run_steps(Muon, params, dict(lr=0.01, adjust_lr=adjust_lr))

    def test_megabatch_same_shape(self):
        """Multiple same-shape params should be megabatched."""
        from dion import Muon
        params = _make_params([(64, 128)] * 5)
        _run_steps(Muon, params, dict(lr=0.01))

    def test_megabatch_cap_multi_step_parameter_and_state_parity(self):
        from dion import Muon

        torch.manual_seed(42)
        initial = [torch.randn(3, 16, 16, device=DEVICE) for _ in range(5)]
        uncapped_params = [torch.nn.Parameter(value.clone()) for value in initial]
        capped_params = [torch.nn.Parameter(value.clone()) for value in initial]
        common_kwargs = dict(
            lr=0.01,
            weight_decay=0.1,
            nesterov=True,
            adjust_lr="rms_norm",
            use_polar_express=False,
        )
        uncapped = Muon(uncapped_params, **common_kwargs)
        capped = Muon(capped_params, max_megabatch_params=2, **common_kwargs)

        for step in range(2):
            torch.manual_seed(100 + step)
            gradients = [torch.randn_like(p) for p in uncapped_params]
            for uncapped_param, capped_param, grad in zip(
                uncapped_params, capped_params, gradients
            ):
                uncapped_param.grad = grad.clone()
                capped_param.grad = grad.clone()
            uncapped.step()
            capped.step()

        for uncapped_param, capped_param in zip(uncapped_params, capped_params):
            # Batched GEMMs may select a different kernel at a chunk boundary;
            # equations and per-matrix reductions are unchanged, while BF16
            # roundoff can produce small parameter differences.
            torch.testing.assert_close(
                uncapped_param, capped_param, rtol=1e-4, atol=3e-4
            )
            torch.testing.assert_close(
                uncapped.state[uncapped_param]["momentum"],
                capped.state[capped_param]["momentum"],
                rtol=0,
                atol=0,
            )

        uncapped_state = uncapped.state_dict()
        capped_state = capped.state_dict()
        assert uncapped_state["param_groups"] == capped_state["param_groups"]
        assert uncapped_state["state"].keys() == capped_state["state"].keys()
        for param_id in uncapped_state["state"]:
            assert (
                uncapped_state["state"][param_id].keys()
                == capped_state["state"][param_id].keys()
            )
            for state_name in uncapped_state["state"][param_id]:
                torch.testing.assert_close(
                    uncapped_state["state"][param_id][state_name],
                    capped_state["state"][param_id][state_name],
                    rtol=0,
                    atol=0,
                )
        assert all(
            "max_megabatch_params" not in group
            for group in capped_state["param_groups"]
        )

        reloaded = Muon(
            [torch.nn.Parameter(value.clone()) for value in initial],
            max_megabatch_params=2,
            **common_kwargs,
        )
        reloaded.load_state_dict(uncapped_state)
        assert reloaded.max_megabatch_params == 2
        assert reloaded.state_dict()["param_groups"] == uncapped_state["param_groups"]
        for param, saved_state in zip(
            reloaded.param_groups[0]["params"], uncapped_state["state"].values()
        ):
            torch.testing.assert_close(
                reloaded.state[param]["momentum"],
                saved_state["momentum"],
                rtol=0,
                atol=0,
            )

    def test_mixed_shapes(self):
        """Different shapes go to different shape groups."""
        from dion import Muon
        params = _make_params([(64, 128), (128, 64), (32, 32)])
        _run_steps(Muon, params, dict(lr=0.01))


# ---------------------------------------------------------------------------
# NorMuon
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestNorMuon:
    def test_basic(self):
        from dion import NorMuon
        params = _make_params([(64, 128), (128, 64)])
        _run_steps(NorMuon, params, dict(lr=0.01))

    def test_determinism(self):
        from dion import NorMuon
        p1 = _make_params([(64, 128)])
        r1 = _run_steps(NorMuon, p1, dict(lr=0.01))
        p2 = _make_params([(64, 128)])
        r2 = _run_steps(NorMuon, p2, dict(lr=0.01))
        assert torch.equal(r1[0], r2[0])

    def test_params_change(self):
        from dion import NorMuon
        params = _make_params([(64, 128)])
        before = params[0].data.clone()
        _run_steps(NorMuon, params, dict(lr=0.01), n_steps=1)
        assert not torch.equal(params[0].data, before)

    def test_variance_neuron_state(self):
        """NorMuon should create and update variance_neuron state."""
        from dion import NorMuon
        params = _make_params([(64, 128)])
        opt = NorMuon(params, lr=0.01)
        params[0].grad = torch.randn_like(params[0])
        opt.step()
        state = opt.state[params[0]]
        assert "variance_neuron" in state
        assert state["variance_neuron"].shape == (64, 1)

    def test_megabatch_same_shape(self):
        from dion import NorMuon
        params = _make_params([(64, 128)] * 5)
        _run_steps(NorMuon, params, dict(lr=0.01))


# ---------------------------------------------------------------------------
# Dion2
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestDion2:
    def test_basic(self):
        from dion import Dion2
        params = _make_params([(64, 128), (128, 64)])
        _run_steps(Dion2, params, dict(lr=0.01))

    def test_determinism(self):
        from dion import Dion2
        p1 = _make_params([(64, 128)])
        r1 = _run_steps(Dion2, p1, dict(lr=0.01))
        p2 = _make_params([(64, 128)])
        r2 = _run_steps(Dion2, p2, dict(lr=0.01))
        assert torch.equal(r1[0], r2[0])

    def test_params_change(self):
        from dion import Dion2
        params = _make_params([(64, 128)])
        before = params[0].data.clone()
        _run_steps(Dion2, params, dict(lr=0.01), n_steps=1)
        assert not torch.equal(params[0].data, before)

    def test_fraction(self):
        """Different fraction values should work, including int (issue #39)."""
        from dion import Dion2
        for fraction in [0.1, 0.25, 0.5, 1.0, 1]:
            params = _make_params([(64, 128)])
            _run_steps(Dion2, params, dict(lr=0.01, fraction=fraction))

    def test_ef_decay(self):
        from dion import Dion2
        for ef_decay in [0.0, 0.5, 0.95, 1.0]:
            params = _make_params([(64, 128)])
            _run_steps(Dion2, params, dict(lr=0.01, ef_decay=ef_decay))

    def test_megabatch_same_shape(self):
        from dion import Dion2
        params = _make_params([(64, 128)] * 5)
        _run_steps(Dion2, params, dict(lr=0.01))

    def test_select_dim_rows_vs_cols(self):
        """Tall matrices select columns, wide select rows."""
        from dion import Dion2
        # Wide: rows < cols → select rows
        params = _make_params([(32, 128)])
        _run_steps(Dion2, params, dict(lr=0.01, verbose=True))
        # Tall: rows > cols → select cols
        params = _make_params([(128, 32)])
        _run_steps(Dion2, params, dict(lr=0.01, verbose=True))

    def test_3d_params_wide(self):
        """3D params (batch of wide matrices) should work with select_dim=-2."""
        from dion import Dion2
        params = _make_params([(4, 32, 128)])
        before = params[0].data.clone()
        _run_steps(Dion2, params, dict(lr=0.01, fraction=0.5), n_steps=3)
        assert not torch.equal(params[0].data, before)

    def test_3d_params_tall(self):
        """3D params (batch of tall matrices) should work with select_dim=-1."""
        from dion import Dion2
        params = _make_params([(4, 128, 32)])
        before = params[0].data.clone()
        _run_steps(Dion2, params, dict(lr=0.01, fraction=0.25), n_steps=3)
        assert not torch.equal(params[0].data, before)

    def test_3d_params_flatten(self):
        """3D params with flatten=True should flatten to 2D for ortho."""
        from dion import Dion2
        params = _make_params([(4, 32, 128)])
        _run_steps(Dion2, params, dict(lr=0.01, flatten=True), n_steps=3)

    def test_3d_megabatch(self):
        """Multiple 3D params with same shape should be megabatched."""
        from dion import Dion2
        params = _make_params([(4, 32, 64)] * 3)
        _run_steps(Dion2, params, dict(lr=0.01), n_steps=3)


# ---------------------------------------------------------------------------
# Mixed param groups (matrix + scalar)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestMixedParamGroups:
    def _make_model_params(self):
        """Simulate a model with matrix weights + vector biases."""
        torch.manual_seed(42)
        weights = [
            torch.nn.Parameter(torch.randn(64, 128, device=DEVICE)),
            torch.nn.Parameter(torch.randn(128, 64, device=DEVICE)),
        ]
        biases = [
            torch.nn.Parameter(torch.randn(64, device=DEVICE)),
            torch.nn.Parameter(torch.randn(128, device=DEVICE)),
        ]
        return weights, biases

    def test_muon_with_adamw_scalars(self):
        from dion import Muon
        weights, biases = self._make_model_params()
        opt = Muon([
            {"params": weights},
            {"params": biases, "algorithm": "adamw"},
        ], lr=0.01)
        for step in range(3):
            for p in weights + biases:
                p.grad = torch.randn_like(p)
            opt.step()

    def test_normuon_with_lion_scalars(self):
        from dion import NorMuon
        weights, biases = self._make_model_params()
        opt = NorMuon([
            {"params": weights},
            {"params": biases, "algorithm": "lion"},
        ], lr=0.01)
        for step in range(3):
            for p in weights + biases:
                p.grad = torch.randn_like(p)
            opt.step()

    def test_dion2_with_adamw_scalars(self):
        from dion import Dion2
        weights, biases = self._make_model_params()
        opt = Dion2([
            {"params": weights},
            {"params": biases, "algorithm": "adamw"},
        ], lr=0.01)
        for step in range(3):
            for p in weights + biases:
                p.grad = torch.randn_like(p)
            opt.step()


# ---------------------------------------------------------------------------
# Hyperparameter validation
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestValidation:
    def test_muon_invalid_lr(self):
        from dion import Muon
        with pytest.raises(ValueError):
            Muon(_make_params([(32, 64)]), lr=-0.01)

    def test_normuon_invalid_mu(self):
        from dion import NorMuon
        with pytest.raises(ValueError):
            NorMuon(_make_params([(32, 64)]), mu=-1.0)

    def test_dion2_invalid_fraction(self):
        from dion import Dion2
        with pytest.raises(ValueError):
            Dion2(_make_params([(32, 64)]), fraction=0.0)
        with pytest.raises(ValueError):
            Dion2(_make_params([(32, 64)]), fraction=1.5)

    def test_invalid_adjust_lr(self):
        from dion import Muon
        with pytest.raises(ValueError):
            Muon(_make_params([(32, 64)]), adjust_lr="invalid")

    def test_1d_param_rejected(self):
        """Ortho optimizers should reject 1D parameters."""
        from dion import Muon
        params = [torch.nn.Parameter(torch.randn(64, device=DEVICE))]
        opt = Muon([{"params": params}], lr=0.01)
        params[0].grad = torch.randn_like(params[0])
        with pytest.raises(AssertionError):
            opt.step()


# ---------------------------------------------------------------------------
# No-grad params (some params have no gradient)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestSparseGradients:
    def test_some_params_no_grad(self):
        """Optimizer should handle params with no gradient gracefully."""
        from dion import Muon
        params = _make_params([(64, 128), (64, 128), (64, 128)])
        opt = Muon(params, lr=0.01)
        # Only give gradients to first and third params
        params[0].grad = torch.randn_like(params[0])
        params[2].grad = torch.randn_like(params[2])
        opt.step()  # Should not crash

    def test_no_grads_at_all(self):
        """Step with zero gradients should be a no-op."""
        from dion import Muon
        params = _make_params([(64, 128)])
        before = params[0].data.clone()
        opt = Muon(params, lr=0.01)
        opt.step()
        assert torch.equal(params[0].data, before)


# ---------------------------------------------------------------------------
# Step timing
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestTiming:
    def test_optimizer_step_takes_time(self):
        """Optimizer step should take measurable wall-clock time."""
        from dion import Muon
        params = _make_params([(256, 512)] * 10)
        opt = Muon(params, lr=0.01)
        for p in params:
            p.grad = torch.randn_like(p)

        # Warmup (torch.compile)
        opt.step()
        for p in params:
            p.grad = torch.randn_like(p)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        elapsed_ms = 1000 * (time.perf_counter() - t0)

        # Step should complete in reasonable time (> 0, < 10s)
        assert elapsed_ms > 0, "Step took zero time"
        assert elapsed_ms < 10_000, f"Step took too long: {elapsed_ms:.0f}ms"

    def test_timer_accumulates_across_steps(self):
        """Simulated training timer should accumulate monotonically."""
        from dion import NorMuon
        params = _make_params([(64, 128)] * 3)
        opt = NorMuon(params, lr=0.01)

        training_time_ms = 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        prev_time = 0.0
        for step in range(5):
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()

            torch.cuda.synchronize()
            training_time_ms = 1000 * (time.perf_counter() - t0)
            assert training_time_ms > prev_time, (
                f"Timer did not advance: step {step}, "
                f"prev={prev_time:.2f}ms, now={training_time_ms:.2f}ms"
            )
            prev_time = training_time_ms

    def test_perf_counter_resolution(self):
        """time.perf_counter should have sub-millisecond resolution."""
        t0 = time.perf_counter()
        # Busy wait briefly
        x = 0
        for _ in range(1000):
            x += 1
        t1 = time.perf_counter()
        # Should register nonzero time
        assert t1 > t0
