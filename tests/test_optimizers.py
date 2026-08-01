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


# ---------------------------------------------------------------------------
# MixedOrthogonal (per-group muon/normuon algorithm dispatch)
# ---------------------------------------------------------------------------


class TestMixedOrthogonalValidation:
    """Constructor and param-group normalization (CPU-testable, no step())."""

    def test_default_algorithm_applied_to_bare_groups(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal([{"params": params}], lr=0.01)
        group = opt.param_groups[0]
        assert group["algorithm"] == "muon"
        # Per-algorithm defaults are filled in for muon groups.
        assert group["adjust_lr"] == "keller_muon"
        assert group["nesterov"] is False

    def test_normuon_group_defaults(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [{"params": params, "algorithm": "normuon"}], lr=0.01
        )
        group = opt.param_groups[0]
        assert group["algorithm"] == "normuon"
        assert group["adjust_lr"] == "spectral_norm"
        assert group["nesterov"] is False
        assert group["muon_beta2"] == 0.95

    def test_explicit_group_overrides_preserved(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [
                {
                    "params": params,
                    "algorithm": "normuon",
                    "adjust_lr": "rms_norm",
                    "nesterov": True,
                    "muon_beta2": 0.9,
                }
            ],
            lr=0.01,
        )
        group = opt.param_groups[0]
        assert group["adjust_lr"] == "rms_norm"
        assert group["nesterov"] is True
        assert group["muon_beta2"] == 0.9

    def test_adamw_group_gets_no_ortho_defaults(self):
        from dion import MixedOrthogonal

        params = _make_params([(64,)])
        opt = MixedOrthogonal(
            [{"params": params, "algorithm": "adamw"}], lr=0.01
        )
        group = opt.param_groups[0]
        assert group["algorithm"] == "adamw"
        assert "adjust_lr" not in group
        assert "nesterov" not in group
        assert "muon_beta2" not in group

    def test_unknown_algorithm_rejected(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        with pytest.raises(ValueError, match="Unknown algorithm"):
            MixedOrthogonal([{"params": params, "algorithm": "shampoo"}], lr=0.01)
        with pytest.raises(ValueError, match="Unknown default_algorithm"):
            MixedOrthogonal([{"params": params}], lr=0.01, default_algorithm="shampoo")

    def test_aurora_group_defaults(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [{"params": params, "algorithm": "aurora"}], lr=0.01
        )
        group = opt.param_groups[0]
        assert group["algorithm"] == "aurora"
        assert group["adjust_lr"] == "keller_muon"
        assert group["nesterov"] is True
        assert group["pp_iterations"] == 2
        assert group["pp_beta"] == 0.5

    def test_aurora_explicit_group_overrides_preserved(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [
                {
                    "params": params,
                    "algorithm": "aurora",
                    "adjust_lr": "rms_norm",
                    "nesterov": True,
                    "pp_iterations": 3,
                    "pp_beta": 0.7,
                }
            ],
            lr=0.01,
        )
        group = opt.param_groups[0]
        assert group["adjust_lr"] == "rms_norm"
        assert group["nesterov"] is True
        assert group["pp_iterations"] == 3
        assert group["pp_beta"] == 0.7

    def test_aurora_pp_validation(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        with pytest.raises(ValueError, match="pp_iterations must be >= 1"):
            MixedOrthogonal(
                [{"params": params, "algorithm": "aurora", "pp_iterations": 0}],
                lr=0.01,
            )
        with pytest.raises(ValueError, match="pp_beta must be positive"):
            MixedOrthogonal(
                [{"params": params, "algorithm": "aurora", "pp_beta": 0.0}],
                lr=0.01,
            )

    def test_invalid_adjust_lr_rejected_per_algorithm(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        with pytest.raises(ValueError, match="Invalid adjust_lr"):
            MixedOrthogonal(
                [
                    {
                        "params": params,
                        "algorithm": "normuon",
                        "adjust_lr": "keller_muon",
                    }
                ],
                lr=0.01,
            )

    def test_per_group_betas_normalized(self):
        from dion import MixedOrthogonal

        params = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [{"params": params, "betas": (0.8, 0.88)}], lr=0.01
        )
        group = opt.param_groups[0]
        assert group["beta1"] == 0.8
        assert group["beta2"] == 0.88

    def test_state_dict_round_trip_preserves_groups(self):
        from dion import MixedOrthogonal

        p1 = _make_params([(32, 64)])
        p2 = _make_params([(32, 64)])
        opt = MixedOrthogonal(
            [
                {"params": p1, "algorithm": "muon", "adjust_lr": "rms_norm"},
                {"params": p2, "algorithm": "normuon", "muon_beta2": 0.9},
            ],
            lr=0.01,
        )
        saved = opt.state_dict()

        q1 = _make_params([(32, 64)])
        q2 = _make_params([(32, 64)])
        reloaded = MixedOrthogonal(
            [
                {"params": q1, "algorithm": "muon"},
                {"params": q2, "algorithm": "normuon"},
            ],
            lr=0.01,
        )
        reloaded.load_state_dict(saved)
        assert reloaded.state_dict()["param_groups"] == saved["param_groups"]
        assert reloaded.param_groups[0]["adjust_lr"] == "rms_norm"
        assert reloaded.param_groups[1]["muon_beta2"] == 0.9

    def test_state_dict_round_trip_step_parity(self):
        """A reloaded optimizer must step bitwise-identically to an uninterrupted one.

        Regression guard for checkpoint resume: per-param string state
        (state["algorithm"]) was corrupted by Optimizer.load_state_dict's
        _cast (str is Iterable) and broke torchtitan's flattened optimizer
        state_dict; the old round-trip test never stepped after load, so the
        corruption went unnoticed.
        """
        import copy

        from dion import MixedOrthogonal

        def build(params_a, params_b):
            return MixedOrthogonal(
                [
                    {
                        "params": params_a,
                        "algorithm": "muon",
                        "adjust_lr": "rms_norm",
                        "nesterov": True,
                    },
                    {
                        "params": params_b,
                        "algorithm": "normuon",
                        "adjust_lr": "rms_norm",
                        "nesterov": True,
                        "muon_beta2": 0.9,
                    },
                ],
                lr=0.01,
            )

        def seed_grads(params, step):
            torch.manual_seed(100 + step)
            for p in params:
                p.grad = torch.randn_like(p)

        torch.manual_seed(42)
        init_a = [torch.randn(32, 64), torch.randn(64, 32)]
        init_b = [torch.randn(32, 64), torch.randn(4, 32, 16)]  # incl. 3D expert-like

        ref_a = [torch.nn.Parameter(v.clone()) for v in init_a]
        ref_b = [torch.nn.Parameter(v.clone()) for v in init_b]
        ref = build(ref_a, ref_b)

        # Two uninterrupted steps, then "checkpoint" (deep-copied state_dict,
        # simulating a serialize/deserialize round trip).
        for step in range(2):
            seed_grads(ref_a + ref_b, step)
            ref.step()
        saved = copy.deepcopy(ref.state_dict())

        # Fresh optimizer resumes: params restored from the model checkpoint,
        # optimizer state from the optimizer state_dict.
        res_a = [torch.nn.Parameter(p.detach().clone()) for p in ref_a]
        res_b = [torch.nn.Parameter(p.detach().clone()) for p in ref_b]
        resumed = build(res_a, res_b)
        resumed.load_state_dict(saved)

        # Both continue; params and optimizer state must stay bitwise identical.
        for step in range(2, 5):
            seed_grads(ref_a + ref_b, step)
            seed_grads(res_a + res_b, step)
            ref.step()
            resumed.step()

        for rp, sp in zip(ref_a + ref_b, res_a + res_b):
            torch.testing.assert_close(rp, sp, rtol=0, atol=0)
            r_state, s_state = ref.state[rp], resumed.state[sp]
            assert r_state.keys() == s_state.keys()
            # No per-param string state may come back.
            assert "algorithm" not in r_state
            for key in r_state:
                torch.testing.assert_close(
                    r_state[key], s_state[key], rtol=0, atol=0
                )

    def test_muon_only_group_topology_matches_muon(self):
        """A muon-only MixedOrthogonal must build the same group dict as Muon."""
        from dion import MixedOrthogonal, Muon

        kwargs = dict(lr=0.01, weight_decay=0.1, cautious_wd=True)
        muon = Muon(
            _make_params([(32, 64)]),
            nesterov=True,
            adjust_lr="rms_norm",
            **kwargs,
        )
        mixed = MixedOrthogonal(
            [{"params": _make_params([(32, 64)]), "nesterov": True, "adjust_lr": "rms_norm"}],
            **kwargs,
        )
        muon_group = {k: v for k, v in muon.param_groups[0].items() if k != "params"}
        mixed_group = {k: v for k, v in mixed.param_groups[0].items() if k != "params"}
        assert mixed_group == muon_group

    def test_normuon_only_group_topology_matches_normuon(self):
        """A normuon-only MixedOrthogonal must build the same group dict as NorMuon."""
        from dion import MixedOrthogonal, NorMuon

        kwargs = dict(lr=0.01, weight_decay=0.1)
        normuon = NorMuon(
            _make_params([(32, 64)]),
            nesterov=True,
            adjust_lr="rms_norm",
            muon_beta2=0.9,
            **kwargs,
        )
        mixed = MixedOrthogonal(
            [
                {
                    "params": _make_params([(32, 64)]),
                    "algorithm": "normuon",
                    "nesterov": True,
                    "adjust_lr": "rms_norm",
                    "muon_beta2": 0.9,
                }
            ],
            **kwargs,
        )
        normuon_group = {
            k: v for k, v in normuon.param_groups[0].items() if k != "params"
        }
        mixed_group = {k: v for k, v in mixed.param_groups[0].items() if k != "params"}
        assert mixed_group == normuon_group


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
class TestMixedOrthogonalParity:
    """Step-level parity: mixed groups must reproduce single-algorithm optimizers."""

    def _clone_params(self, values):
        return [torch.nn.Parameter(v.clone()) for v in values]

    def _seed_grads(self, params, step):
        torch.manual_seed(100 + step)
        return [torch.randn_like(p) for p in params]

    def test_muon_only_parity(self):
        from dion import MixedOrthogonal, Muon

        torch.manual_seed(42)
        initial = [torch.randn(64, 128, device=DEVICE) for _ in range(3)]
        kwargs = dict(lr=0.01, weight_decay=0.1, nesterov=True, adjust_lr="rms_norm")

        muon_params = self._clone_params(initial)
        muon = Muon(muon_params, **kwargs)

        mixed_params = self._clone_params(initial)
        mixed = MixedOrthogonal([{"params": mixed_params, **kwargs}])

        for step in range(3):
            grads = self._seed_grads(initial, step)
            for p, g in zip(muon_params, grads):
                p.grad = g.clone()
            for p, g in zip(mixed_params, grads):
                p.grad = g.clone()
            muon.step()
            mixed.step()

        for mp, xp in zip(muon_params, mixed_params):
            torch.testing.assert_close(mp, xp, rtol=0, atol=0)
            torch.testing.assert_close(
                muon.state[mp]["momentum"],
                mixed.state[xp]["momentum"],
                rtol=0,
                atol=0,
            )
        # No per-param string state: it breaks flattened checkpointing.
        assert all("algorithm" not in mixed.state[p] for p in mixed_params)

    def test_normuon_only_parity(self):
        from dion import MixedOrthogonal, NorMuon

        torch.manual_seed(42)
        initial = [torch.randn(64, 128, device=DEVICE) for _ in range(3)]
        kwargs = dict(
            lr=0.01,
            weight_decay=0.1,
            nesterov=True,
            adjust_lr="rms_norm",
            muon_beta2=0.9,
        )

        normuon_params = self._clone_params(initial)
        normuon = NorMuon(normuon_params, **kwargs)

        mixed_params = self._clone_params(initial)
        mixed = MixedOrthogonal(
            [{"params": mixed_params, "algorithm": "normuon", **kwargs}]
        )

        for step in range(3):
            grads = self._seed_grads(initial, step)
            for p, g in zip(normuon_params, grads):
                p.grad = g.clone()
            for p, g in zip(mixed_params, grads):
                p.grad = g.clone()
            normuon.step()
            mixed.step()

        for np_, xp in zip(normuon_params, mixed_params):
            torch.testing.assert_close(np_, xp, rtol=0, atol=0)
            torch.testing.assert_close(
                normuon.state[np_]["variance_neuron"],
                mixed.state[xp]["variance_neuron"],
                rtol=0,
                atol=0,
            )
        # No per-param string state: it breaks flattened checkpointing.
        assert all("algorithm" not in mixed.state[p] for p in mixed_params)

    def test_split_run_parity(self):
        """Mixed muon+normuon groups == separate Muon and NorMuon optimizers."""
        from dion import MixedOrthogonal, Muon, NorMuon

        torch.manual_seed(42)
        initial_a = [torch.randn(64, 128, device=DEVICE) for _ in range(2)]
        initial_b = [torch.randn(128, 64, device=DEVICE) for _ in range(2)]
        muon_kwargs = dict(
            lr=0.01, weight_decay=0.1, nesterov=True, adjust_lr="rms_norm"
        )
        normuon_kwargs = dict(
            lr=0.01,
            weight_decay=0.1,
            nesterov=True,
            adjust_lr="rms_norm",
            muon_beta2=0.9,
        )

        sep_a = self._clone_params(initial_a)
        sep_b = self._clone_params(initial_b)
        muon = Muon(sep_a, **muon_kwargs)
        normuon = NorMuon(sep_b, **normuon_kwargs)

        mix_a = self._clone_params(initial_a)
        mix_b = self._clone_params(initial_b)
        mixed = MixedOrthogonal(
            [
                {"params": mix_a, "algorithm": "muon", **muon_kwargs},
                {"params": mix_b, "algorithm": "normuon", **normuon_kwargs},
            ]
        )

        for step in range(3):
            grads_a = self._seed_grads(initial_a, step)
            grads_b = self._seed_grads(initial_b, 1000 + step)
            for p, g in zip(sep_a, grads_a):
                p.grad = g.clone()
            for p, g in zip(sep_b, grads_b):
                p.grad = g.clone()
            for p, g in zip(mix_a, grads_a):
                p.grad = g.clone()
            for p, g in zip(mix_b, grads_b):
                p.grad = g.clone()
            muon.step()
            normuon.step()
            mixed.step()

        for sp, xp in zip(sep_a, mix_a):
            torch.testing.assert_close(sp, xp, rtol=0, atol=0)
        for sp, xp in zip(sep_b, mix_b):
            torch.testing.assert_close(sp, xp, rtol=0, atol=0)
        # NorMuon state only exists on the normuon side.
        assert all("variance_neuron" not in mixed.state[p] for p in mix_a)
        assert all("variance_neuron" in mixed.state[p] for p in mix_b)

    def test_mixed_with_adamw_scalars(self):
        from dion import MixedOrthogonal

        torch.manual_seed(42)
        weights = [torch.nn.Parameter(torch.randn(64, 128, device=DEVICE))]
        biases = [torch.nn.Parameter(torch.randn(64, device=DEVICE))]
        opt = MixedOrthogonal(
            [
                {"params": weights, "algorithm": "muon"},
                {"params": biases, "algorithm": "adamw"},
            ],
            lr=0.01,
        )
        for _ in range(3):
            for p in weights + biases:
                p.grad = torch.randn_like(p)
            opt.step()
        assert "variance" in opt.state[biases[0]]
