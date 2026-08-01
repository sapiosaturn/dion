import torch
from collections import defaultdict
from itertools import chain
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim.optimizer import ParamsT
from typing import Callable, Generator, List, Optional, Tuple

from .aurora import aurora_update_megabatch_async
from .megabatch_base import DistributedOrthoBase, ShardInfo
from .muon import muon_update_megabatch_async
from .normuon import normuon_update_megabatch_async
from .opt_utils import AsyncRuntime, AsyncTask


class MixedOrthogonal(DistributedOrthoBase):
    """Optimizer that mixes Muon, NorMuon, Aurora, AdamW, and Lion groups.

    Ported from the ``mixedortho`` branch; the per-group ``algorithm``
    dispatch (muon / normuon / aurora / adamw / lion) is unchanged. Aurora
    support was re-added on this branch (it was temporarily stripped while
    the port stabilized).
    """

    _ORTHO_ALGORITHMS = frozenset(("muon", "normuon", "aurora"))
    _SUPPORTED_ALGORITHMS = _ORTHO_ALGORITHMS | {"adamw", "lion"}
    _ALGORITHM_DEFAULTS = {
        "muon": dict(adjust_lr="keller_muon", nesterov=False),
        "normuon": dict(adjust_lr="spectral_norm", nesterov=False, muon_beta2=0.95),
        "aurora": dict(
            adjust_lr="keller_muon", nesterov=True, pp_iterations=2, pp_beta=0.5
        ),
        "adamw": dict(),
        "lion": dict(),
    }
    _VALID_ADJUST_LR = {
        "muon": ("spectral_norm", "rms_norm", "keller_muon", None),
        "normuon": ("spectral_norm", "rms_norm", None),
        "aurora": ("spectral_norm", "rms_norm", "keller_muon", None),
    }

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.01,
        mu: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        cautious_wd: bool = False,
        epsilon: float = 1e-8,
        flatten: bool = False,
        default_algorithm: str = "muon",
        use_gram_newton_schulz: bool = False,
        use_triton: bool = False,
        use_polar_express: bool = True,
        newton_schulz_func: Optional[Callable] = None,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if mu < 0.0:
            raise ValueError(f"Invalid momentum factor (mu): {mu}")
        if len(betas) != 2 or betas[0] < 0.0 or betas[1] < 0.0:
            raise ValueError(f"Invalid betas: {betas}")
        if default_algorithm not in self._SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unknown default_algorithm: {default_algorithm}")

        self._default_algorithm = default_algorithm
        self._common_defaults = dict(
            lr=lr,
            mu=mu,
            beta1=betas[0],
            beta2=betas[1],
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            step=0,
            epsilon=epsilon,
            flatten=flatten,
        )
        defaults = dict(self._common_defaults, algorithm=default_algorithm)
        super().__init__(
            params,
            "mixed_orthogonal",
            defaults,
            use_gram_newton_schulz=use_gram_newton_schulz,
            use_triton=use_triton,
            use_polar_express=use_polar_express,
            newton_schulz_func=newton_schulz_func,
        )

    def _normalize_param_group(self, group: dict):
        group.setdefault("algorithm", self._default_algorithm)
        algo = group["algorithm"]
        if algo not in self._SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algo}")

        self._normalize_betas_param_group(group)
        for key, value in self._common_defaults.items():
            group.setdefault(key, value)
        for key, value in self._ALGORITHM_DEFAULTS[algo].items():
            group.setdefault(key, value)

        if group["lr"] < 0.0:
            raise ValueError(f"Invalid learning rate: {group['lr']}")
        if group["beta1"] < 0.0 or group["beta2"] < 0.0:
            raise ValueError(f"Invalid beta1/beta2: {(group['beta1'], group['beta2'])}")
        if algo in self._ORTHO_ALGORITHMS and group["mu"] < 0.0:
            raise ValueError(f"Invalid momentum factor (mu): {group['mu']}")
        if algo in self._VALID_ADJUST_LR:
            valid_adjust_lr = self._VALID_ADJUST_LR[algo]
            if group["adjust_lr"] not in valid_adjust_lr:
                raise ValueError(
                    f"Invalid adjust_lr value for {algo}: {group['adjust_lr']}. "
                    f"Must be one of {valid_adjust_lr}."
                )
        if algo == "normuon" and group["muon_beta2"] < 0.0:
            raise ValueError(f"Invalid muon_beta2: {group['muon_beta2']}")
        if algo == "aurora" and group["pp_iterations"] < 1:
            raise ValueError(f"pp_iterations must be >= 1, got {group['pp_iterations']}")
        if algo == "aurora" and group["pp_beta"] <= 0.0:
            raise ValueError(f"pp_beta must be positive, got {group['pp_beta']}")

    def add_param_group(self, param_group: dict):
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict, but got {type(param_group)}")
        self._normalize_param_group(param_group)
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        result = super().load_state_dict(state_dict)
        for group in self.param_groups:
            self._normalize_param_group(group)
        return result

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        ortho_groups = []
        lion_groups = []
        adamw_groups = []

        for group in self.param_groups:
            group["step"] += 1
            algo = group["algorithm"]
            if algo in self._ORTHO_ALGORITHMS:
                ortho_groups.append(group)
            elif algo == "lion":
                lion_groups.append(group)
            elif algo == "adamw":
                adamw_groups.append(group)
            else:
                raise ValueError(f"Unknown algorithm: {algo}")

        all_tasks = chain(
            self._create_ortho_tasks(ortho_groups),
            self._create_lion_tasks(lion_groups),
            self._create_adamw_tasks(adamw_groups),
        )
        runtime = AsyncRuntime(all_tasks, max_concurrent_tasks=3)
        runtime.run()

        return loss

    def _get_or_initialize_state(self, param: Tensor, algo: str) -> dict:
        state = self.state[param]
        # NOTE: no per-param "algorithm" key is stored in state. A string
        # per-param value breaks torchtitan's flattened optimizer state_dict
        # (get_optimizer_state_dict only supports tensor/int/float/dict) and is
        # corrupted by Optimizer.load_state_dict's _cast. Cross-algorithm
        # resume mismatches are instead caught by the buffer-presence checks
        # below (AdamW states carry "variance", NorMuon states carry
        # "variance_neuron"); the group-level group["algorithm"] strings in
        # param_groups are unaffected by either checkpoint path.
        if "variance" in state and algo != "adamw":
            raise ValueError("AdamW variance buffer found in non-AdamW state")
        if "variance_neuron" in state and algo != "normuon":
            raise ValueError("NorMuon variance buffer found in non-NorMuon state")

        if "momentum" not in state:
            state["momentum"] = torch.zeros_like(param)
        if algo == "adamw" and "variance" not in state:
            state["variance"] = torch.zeros_like(param)
        elif algo == "normuon" and "variance_neuron" not in state:
            state["variance_neuron"] = torch.zeros_like(param[..., 0:1])
        return state

    def _get_shard_info(self, param: Tensor, group: dict) -> ShardInfo:
        info = super()._get_shard_info(param, group)
        algo = group["algorithm"]
        if (
            algo in ("normuon", "aurora")
            and info.is_matrix_sharded
            and info.sharded_tensor_dim == param.ndim - 1
        ):
            raise NotImplementedError(
                f"{algo} currently does not support parameters sharded along the "
                "last dimension. Please avoid shards at dim -1."
            )
        return info

    def _create_ortho_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        for group in param_groups:
            algo = group["algorithm"]
            assert algo in self._ORTHO_ALGORITHMS
            assert all(
                p.ndim >= 2 for p in group["params"]
            ), f"{algo} optimizer only supports matrix parameters."

            group_params = [p for p in group["params"] if p.grad is not None]
            if not group_params:
                continue

            common_args = dict(
                lr=torch.tensor(group["lr"]),
                momentum=torch.tensor(group["mu"]),
                weight_decay=torch.tensor(group["weight_decay"]),
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                adjust_lr=group["adjust_lr"],
                newton_schulz_func=self._newton_schulz_func,
                cautious_wd=group["cautious_wd"],
            )
            if algo == "muon":
                update = muon_update_megabatch_async
                common_args["epsilon"] = torch.tensor(group["epsilon"])
            elif algo == "normuon":
                update = normuon_update_megabatch_async
                common_args["epsilon"] = torch.tensor(group["epsilon"])
                common_args["muon_beta2"] = torch.tensor(group["muon_beta2"])
            else:
                update = aurora_update_megabatch_async
                common_args.update(
                    epsilon=group["epsilon"],
                    pp_iterations=group["pp_iterations"],
                    pp_beta=group["pp_beta"],
                )

            shape_groups: dict[tuple, list] = defaultdict(list)
            for p in group_params:
                if isinstance(p, DTensor):
                    key = (p.shape, p.placements, p.device_mesh, p.dtype)
                else:
                    key = (p.shape, None, None, p.dtype)
                shape_groups[key].append(p)

            for params in shape_groups.values():
                gradients = [p.grad for p in params]
                states = [self._get_or_initialize_state(p, algo) for p in params]
                momentums = [s["momentum"] for s in states]
                shard_info = self._get_shard_info(params[0], group)

                kwargs = dict(
                    X=params,
                    G=gradients,
                    M=momentums,
                    shard_dim=shard_info.sharded_tensor_dim,
                    device_rank=shard_info.device_rank,
                    world_size=shard_info.world_size,
                    process_group=shard_info.process_group,
                    **common_args,
                )
                if algo == "normuon":
                    kwargs["V"] = [s["variance_neuron"] for s in states]

                yield AsyncTask(update(**kwargs))
