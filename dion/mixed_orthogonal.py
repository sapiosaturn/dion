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

    Each parameter group selects its update rule with ``algorithm``. Supported
    values are ``"muon"``, ``"normuon"``, ``"aurora"``, ``"adamw"``, and
    ``"lion"``. Groups without an explicit algorithm use ``default_algorithm``.
    """

    _ORTHO_ALGORITHMS = frozenset(("muon", "normuon", "aurora"))
    _SCALAR_ALGORITHMS = frozenset(("adamw", "lion"))
    _SUPPORTED_ALGORITHMS = _ORTHO_ALGORITHMS | _SCALAR_ALGORITHMS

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

    _STATE_VARIANCE_KEYS = {
        "adamw": "variance",
        "normuon": "variance_neuron",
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
        self._validate_betas(betas)
        if default_algorithm not in self._SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unknown default_algorithm: {default_algorithm}. "
                f"Supported algorithms: {sorted(self._SUPPORTED_ALGORITHMS)}"
            )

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

        defaults = dict(self._common_defaults)
        defaults["algorithm"] = default_algorithm
        super().__init__(
            params,
            "mixed_orthogonal",
            defaults,
            use_gram_newton_schulz=use_gram_newton_schulz,
            use_triton=use_triton,
            use_polar_express=use_polar_express,
            newton_schulz_func=newton_schulz_func,
        )

    @staticmethod
    def _validate_betas(betas: Tuple[float, float]):
        if len(betas) != 2 or betas[0] < 0.0 or betas[1] < 0.0:
            raise ValueError(f"Invalid betas: {betas}")

    def _normalize_param_group(
        self, group: dict, fallback_algorithm: Optional[str] = None
    ) -> dict:
        if "algorithm" not in group:
            group["algorithm"] = (
                self._default_algorithm
                if fallback_algorithm is None
                else fallback_algorithm
            )
        algo = group["algorithm"]
        if algo not in self._SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm: {algo}. "
                f"Supported algorithms: {sorted(self._SUPPORTED_ALGORITHMS)}"
            )

        self._normalize_betas_param_group(group)

        for key, value in self._common_defaults.items():
            group.setdefault(key, value)
        for key, value in self._ALGORITHM_DEFAULTS[algo].items():
            group.setdefault(key, value)

        self._validate_param_group(group)
        return group

    def _validate_param_group(self, group: dict):
        algo = group["algorithm"]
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
        if algo == "aurora":
            if group["pp_iterations"] < 1:
                raise ValueError(
                    f"pp_iterations must be >= 1, got {group['pp_iterations']}"
                )
            if group["pp_beta"] <= 0.0:
                raise ValueError(f"pp_beta must be positive, got {group['pp_beta']}")

    def add_param_group(self, param_group: dict):
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict, but got {type(param_group)}")
        self._normalize_param_group(param_group)
        super().add_param_group(param_group)

    def _normalize_loaded_state_dict(self, state_dict):
        if "param_groups" not in state_dict or "state" not in state_dict:
            raise ValueError(
                "loaded state_dict must contain 'state' and 'param_groups' keys"
            )

        normalized = dict(state_dict)
        normalized["param_groups"] = [
            dict(group) for group in state_dict["param_groups"]
        ]
        normalized["state"] = {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in state_dict["state"].items()
        }

        for idx, group in enumerate(normalized["param_groups"]):
            current_algo = self._default_algorithm
            if idx < len(self.param_groups):
                current_algo = self.param_groups[idx].get(
                    "algorithm", self._default_algorithm
                )
            self._normalize_param_group(group, fallback_algorithm=current_algo)

        self._validate_loaded_state_dict_algorithms(normalized)
        return normalized

    def _validate_loaded_state_dict_algorithms(self, state_dict: dict):
        param_to_algo = {}
        for group_idx, group in enumerate(state_dict["param_groups"]):
            algo = group["algorithm"]
            for param_id in group["params"]:
                existing_algo = param_to_algo.setdefault(param_id, algo)
                if existing_algo != algo:
                    raise ValueError(
                        "Loaded MixedOrthogonal state_dict assigns parameter "
                        f"{param_id} to multiple algorithms: "
                        f"{existing_algo!r} and {algo!r} (group {group_idx})."
                    )

        for param_id, state in state_dict["state"].items():
            algo = param_to_algo.get(param_id)
            if algo is None:
                continue
            self._validate_or_annotate_state_algorithm(
                state,
                algo,
                annotate_legacy=True,
                context=f"loaded state for parameter {param_id}",
            )

    def load_state_dict(self, state_dict):
        normalized = self._normalize_loaded_state_dict(state_dict)
        result = super().load_state_dict(normalized)
        for group in self.param_groups:
            self._normalize_param_group(group)
        self._validate_current_state_algorithms()
        return result

    def _validate_current_state_algorithms(self, annotate_legacy: bool = True):
        for group_idx, group in enumerate(self.param_groups):
            algo = group.get("algorithm")
            if algo not in self._SUPPORTED_ALGORITHMS:
                raise ValueError(
                    f"Unknown algorithm for parameter group {group_idx}: {algo}. "
                    f"Supported algorithms: {sorted(self._SUPPORTED_ALGORITHMS)}"
                )
            self._validate_param_group(group)
            for param_idx, param in enumerate(group["params"]):
                state = self.state.get(param)
                if state:
                    self._validate_or_annotate_state_algorithm(
                        state,
                        algo,
                        annotate_legacy=annotate_legacy,
                        context=(
                            "optimizer state for parameter "
                            f"{param_idx} in group {group_idx}"
                        ),
                    )

    def _validate_or_annotate_state_algorithm(
        self,
        state: dict,
        algo: str,
        annotate_legacy: bool,
        context: str,
    ):
        if not state:
            return
        if not isinstance(state, dict):
            raise ValueError(
                f"MixedOrthogonal {context} must be a dict, got {type(state)}"
            )
        if algo not in self._SUPPORTED_ALGORITHMS:
            raise ValueError(f"Unknown algorithm for {context}: {algo}")

        recorded_algo = state.get("algorithm")
        if recorded_algo is None:
            self._validate_legacy_state_buffers(state, algo, context)
            if annotate_legacy:
                state["algorithm"] = algo
        else:
            if recorded_algo not in self._SUPPORTED_ALGORITHMS:
                raise ValueError(
                    f"MixedOrthogonal {context} records unknown algorithm "
                    f"{recorded_algo!r}."
                )
            if recorded_algo != algo:
                raise ValueError(
                    f"MixedOrthogonal {context} was initialized for algorithm "
                    f"{recorded_algo!r}, but the current parameter group uses "
                    f"{algo!r}. Move the parameter back to {recorded_algo!r} or "
                    "clear its optimizer state before switching algorithms."
                )
            self._validate_state_buffer_compatibility(state, algo, context)

    def _validate_legacy_state_buffers(self, state: dict, algo: str, context: str):
        self._validate_state_buffer_compatibility(state, algo, context)
        payload_keys = set(state) - {"algorithm"}
        if not payload_keys:
            return
        if "momentum" not in state:
            raise ValueError(
                f"Cannot infer MixedOrthogonal algorithm for legacy {context}: "
                "nonempty state is missing a momentum buffer."
            )
        variance_key = self._STATE_VARIANCE_KEYS.get(algo)
        if variance_key is not None and variance_key not in state:
            raise ValueError(
                f"Cannot safely annotate legacy MixedOrthogonal {context} as "
                f"{algo!r}: expected buffer {variance_key!r} is missing."
            )

    def _validate_state_buffer_compatibility(
        self, state: dict, algo: str, context: str
    ):
        for owner_algo, key in self._STATE_VARIANCE_KEYS.items():
            if key in state and algo != owner_algo:
                raise ValueError(
                    f"MixedOrthogonal {context} contains {key!r}, which belongs "
                    f"to algorithm {owner_algo!r}, but the parameter group uses "
                    f"{algo!r}. Clear this parameter's optimizer state before "
                    "switching algorithms."
                )

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        # Validate before incrementing steps or constructing eager AsyncTasks.
        self._validate_current_state_algorithms(annotate_legacy=False)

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
        if not state:
            state["algorithm"] = algo
        else:
            self._validate_or_annotate_state_algorithm(
                state,
                algo,
                annotate_legacy=True,
                context="optimizer state",
            )

        if "momentum" not in state:
            state["momentum"] = torch.zeros_like(param)
        if algo == "adamw" and "variance" not in state:
            state["variance"] = torch.zeros_like(param)
        elif algo == "normuon" and "variance_neuron" not in state:
            state["variance_neuron"] = torch.zeros_like(param[..., 0:1])
        return state

    def _get_shard_info_for_algorithm(self, param: Tensor, group: dict) -> ShardInfo:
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

    @staticmethod
    def _shape_groups(params: List[Tensor]) -> dict:
        shape_groups: dict[tuple, list] = defaultdict(list)
        for p in params:
            if isinstance(p, DTensor):
                key = (p.shape, p.placements, p.device_mesh, p.dtype)
            else:
                key = (p.shape, None, None, p.dtype)
            shape_groups[key].append(p)
        return shape_groups

    def _create_ortho_tasks(
        self, param_groups: List[dict]
    ) -> Generator["AsyncTask", None, None]:
        for group in param_groups:
            algo = group["algorithm"]
            if algo not in self._ORTHO_ALGORITHMS:
                raise ValueError(f"Expected an orthogonal algorithm, got {algo}")
            if not all(p.ndim >= 2 for p in group["params"]):
                raise AssertionError(f"{algo} optimizer only supports matrix parameters.")

            group_params = [p for p in group["params"] if p.grad is not None]
            if not group_params:
                continue

            for params in self._shape_groups(group_params).values():
                if algo == "muon":
                    yield from self._create_muon_task(group, params)
                elif algo == "normuon":
                    yield from self._create_normuon_task(group, params)
                elif algo == "aurora":
                    yield from self._create_aurora_task(group, params)

    def _create_muon_task(
        self, group: dict, params: List[Tensor]
    ) -> Generator["AsyncTask", None, None]:
        gradients = [p.grad for p in params]
        states = [self._get_or_initialize_state(p, "muon") for p in params]
        momentums = [s["momentum"] for s in states]
        shard_info = self._get_shard_info_for_algorithm(params[0], group)

        yield AsyncTask(
            muon_update_megabatch_async(
                X=params,
                G=gradients,
                M=momentums,
                lr=torch.tensor(group["lr"]),
                momentum=torch.tensor(group["mu"]),
                weight_decay=torch.tensor(group["weight_decay"]),
                epsilon=torch.tensor(group["epsilon"]),
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                adjust_lr=group["adjust_lr"],
                shard_dim=shard_info.sharded_tensor_dim,
                device_rank=shard_info.device_rank,
                world_size=shard_info.world_size,
                process_group=shard_info.process_group,
                newton_schulz_func=self._newton_schulz_func,
                cautious_wd=group["cautious_wd"],
            )
        )

    def _create_normuon_task(
        self, group: dict, params: List[Tensor]
    ) -> Generator["AsyncTask", None, None]:
        gradients = [p.grad for p in params]
        states = [self._get_or_initialize_state(p, "normuon") for p in params]
        momentums = [s["momentum"] for s in states]
        variances_neuron = [s["variance_neuron"] for s in states]
        shard_info = self._get_shard_info_for_algorithm(params[0], group)

        yield AsyncTask(
            normuon_update_megabatch_async(
                X=params,
                G=gradients,
                M=momentums,
                V=variances_neuron,
                lr=torch.tensor(group["lr"]),
                momentum=torch.tensor(group["mu"]),
                muon_beta2=torch.tensor(group["muon_beta2"]),
                weight_decay=torch.tensor(group["weight_decay"]),
                epsilon=torch.tensor(group["epsilon"]),
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                adjust_lr=group["adjust_lr"],
                shard_dim=shard_info.sharded_tensor_dim,
                device_rank=shard_info.device_rank,
                world_size=shard_info.world_size,
                process_group=shard_info.process_group,
                newton_schulz_func=self._newton_schulz_func,
                cautious_wd=group["cautious_wd"],
            )
        )

    def _create_aurora_task(
        self, group: dict, params: List[Tensor]
    ) -> Generator["AsyncTask", None, None]:
        gradients = [p.grad for p in params]
        states = [self._get_or_initialize_state(p, "aurora") for p in params]
        momentums = [s["momentum"] for s in states]
        shard_info = self._get_shard_info_for_algorithm(params[0], group)

        yield AsyncTask(
            aurora_update_megabatch_async(
                X=params,
                G=gradients,
                M=momentums,
                lr=torch.tensor(group["lr"]),
                momentum=torch.tensor(group["mu"]),
                pp_iterations=group["pp_iterations"],
                pp_beta=group["pp_beta"],
                weight_decay=torch.tensor(group["weight_decay"]),
                epsilon=group["epsilon"],
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                adjust_lr=group["adjust_lr"],
                shard_dim=shard_info.sharded_tensor_dim,
                device_rank=shard_info.device_rank,
                world_size=shard_info.world_size,
                process_group=shard_info.process_group,
                newton_schulz_func=self._newton_schulz_func,
                cautious_wd=group["cautious_wd"],
            )
        )
