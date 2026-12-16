"""Optional bitwise GPU determinism profile (`det2`) for nanochat.

When enabled (`--determinism det2`), applies PyTorch/cuBLAS/Inductor settings
matching lmcg's `det2` profile before CUDA init and `torch.compile`:
  - CUBLAS_WORKSPACE_CONFIG=:4096:8 (must be set in env before process launch)
  - torch.use_deterministic_algorithms(True, warn_only=False)
  - torch._inductor.config.dynamic_scale_rblock = False
  - disable inductor's persistent R-block alternative config for looped reductions
  - torch._inductor.config.autotune_local_cache / autotune_remote_cache = False
  - torch.compiler.config.cache_key_tag = "lmcg-det2-v2"

Default (`--determinism none`) leaves all PyTorch/Inductor defaults untouched.
"""

import os
import re
import torch

PROFILES = ("none", "det2")
CUBLAS_WORKSPACE_VALUE = ":4096:8"
CACHE_KEY_TAG = "lmcg-det2-v2"


def _disable_persistent_rblock() -> bool:
    """Strip inductor's `add_persistent_rblock` alternative config (for looped reductions)."""
    patched = False
    try:
        from torch._inductor.codegen.triton import TritonKernel

        if not getattr(TritonKernel.codegen_kernel, "_det2_patched", False):
            orig_codegen = TritonKernel.codegen_kernel

            def _wrapped_codegen(self, *args, **kwargs):
                src = orig_codegen(self, *args, **kwargs)
                if isinstance(src, str) and "add_persistent_rblock" in src:
                    src = re.sub(
                        r"(['\"]add_persistent_rblock['\"]\s*:\s*)True",
                        r"\1False",
                        src,
                    )
                return src

            _wrapped_codegen._det2_patched = True
            TritonKernel.codegen_kernel = _wrapped_codegen
        patched = True
    except Exception:
        pass

    try:
        from torch._inductor.runtime import triton_heuristics

        if hasattr(triton_heuristics, "_reduction_configs") and not getattr(
            triton_heuristics._reduction_configs, "_det2_patched", False
        ):
            orig_rc = triton_heuristics._reduction_configs

            def _wrapped_rc(*args, **kwargs):
                if "inductor_meta" in kwargs and isinstance(kwargs["inductor_meta"], dict):
                    if kwargs["inductor_meta"].get("add_persistent_rblock"):
                        kwargs = dict(kwargs)
                        meta = dict(kwargs["inductor_meta"])
                        meta["add_persistent_rblock"] = False
                        kwargs["inductor_meta"] = meta
                else:
                    args_list = list(args)
                    for i, val in enumerate(args_list):
                        if isinstance(val, dict) and val.get("add_persistent_rblock"):
                            meta = dict(val)
                            meta["add_persistent_rblock"] = False
                            args_list[i] = meta
                            args = tuple(args_list)
                            break
                return orig_rc(*args, **kwargs)

            _wrapped_rc._det2_patched = True
            triton_heuristics._reduction_configs = _wrapped_rc
        patched = True
    except Exception:
        pass

    return patched


def apply_determinism(profile: str) -> dict:
    """Apply a determinism profile before compute_init / CUDA ops / torch.compile."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported determinism profile {profile!r}; expected one of {PROFILES}")

    if profile == "none":
        return {
            "profile": "none",
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }

    existing_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if existing_cublas is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_VALUE
    elif existing_cublas != CUBLAS_WORKSPACE_VALUE:
        raise RuntimeError(
            f"det2 requires CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE_VALUE!r}, "
            f"got {existing_cublas!r}"
        )

    torch.use_deterministic_algorithms(True, warn_only=False)

    inductor_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
    if inductor_cfg is not None:
        if hasattr(inductor_cfg, "dynamic_scale_rblock"):
            inductor_cfg.dynamic_scale_rblock = False
        if hasattr(inductor_cfg, "autotune_local_cache"):
            inductor_cfg.autotune_local_cache = False
        if hasattr(inductor_cfg, "autotune_remote_cache"):
            inductor_cfg.autotune_remote_cache = False

    compiler_cfg = getattr(getattr(torch, "compiler", None), "config", None)
    if compiler_cfg is not None and hasattr(compiler_cfg, "cache_key_tag"):
        compiler_cfg.cache_key_tag = CACHE_KEY_TAG

    persistent_disabled = _disable_persistent_rblock()

    return {
        "profile": "det2",
        "torch_version": torch.__version__,
        "deterministic_algorithms": True,
        "warn_only": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "dynamic_scale_rblock": getattr(inductor_cfg, "dynamic_scale_rblock", None),
        "persistent_rblock_alternative": not persistent_disabled,
        "autotune_local_cache": getattr(inductor_cfg, "autotune_local_cache", None),
        "autotune_remote_cache": getattr(inductor_cfg, "autotune_remote_cache", None),
        "cache_key_tag": getattr(compiler_cfg, "cache_key_tag", None),
    }
