"""Runtime helpers shared by the Neuron workers and test drivers (same conventions as contrib/qwen3_tts)."""
from __future__ import annotations

import os

import torch


def cpu_mode() -> bool:
    return os.environ.get("VLLM_NEURON_CPU_MODE", "0") == "1"


def neuron_runtime_env():
    """Runtime environment for single-process lite graphs (one logical core per process unless set)."""
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    vis = os.environ.get("NEURON_VISIBLE_DEVICES")
    if vis and not os.environ.get("NEURON_RT_VISIBLE_CORES"):
        os.environ["NEURON_RT_VISIBLE_CORES"] = vis.split(",")[0].strip()
    if vis:
        os.environ.pop("NEURON_VISIBLE_DEVICES", None)
    os.environ.setdefault("NEURON_RT_VISIBLE_CORES", "0")
    core = os.environ["NEURON_RT_VISIBLE_CORES"].split(",")[0].split("-")[0]
    os.environ.setdefault("NEURON_RT_ROOT_COMM_ID", f"127.0.0.1:{46920 + int(core)}")
    os.environ.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "128")
    if not cpu_mode():
        torch.set_num_threads(int(os.environ.get("MOSHI_HOST_THREADS", "2")))


def torch_device():
    if cpu_mode():
        return torch.device("cpu")
    import libtorch_neuronx_lite  # noqa: F401  (registers the "neuron" device)
    return torch.device("neuron:0")


def compile_fn():
    """torch.compile with the lite native backend (the one vllm-neuron uses); identity in CPU / eager mode."""
    if cpu_mode() or os.environ.get("MOSHI_EAGER", "0") == "1":
        return lambda m: m
    from libtorch_neuronx_lite.compile.native_backend import register
    backend = register()
    torch._dynamo.config.cache_size_limit = 256
    seen: dict = {}

    def _compile(m):
        # torch caching-precompile keys a saved package by the forward function's qualname + first line, so every
        # instance of one class (a MoshiFrame per context bucket, an _EncGather per batch bucket) writes the same
        # package path and the last instance's entries overwrite the others' -- a warm start then re-traces those
        # graphs (Task 080). Give the 2nd, 3rd, ... instance of a class its own forward function (same bytecode,
        # so the same graph and NEFF) with a distinct, deterministic qualname.
        if os.environ.get("MOSHI_PC_UNIQUE", "1") == "1" and isinstance(m, torch.nn.Module):
            cls = type(m)
            n = seen.get(cls, 0)
            seen[cls] = n + 1
            if n > 0:
                # a module-level subclass per instance index (picklable: the guards pickle the module), whose forward
                # is a distinct code object (Dynamo's cache entries and the package table are keyed by code object)
                # with a distinct name (the package key is qualname + first line). Same bytecode -> same graph/NEFF.
                m.__class__ = _pc_subclass(cls, n)
        return torch.compile(m, backend=backend, dynamic=False, fullgraph=True)
    return _compile


_PC_SUBCLASSES: dict = {}


def _pc_subclass(cls, n):
    """`<cls>__i<n>`: a subclass of `cls` registered in cls's module, with forward re-made as a new function of the
    same bytecode with qualname `<cls>__i<n>.forward` (torch caching-precompile keys it separately from cls.forward)."""
    import sys
    import types
    key = (cls, n)
    sub = _PC_SUBCLASSES.get(key)
    if sub is not None:
        return sub
    f0 = cls.forward
    name = f"{cls.__name__}__i{n}"
    co = f0.__code__.replace(co_qualname=f"{name}.forward")
    f = types.FunctionType(co, f0.__globals__, "forward", f0.__defaults__, f0.__closure__)
    f.__qualname__ = f"{name}.forward"
    f.__kwdefaults__ = f0.__kwdefaults__
    f.__module__ = cls.__module__
    sub = type(name, (cls,), {"forward": f, "__module__": cls.__module__, "__qualname__": name})
    setattr(sys.modules[cls.__module__], name, sub)
    _PC_SUBCLASSES[key] = sub
    return sub


def model_dir(name_or_path: str) -> str | None:
    """Local snapshot directory for the served model (repo id or path); None if it can't be resolved offline."""
    if name_or_path and os.path.isdir(name_or_path):
        return name_or_path
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(name_or_path, allow_patterns=["*.safetensors", "*.model", "*.json", "voices.tgz"])
    except Exception:
        return None
