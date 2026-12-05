"""Shared helpers for the PyTorch / Hugging Face backends."""
from __future__ import annotations

HINT = "local-jev needs PyTorch and transformers: pip install torch transformers"
# Keys a device-boundary hook must not move: the KV cache belongs to the layer that fills it, and a
# whole-cache move would drag GPU layers' entries down to the CPU and back on every token.
KV_KEYS = ["past_key_values", "past_key_value"]


def require_torch():
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError as err:
        raise RuntimeError(HINT) from err
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    return torch


def load_pretrained(factory, repo: str, dtype=None, **kwargs):
    """``from_pretrained`` across transformers versions: the dtype argument was renamed from torch_dtype to dtype."""
    if dtype is None:
        return factory.from_pretrained(repo, **kwargs)
    try:
        return factory.from_pretrained(repo, dtype=dtype, **kwargs)
    except TypeError:
        return factory.from_pretrained(repo, torch_dtype=dtype, **kwargs)


def model_source(card) -> str:
    """Where the weights come from: the card's ``local_path`` when it has one, else its ``hf_model`` id.

    A local path is a directory already on disk (a fine-tuned model, or a download moved out of the
    Hugging Face cache). It needs no network and no cache lookup, so a machine that never touches the
    network can serve it.
    """
    local = card.options.get("local_path")
    if local:
        from ..models import resolve_path
        return str(resolve_path(local))
    repo = card.options.get("hf_model")
    if not repo:
        raise RuntimeError(f"model {card.name!r} needs an hf_model repository id or a local_path directory")
    return str(repo)


def _layer_root(names: list[str]) -> str | None:
    """Dotted name of the decoder-layer ``ModuleList`` (``model.layers`` for Llama/Qwen, ``transformer.h`` elsewhere)."""
    for preferred in ("model.layers", "layers", "transformer.h", "gpt_neox.layers"):
        if preferred in names:
            return preferred
    return next((n for n in names if n.endswith(".layers")), None) or \
        next((n.rpartition(".")[0] for n in names if n.rpartition(".")[2].isdigit()
              and n.rpartition(".")[0].endswith(("layers", "h"))), None)


def _layers(names: list[str]) -> tuple[str | None, list[str]]:
    root = _layer_root(names)
    if root is None:
        return None, []
    children = [n for n in names if n.rpartition(".")[0] == root]
    try:
        children.sort(key=lambda n: int(n.rpartition(".")[2]))
    except ValueError:
        return root, children
    return root, children


def expert_modules(model) -> dict[str, str]:
    """Map each MoE expert module's dotted name to the decoder layer that owns it (``...layers.3.mlp.experts``).

    Empty for a dense model: the ``ncmoe`` key then has nothing to offload.
    """
    names = [n for n, _ in model.named_modules() if n]
    _, layers = _layers(names)
    out = {}
    for name in names:
        if name.rpartition(".")[2] != "experts":
            continue
        owner = next((layer for layer in layers if name.startswith(layer + ".")), None)   # Mixtral nests it deeper
        if owner:
            out[name] = owner
    return out


def build_device_map(model, gpu: str, npl: int = 99, ncmoe: int = 0) -> dict[str, str]:
    """Placement map for ``accelerate.dispatch_model``: a llama.cpp-style GPU/CPU split.

    ``npl`` keeps the first ``npl`` decoder layers in VRAM (default 99: every layer). ``ncmoe`` sends
    the MoE expert weights of the first ``ncmoe`` layers to the CPU while their attention and shared
    expert stay on the GPU (default 0: all on the GPU). Everything that is not a decoder layer --
    embeddings, the final norm, ``lm_head`` -- stays on the GPU whenever any layer does.

    Returns ``{}`` when the map would leave every weight on the GPU: the caller then moves the model
    whole, without accelerate's per-module hooks. Pure: no torch, so it is tested without weights.
    """
    names = [n for n, _ in model.named_modules() if n]
    root, layers = _layers(names)
    if not layers:
        return {}
    on_gpu = min(npl, len(layers))
    map_ = {n: gpu for n in names if not (n == root or n.startswith(root + "."))}
    for i, layer in enumerate(layers):
        map_[layer] = gpu if i < on_gpu else "cpu"
        if i < on_gpu:
            # every module inside a GPU layer moves with it; a CPU layer's children stay where they loaded (the CPU)
            map_.update({n: gpu for n in names if n.startswith(layer + ".")})
    # ncmoe counts layers (llama.cpp's --n-cpu-moe), not expert modules: offload the experts of the first ncmoe GPU layers
    offload = set(layers[:on_gpu][: max(0, ncmoe)])
    for name, owner in expert_modules(model).items():
        if owner in offload:
            map_[name] = "cpu"
            map_.update({n: "cpu" for n in names if n.startswith(name + ".")})
    if all(device == gpu for device in map_.values()):
        return {}
    return map_


def apply_placement(model, device_map: dict[str, str]):
    """Move each module's own weights to its device, and bridge every device boundary with a hook.

    ``accelerate.dispatch_model`` is not used on purpose: on MPS it refuses to keep modules on the CPU
    (it moves them back to the accelerator), and on CUDA it copies a CPU module's weights to the GPU for
    every forward pass, which gives back the VRAM the split was meant to save. Here the CPU modules keep
    their weights in RAM and compute there; a hook on each boundary moves the hidden states across and
    returns them to where they came from, and the KV cache is left alone so each layer keeps its own
    entries on its own device.
    """
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    gpu = next((d for d in device_map.values() if d != "cpu"), "cpu")
    moved: dict[int, object] = {}                      # a tied weight (embed_tokens / lm_head) moves once
    for name, device in device_map.items():
        module = model.get_submodule(name)
        for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
            key = tensor.untyped_storage().data_ptr()
            if key not in moved:
                moved[key] = tensor.data.to(device)
            tensor.data = moved[key]
    names = [n for n, _ in model.named_modules() if n]
    # A module inside a GPU layer that runs on the CPU (an offloaded expert) must hand its output back
    # on the caller's device, or the layer's residual add fails. A CPU layer's output, by contrast, must
    # stay on the CPU for the next layer.
    inside_gpu = {name for name in device_map if device_map[name] == "cpu"
                  and effective_device(name.rpartition(".")[0], device_map, gpu) != "cpu"}
    for name in boundary_modules(names, device_map, gpu):
        device = effective_device(name, device_map, gpu)
        # skip_keys: the KV cache is a per-layer object; moving it whole would drag the GPU layers' entries
        # to the CPU and back. Each layer keeps its own cache on the device it computes on.
        add_hook_to_module(model.get_submodule(name),
                           AlignDevicesHook(execution_device=device, io_same_device=name in inside_gpu, skip_keys=KV_KEYS))
    return model


def effective_device(name: str, device_map: dict[str, str], main: str) -> str:
    """The device a module runs on: its own map entry, else the nearest ancestor's, else ``main``."""
    while name:
        if name in device_map:
            return device_map[name]
        name = name.rpartition(".")[0] if "." in name else ""
    return main


def boundary_modules(names: list[str], device_map: dict[str, str], main: str = "cuda") -> list[str]:
    """Modules whose device differs from the module that runs just before them.

    Modules come in execution order, so a run of CPU layers needs one hook at its start and one at the
    first GPU module after it -- not one per layer. Each hook leaves its output on its own device, so the
    next module on the same device needs none.
    """
    out, previous = [], main
    for name in names:
        device = effective_device(name, device_map, main)
        if device != previous:
            out.append(name)
        previous = device
    return out


def pick_device(torch, requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit_text(tokenizer, text: str, budget: int, truncate: bool, what: str) -> tuple[str, bool]:
    """Keep the head and tail of an over-long state: the middle is usually the least informative part."""
    from ..questions import ContextOverflow
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget:
        return text, False
    if not truncate:
        raise ContextOverflow(f"State is {len(ids)} tokens; {what} leaves room for {budget}")
    keep = max(budget - 8, 16)
    head = int(keep * 0.75)
    return tokenizer.decode(ids[:head]) + "\n[...]\n" + tokenizer.decode(ids[-(keep - head):]), True
