"""Start the Pi0.5 VLA server or the SAM 3 server with low host-RAM model loading.

  python tools/serve_gpu.py vla  --transport http --host 127.0.0.1 --port 8223 --cuda-device 0 --embodiment libero
  python tools/serve_gpu.py sam3 --transport http --host 127.0.0.1 --port 8114 --cuda-device 0

vla : RLinf's openpi get_model builds the policy in fp32 on the CPU (~24 GB peak); here the policy is built with empty
      weights and the checkpoint is copied to the GPU in ~1 GB chunks (same weights). SERVE_CPU_LOAD=1 uses the original
      loader.
sam3: sam3.model_builder builds the model on the CPU and loads the 3.45 GB checkpoint into RAM (~7 GB peak); here the
      model is built under torch.device("cuda") and the checkpoint is memory-mapped.
The server module (rpent/robots/components/*_server.py) then runs unchanged as __main__. CUDA_VISIBLE_DEVICES is set from
--cuda-device before torch loads. Checkpoints: PI05_CHECKPOINT_PATH, SAM3_CHECKPOINT_PATH.
"""

from __future__ import annotations

import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVERS = {"vla": "rpent/robots/components/pi05_vla_server.py", "sam3": "rpent/robots/components/sam3_server.py"}


def _openpi_safetensors(model_path) -> list[str]:
    """The safetensors files RLinf's openpi get_model would read; [] when it would take a full_weights.pt branch."""
    import glob

    d = str(model_path)
    if any(os.path.exists(os.path.join(d, *sub, "model_state_dict", "full_weights.pt")) for sub in ((), ("actor",))):
        return []
    return sorted(glob.glob(os.path.join(d, "*.safetensors")))


def _build_openpi_on_gpu(orig_build, cfg, torch_dtype):
    """RLinf's openpi builder without the host-RAM peak.

    The original builds the 4.1B-parameter policy in fp32 on the CPU (16.6 GB), loads the 7.5 GB checkpoint next
    to it, casts the VLM to bf16, and only then does ``rlinf.models.get_model`` move it to the GPU: ~24 GB of host
    RAM per worker (actor and rollout each). Here the constructor runs under accelerate's
    ``init_empty_weights`` (parameters on meta, buffers computed on the CPU as before) and ``load_file`` returns
    nothing, so get_model's own freeze / bf16 cast / wrapper setup run on meta. The parameters are then allocated
    on this worker's GPU in their final dtypes, tied weights are re-tied, and the checkpoint is copied in ~1 GB
    chunks through ``load_state_dict(strict=False)``. The bf16 cast is applied again afterwards so the parameters
    kept in fp32 are bf16-rounded exactly as on the original path (load, then cast). Every parameter must come
    from the checkpoint (``to_empty`` leaves garbage), else this raises. ``SERVE_CPU_LOAD=1``, a full_weights.pt
    checkpoint or no CUDA fall back to the original builder.
    """
    import torch

    paths = _openpi_safetensors(cfg.model_path)
    if os.environ.get("SERVE_CPU_LOAD") == "1" or not paths or not torch.cuda.is_available():
        return orig_build(cfg, torch_dtype)
    import safetensors
    import safetensors.torch
    from accelerate import init_empty_weights
    from rlinf.models.embodiment.openpi import openpi_action_model

    cls = openpi_action_model.OpenPi0ForRLActionPrediction
    orig_init, orig_load_file = cls.__init__, safetensors.torch.load_file

    def meta_init(self, *args, **kwargs):
        with init_empty_weights(include_buffers=False):
            orig_init(self, *args, **kwargs)
        # accelerate re-wraps every registered Parameter, which unties lm_head from embed_tokens (the checkpoint
        # stores only lm_head.weight); HF's own tie restores the one shared pair of the CPU-built model
        self.paligemma_with_expert.paligemma.tie_weights()

    cls.__init__ = meta_init
    safetensors.torch.load_file = lambda *args, **kwargs: {}
    try:
        model = orig_build(cfg, torch_dtype)
    finally:
        cls.__init__, safetensors.torch.load_file = orig_init, orig_load_file

    dev = torch.device("cuda", torch.cuda.current_device())
    aliases: dict[int, list[str]] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(p), []).append(name)
    groups = list(aliases.values())
    buffers = dict(model.named_buffers())
    model.to_empty(device=dev)
    for name, b in buffers.items():
        mod, _, leaf = name.rpartition(".")
        model.get_submodule(mod)._buffers[leaf] = b.to(dev)
    for names in groups:  # to_empty makes a new Parameter per module: tie them again
        p = model.get_parameter(names[0])
        for name in names[1:]:
            mod, _, leaf = name.rpartition(".")
            model.get_submodule(mod)._parameters[leaf] = p

    loaded: set[str] = set()
    for path in paths:
        with safetensors.safe_open(path, framework="pt", device=str(dev)) as f:
            chunk, size = {}, 0
            for key in f.keys():
                t = f.get_tensor(key)
                chunk[key], size = t, size + t.numel() * t.element_size()
                if size >= 1 << 30:
                    model.load_state_dict(chunk, strict=False)
                    loaded |= chunk.keys()
                    chunk, size = {}, 0
            if chunk:
                model.load_state_dict(chunk, strict=False)
                loaded |= chunk.keys()
    missing = [names[0] for names in groups if not loaded.intersection(names)]
    if missing:
        raise RuntimeError(f"direct GPU load: {len(missing)} parameters not in the checkpoint, e.g. {missing[:5]}")
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")  # = openpi get_model, after its load
    torch.cuda.empty_cache()
    return model


def main() -> None:
    kind, args = sys.argv[1], sys.argv[2:]
    if "--cuda-device" in args:
        os.environ["CUDA_VISIBLE_DEVICES"] = args[args.index("--cuda-device") + 1]
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if kind == "vla":
        import rlinf.models.embodiment.openpi as openpi_mod

        orig = openpi_mod.get_model
        openpi_mod.get_model = lambda cfg, torch_dtype=None: _build_openpi_on_gpu(orig, cfg, torch_dtype)
    elif kind == "sam3":
        import sam3.model_builder as mb
        import torch

        orig_load_ckpt, orig_build = mb._load_checkpoint, mb.build_sam3_image_model
        real_load = torch.load

        def load_ckpt(model, checkpoint_path):
            def mmap_load(f, *a, **k):  # sam3 opens the file itself; load the same path mmapped instead
                k["mmap"] = True
                return real_load(checkpoint_path, *a, **k)

            torch.load = mmap_load
            try:
                orig_load_ckpt(model, checkpoint_path)
            finally:
                torch.load = real_load

        def build(*a, **k):
            with torch.device("cuda"):
                return orig_build(*a, **k)

        mb._load_checkpoint, mb.build_sam3_image_model = load_ckpt, build
    else:
        raise SystemExit(f"unknown server {kind!r}; one of {sorted(SERVERS)}")
    path = os.path.join(ROOT, SERVERS[kind])
    sys.argv = [path] + args
    runpy.run_path(path, run_name="__main__")


if __name__ == "__main__":
    main()
