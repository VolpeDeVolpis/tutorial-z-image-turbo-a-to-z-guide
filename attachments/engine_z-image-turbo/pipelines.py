# pipelines.py - image engine: keeps the models in memory and runs the same steps as the ComfyUI graphs (bench.py).
# Depends on: lora_extra.py (extra LoRAs of a job), comfy_runtime.py, gguf_stream.py, deferred_load.py + stream_loader.py + safetensors_header.py (streamed loading), ComfyUI internals (comfy.model_detection/model_patcher) (ComfyUI code as library), torch, numpy, PIL. Used by: server.py, bench_engine.py, coda_zimage.py, coda_qwen_image.py, coda_qwen_edit.py.
# Family "qwen_edit" = Qwen-Image-Edit-2511 GGUF + Lightning LoRA (subjects); "zimage" = Z-Image Turbo (settings, text only);
#   "qwen_image" = Qwen-Image GGUF + Lightning 8 steps (text only; same parts as family_runner.FAMILIES["qwen_image_gguf"]).
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy_runtime as rt

QWEN_EDIT = dict(unet="qwen-image-edit-2511-Q5_K_M.gguf", lora="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                 clip="qwen_2.5_vl_7b_fp8_scaled.safetensors", vae="qwen_image_vae.safetensors")
QWEN_IMAGE = dict(unet="qwen-image-Q5_K_M.gguf", lora="Qwen-Image-Lightning-8steps-V2.0-bf16.safetensors",
                  clip="qwen_2.5_vl_7b_fp8_scaled.safetensors", vae="qwen_image_vae.safetensors")
ZIMAGE = dict(unet="z_image_turbo_bf16.safetensors", clip="qwen_3_4b.safetensors", vae="ae.safetensors")


@dataclass
class Job:
    prompt: str
    seed: int
    width: int = 1024
    height: int = 1024
    batch: int = 1
    steps: int | None = None  # None = family default (4 for qwen_edit, 8 for zimage and qwen_image)
    cfg: float | None = None  # None = 1.0, the old fixed value (Lightning / Turbo)
    loras: tuple = ()  # extra (file, weight) of the recipe, on a clone of the model (lora_extra.py)
    references: list = field(default_factory=list)  # PIL images, qwen_edit only (max 3)
    reference_megapixels: float = 1.0


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def pil_to_tensor(img):
    img = ImageOps.exif_transpose(img).convert("RGB")  # same as ComfyUI LoadImage
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0)[None]


def tensor_to_pils(images):
    return [Image.fromarray(np.clip(255.0 * im.cpu().numpy(), 0, 255).astype(np.uint8)) for im in images]  # same as SaveImage


def load_unet_on_card(file_name):
    """Builds a .safetensors diffusion model directly on the card. The stock loader first builds it in RAM
    (12 GB for Z-Image, on top of the file read) and then copies it: that filled the RAM of this PC.
    Here the weights are read from the memory-mapped file straight into card tensors."""
    import comfy.model_detection as md
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.utils
    import folder_paths
    path = folder_paths.get_full_path_or_raise("diffusion_models", file_name)
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    device = mm.get_torch_device()
    config = md.model_config_from_unet(sd, "", metadata=metadata)
    if config is None:
        raise ValueError(f"model type not recognised: {file_name}")
    weight_dtype = comfy.utils.weight_dtype(sd)
    supported = list(config.supported_inference_dtypes)
    if weight_dtype is not None and weight_dtype not in supported:
        supported.append(weight_dtype)  # keep stored precision (fp8 stays fp8, computed with manual cast)
    dtype = mm.unet_dtype(model_params=comfy.utils.calculate_parameters(sd), supported_dtypes=supported, weight_dtype=weight_dtype)
    config.set_inference_dtype(dtype, mm.unet_manual_cast(dtype, device, config.supported_inference_dtypes), device=device)
    model = config.get_model(sd, "", device=device)
    model.load_model_weights(sd, "")
    del sd
    return comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=device)


def attach_lora_as_branch(model_patcher, lora_file, strength=1.0):
    """Applies a LoRA as a small side branch on the layer outputs (y += s * up(down(x))) instead of merging it into
    the big weights at every step. With GGUF models the merge was redone at every step for every layer (~17% of the
    drawing time); the side branch costs two thin matrix products. Returns how many layers got the branch."""
    import comfy.lora
    import comfy.utils
    import folder_paths
    import torch.nn.functional as F
    device = model_patcher.load_device
    # read straight to the card: no RAM copy of the LoRA weights
    sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_file), safe_load=True, device=device)
    patches = comfy.lora.load_lora(sd, comfy.lora.model_lora_keys_unet(model_patcher.model, {}), log_missing=False)
    del sd
    attached = 0
    for key, adapter in patches.items():
        weights = getattr(adapter, "weights", None)
        if getattr(adapter, "name", "") != "lora" or not isinstance(key, str) or weights is None:
            raise ValueError(f"LoRA part not supported as side branch: {key}")
        up, down, alpha, mid, dora_scale, reshape = weights
        if mid is not None or dora_scale is not None or reshape is not None:
            raise ValueError(f"LoRA part not supported as side branch: {key}")
        module = model_patcher.model.get_submodule(key[: -len(".weight")])
        scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)
        down_w = down.to(device=device, dtype=torch.bfloat16)
        up_w = (up * scale).to(device=device, dtype=torch.bfloat16)

        def hook(_module, inputs, output, down_w=down_w, up_w=up_w):
            x = inputs[0]
            return output + F.linear(F.linear(x.to(down_w.dtype), down_w), up_w).to(output.dtype)

        module.register_forward_hook(hook)
        attached += 1
    return attached


def free_card():
    """Drops every model ComfyUI holds and returns the memory (no copy is parked in RAM)."""
    import gc
    import comfy.model_management as mm
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()


class Engine:
    """Works in phases so that only one model part is in memory at a time:
    1) text encoder: encodes every prompt of the batch, then is deleted;
    2) diffusion model: samples every job, then is deleted;
    3) VAE: decodes every result. Many jobs together = each part is loaded once per batch."""

    def __init__(self, comfy_args=None, keep_loaded=False, text_fp8=False, lora_branch=True, stream_load=True):
        """keep_loaded=True: text encoder, model and VAE stay on the card between calls (only if they fit together)."""
        rt.boot(comfy_args)
        self.keep_loaded = keep_loaded
        self.text_fp8 = text_fp8  # text encoder stored in 8 bit (ignored by Qwen3 / Qwen2.5-VL encoders, see note)
        self.lora_branch = lora_branch  # Lightning LoRA as side branch (see attach_lora_as_branch)
        self.stream_load = stream_load  # disk -> card streaming for .safetensors and GGUF files
        self.resident = {}
        self.lora_counts = []  # per job of the last call: keys patched by each extra LoRA (lora_extra.apply)

    def streamed(self, loader):
        """Runs a loader with the streaming reader (disk -> card in batches, ~2x faster, identical weights; from
        motore_snello); files that cannot be streamed fall back to the stock loader."""
        if not self.stream_load:
            return loader()
        import deferred_load
        result, how = deferred_load.load_with_fallback(loader, free_card)
        if how != "streamed":  # the stock loader builds the model in RAM first (12 GB for Z-Image): it must show in the log
            print(f"{time.strftime('%H:%M:%S')} model file read the slow way: {how}", flush=True)
        return result

    def load_gguf_unet(self, file_name):
        """GGUF model streamed file -> card in big reads, kept compressed; the card is its offload place (gguf_stream)."""
        import gguf_stream
        return gguf_stream.load_gguf_unet(file_name, streamed=self.stream_load)

    def load_clip(self, file_name, clip_type_name):
        if not self.text_fp8:
            return rt.call_node("CLIPLoader", clip_name=file_name, type=clip_type_name, device="default")[0]
        import comfy.sd
        import folder_paths
        path = folder_paths.get_full_path_or_raise("text_encoders", file_name)
        return comfy.sd.load_clip([path], clip_type=getattr(comfy.sd.CLIPType, clip_type_name.upper()),
                                  model_options={"dtype": torch.float8_e4m3fn})

    def load_text_part(self, family):
        call = rt.call_node
        if family == "qwen_edit":
            clip = self.load_clip(QWEN_EDIT["clip"], "qwen_image")
            vae = call("VAELoader", vae_name=QWEN_EDIT["vae"])[0]  # the edit encoder also needs the VAE for the references
            return clip, vae
        if family == "zimage":
            return self.load_clip(ZIMAGE["clip"], "lumina2"), None
        if family == "qwen_image":
            return self.load_clip(QWEN_IMAGE["clip"], "qwen_image"), None
        raise ValueError(f"unknown family {family}")

    def load_diffusion_part(self, family):
        # Streaming (self.streamed) wraps only the model file itself: a LoRA read inside it would get placeholder
        # weights that are never filled (LoRA files are not loaded through load_state_dict).
        call = rt.call_node
        if family in ("qwen_edit", "qwen_image"):
            parts = QWEN_EDIT if family == "qwen_edit" else QWEN_IMAGE
            unet = self.load_gguf_unet(parts["unet"])
            if self.lora_branch:
                attach_lora_as_branch(unet, parts["lora"], 1.0)
            else:
                unet = call("LoraLoaderModelOnly", model=unet, lora_name=parts["lora"], strength_model=1.0)[0]
            unet = call("ModelSamplingAuraFlow", model=unet, shift=3.1)[0]  # 3.1 = family_runner (qwen_image_gguf too)
            return call("CFGNorm", model=unet, strength=1.0)[0] if family == "qwen_edit" else unet
        unet = self.streamed(lambda: load_unet_on_card(ZIMAGE["unet"]))
        return call("ModelSamplingAuraFlow", model=unet, shift=3.0)[0]

    def encode(self, family, job, clip, vae):
        call = rt.call_node
        if family == "qwen_edit":
            refs = {}
            for i, img in enumerate(job.references[:3], start=1):
                refs[f"image{i}"] = call("ImageScaleToTotalPixels", image=pil_to_tensor(img), upscale_method="lanczos",
                                         megapixels=job.reference_megapixels, resolution_steps=8)[0]
            positive = call("TextEncodeQwenImageEditPlus", clip=clip, prompt=job.prompt, vae=vae, **refs)[0]
        else:
            positive = call("CLIPTextEncode", clip=clip, text=job.prompt)[0]
        return positive, call("ConditioningZeroOut", conditioning=positive)[0]

    @torch.inference_mode()
    def generate_many(self, family, jobs, progress=None):
        """Returns (list of image lists, one per job; timings dict in seconds for the whole batch). progress(k, n), if
        given, is called after each sampled job (a visible trace during long batches; it must never raise)."""
        call = rt.call_node
        times = {}
        keep = self.keep_loaded
        if keep and self.resident.get("family") not in (None, family):
            self.resident = {}
            free_card()  # the other family's model and VAE leave the card before this family loads (20/10/2026)
        if not keep:
            free_card()
        t0 = sync()
        clip, vae = self.streamed(lambda: self.load_text_part(family))
        t1 = sync()
        conds = [self.encode(family, job, clip, vae) for job in jobs]
        t2 = sync()
        del clip, vae
        if keep:
            # The text encoder never stays: it does not fit next to the model. The model and VAE stay on the card.
            import comfy.model_management as mm
            mm.unload_all_models()  # our model's "offload place" is the card itself, so only the encoder leaves
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            self.resident["family"] = family
        else:
            free_card()
        if keep and "model" in self.resident:
            model = self.resident["model"]
        else:
            model = self.load_diffusion_part(family)
        t3 = sync()
        sampler, default_steps = {"qwen_edit": ("euler", 4), "qwen_image": ("euler", 8)}.get(family, ("res_multistep", 8))
        latents, self.lora_counts = [], []
        import lora_extra
        for job, (positive, negative) in zip(jobs, conds):
            latent = call("EmptySD3LatentImage", width=job.width, height=job.height, batch_size=job.batch)[0]
            job_model, counts = lora_extra.apply(model, job.loras)
            self.lora_counts.append(counts)
            latents.append(call("KSampler", model=job_model, seed=job.seed, steps=job.steps or default_steps,
                                cfg=1.0 if job.cfg is None else job.cfg,
                                sampler_name=sampler, scheduler="simple", positive=positive, negative=negative,
                                latent_image=latent, denoise=1.0)[0])
            del job_model  # the clone with the extra LoRAs never outlives its job
            if progress:
                progress(len(latents) - 1, len(jobs))
        t4 = sync()
        if keep:
            self.resident["model"] = model
        del model
        if not keep:
            free_card()
        if keep and "vae" in self.resident:
            vae = self.resident["vae"]
        else:
            vae = self.streamed(lambda: call("VAELoader", vae_name=QWEN_EDIT["vae"] if family in ("qwen_edit", "qwen_image") else ZIMAGE["vae"])[0])
        results = [tensor_to_pils(call("VAEDecode", samples=s, vae=vae)[0]) for s in latents]
        t5 = sync()
        if keep:
            self.resident["vae"] = vae
        del vae
        if not keep:
            free_card()
        times.update(load_text=t1 - t0, encode=t2 - t1, load_model=t3 - t2, sample=t4 - t3, decode_with_load=t5 - t4, total=t5 - t0)
        return results, {k: round(v, 2) for k, v in times.items()}

    def generate(self, family, job):
        results, times = self.generate_many(family, [job])
        return results[0], times
