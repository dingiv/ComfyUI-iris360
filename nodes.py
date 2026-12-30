"""ComfyUI nodes for iris-360 equirectangular panorama generation and projection helpers."""
from __future__ import annotations

import gc
import importlib
import logging
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import folder_paths

from .extract_latlon_patch import extract_quad
from .render_equirect_view import render_view

LOG = logging.getLogger("iris360")
DEFAULT_IRIS_ROOT = "/mnt/data/iris-360"
DEFAULT_IRIS_WEIGHTS = "/mnt/data/models/iris-360"

# One pipeline per ComfyUI process. It is loaded into host memory and offloaded to the
# selected CUDA card one component at a time, so it does not pin VRAM between requests
# and does not spawn a second Python process.
_PIPELINE_LOCK = threading.RLock()
_PIPELINE: object | None = None
_PIPELINE_KEY: tuple[str, str, str, str, str, bool] | None = None


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _tensor_to_uint8(image: torch.Tensor) -> np.ndarray:
    arr = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB image tensor [H,W,3], got shape {arr.shape}")
    return np.clip(np.rint(arr.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)


def _next_output_path(filename_prefix: str, width: int, height: int) -> tuple[str, str]:
    output_dir = folder_paths.get_output_directory()
    folder, filename, counter, _subfolder, _prefix = folder_paths.get_save_image_path(
        filename_prefix, output_dir, width, height
    )
    if not filename:
        raise ValueError("filename_prefix must include a file name")
    os.makedirs(folder, exist_ok=True)
    name = f"{filename}_{counter:05d}_.png"
    return os.path.join(folder, name), name


def _resolve_iris_root(path_value: str) -> Path:
    """Accept an iris-360 source checkout, or a legacy .venv/bin/python path inside it."""
    p = Path(path_value).expanduser()
    if p.is_file():
        absolute = Path(os.path.abspath(p))
        for candidate in (absolute.parent.parent.parent, absolute.parent.parent):
            if (candidate / "iris360" / "__init__.py").is_file():
                return candidate.resolve()
        raise RuntimeError(
            f"cannot locate an iris-360 source checkout from Python path {p}; "
            "point iris_path at the directory containing iris360/"
        )
    if p.is_dir() and (p / "iris360" / "__init__.py").is_file():
        return p.resolve()
    raise RuntimeError(
        f"iris-360 source directory not found: {p} (expected a directory containing iris360/)"
    )


def _import_iris(root: Path):
    root_str = str(root)
    existing = sys.modules.get("iris360")
    if existing is not None and getattr(existing, "__file__", None):
        existing_root = Path(existing.__file__).resolve().parent.parent
        if existing_root != root:
            raise RuntimeError(
                f"iris360 is already imported from {existing_root}, requested {root}; "
                "use one checkout per ComfyUI process"
            )
    elif root_str not in sys.path:
        sys.path.insert(0, root_str)
        importlib.invalidate_caches()
    try:
        import iris360
    except Exception as exc:
        raise RuntimeError(f"failed to import iris360 from {root}: {exc}") from exc
    imported_root = Path(iris360.__file__).resolve().parent.parent
    if imported_root != root:
        raise RuntimeError(f"iris360 imported from {imported_root}, expected {root}")
    return iris360


def _target_device(device: str) -> str:
    if device in ("auto", "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in ComfyUI; set device=cpu or enable CUDA")
        return f"cuda:{torch.cuda.current_device()}"
    if device.startswith("cuda:"):
        try:
            index = int(device.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"invalid device choice: {device!r}") from exc
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise ValueError(
                f"{device} is outside ComfyUI's visible CUDA devices (device_count={count})"
            )
        return device
    if device == "cpu":
        return "cpu"
    raise ValueError(f"invalid device choice: {device!r}")


def _free_comfyui_models() -> None:
    """Let ComfyUI drop its cached models so they do not collide with iris-360's working set."""
    try:
        import comfy.model_management as model_management
    except ImportError as exc:
        LOG.debug("ComfyUI model management unavailable: %s", exc)
        return
    try:
        model_management.unload_all_models()
        model_management.soft_empty_cache()
    except Exception as exc:  # pragma: no cover - defensive around host app state
        LOG.warning("iris-360: could not release ComfyUI models: %s", exc)


def _release_pipeline_locked() -> None:
    global _PIPELINE, _PIPELINE_KEY
    if _PIPELINE is not None:
        LOG.info("iris-360: releasing cached pipeline")
    _PIPELINE = None
    _PIPELINE_KEY = None


def _release_pipeline() -> None:
    with _PIPELINE_LOCK:
        _release_pipeline_locked()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_pipeline(
    iris,
    key: tuple[str, str, str, str, str, bool],
    *,
    weights_dir: Path,
    variant: str,
    precision: str,
    target_device: str,
    enhance_prompt: bool,
):
    global _PIPELINE, _PIPELINE_KEY
    with _PIPELINE_LOCK:
        if _PIPELINE is not None and _PIPELINE_KEY == key:
            return _PIPELINE
        _release_pipeline_locked()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _free_comfyui_models()
        LOG.info(
            "iris-360: loading %s variant=%s precision=%s into host memory, offload device=%s",
            weights_dir, variant, precision, target_device,
        )
        kwargs: dict = {
            "variant": variant,
            "precision": precision,
            "device": "cpu",
        }
        if not enhance_prompt:
            kwargs["enhancer"] = None
        try:
            pipeline = iris.Iris360Pipeline.from_pretrained(str(weights_dir), **kwargs)
            if target_device != "cpu":
                pipeline.model.enable_model_cpu_offload(target_device, pin_memory=False)
                pipeline.model.enable_vae_tiling()
        except Exception:
            _release_pipeline_locked()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        _PIPELINE = pipeline
        _PIPELINE_KEY = key
        return pipeline


class Iris360GeneratePanorama:
    """Generate a 3200x1600 equirectangular 360-degree panorama with iris-360 inside ComfyUI."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A quiet traditional garden at dawn, stone path, pavilion, pond and willow trees, soft mist, warm sunrise light.",
                        "tooltip": "Scene description. For a full 360 panorama say what is ahead, right, behind, left, overhead and underfoot.",
                    },
                ),
                "variant": (
                    ["fast", "dev", "base"],
                    {
                        "default": "fast",
                        "tooltip": "fast: 8 steps; dev: 50 steps (higher quality); base: guided 50-step model.",
                    },
                ),
                "precision": (
                    ["auto", "int8", "bf16"],
                    {
                        "default": "auto",
                        "tooltip": "auto uses 8-bit weights for fast/dev and bf16 for base.",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 42, "min": 0, "max": 0x7FFFFFFFFFFFFFFF},
                ),
                "enhance_prompt": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Rewrite a text-only prompt with iris-360's built-in prompt enhancer. Photos alone are never rewritten.",
                    },
                ),
                "device": (
                    ["auto", "cuda", "cuda:0", "cuda:1", "cpu"],
                    {
                        "default": "auto",
                        "tooltip": "CUDA device used inside ComfyUI; cuda:0/cuda:1 index ComfyUI's visible CUDA devices. The model runs in-process and is offloaded to host memory between requests.",
                    },
                ),
                "weights": (
                    "STRING",
                    {
                        "default": DEFAULT_IRIS_WEIGHTS,
                        "tooltip": "Local directory containing the downloaded iris-360 model repository.",
                    },
                ),
            },
            "optional": {
                # Kept optional so older API prompts (which sent python_path / filename_prefix or neither)
                # still validate; widget order matches the previous required order.
                "iris_path": (
                    "STRING",
                    {
                        "default": DEFAULT_IRIS_ROOT,
                        "tooltip": "Local iris-360 source checkout (the directory containing iris360/). It is imported directly into ComfyUI's Python process; no subprocess is started. A legacy .venv/bin/python path is also accepted.",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "Iris360/iris360",
                        "tooltip": "Output prefix under ComfyUI's output directory. The PNG keeps its GPano 360 metadata.",
                    },
                ),
                "reference_images": (
                    "IMAGE",
                    {
                        "tooltip": "Optional batch of 1-4 reference photos (RGB) describing the place. The first is placed straight ahead.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "saved_path")
    FUNCTION = "generate"
    CATEGORY = "Iris360"

    def generate(
        self,
        prompt,
        variant,
        precision,
        seed,
        enhance_prompt,
        device,
        weights,
        iris_path=DEFAULT_IRIS_ROOT,
        filename_prefix="Iris360/iris360",
        reference_images=None,
    ):
        prompt = (prompt or "").strip()
        weights_dir = Path(weights).expanduser()
        if not weights_dir.is_dir():
            raise RuntimeError(
                f"iris-360 weights directory not found: {weights_dir}; "
                "run download_weights.py first or set the weights widget"
            )
        if not prompt and reference_images is None:
            raise ValueError("provide a prompt, reference_images, or both")

        reference_images_pil: list[Image.Image] = []
        if reference_images is not None:
            if not isinstance(reference_images, torch.Tensor):
                raise TypeError("reference_images must be a ComfyUI IMAGE tensor")
            if reference_images.ndim != 4:
                raise ValueError(
                    f"reference_images must have shape [B,H,W,3], got {tuple(reference_images.shape)}"
                )
            image_count = int(reference_images.shape[0])
            if not 1 <= image_count <= 4:
                raise ValueError(f"iris-360 accepts 1 to 4 reference photos, got {image_count}")
            for i in range(image_count):
                reference_images_pil.append(Image.fromarray(_tensor_to_uint8(reference_images[i])))

        root = _resolve_iris_root(iris_path)
        with _PIPELINE_LOCK:
            iris = _import_iris(root)
            target_device = _target_device(device)
            key = (
                str(root),
                str(weights_dir.resolve()),
                variant,
                precision,
                target_device,
                bool(enhance_prompt),
            )
            _free_comfyui_models()
            pipeline = _get_pipeline(
                iris,
                key,
                weights_dir=weights_dir,
                variant=variant,
                precision=precision,
                target_device=target_device,
                enhance_prompt=bool(enhance_prompt),
            )
            LOG.info(
                "iris-360: generating variant=%s seed=%s device=%s references=%d",
                variant, int(seed), target_device, len(reference_images_pil),
            )
            try:
                panorama = pipeline(
                    prompt,
                    images=reference_images_pil,
                    seed=int(seed),
                    enhance=None if enhance_prompt else False,
                )
            except torch.OutOfMemoryError:
                _release_pipeline_locked()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise

        for note in panorama.notes:
            LOG.info("iris-360 note: %s", note)
        if panorama.prompt is not None:
            LOG.info(
                "iris-360 prompt: rewritten=%s reason=%s",
                panorama.prompt.rewritten,
                panorama.prompt.reason,
            )

        out_path, _ = _next_output_path(filename_prefix, panorama.width, panorama.height)
        panorama.save(out_path, description=prompt)
        image = (
            panorama.rgb.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .unsqueeze(0)
            .contiguous()
        )
        LOG.info("iris-360: saved %s (%dx%d)", out_path, panorama.width, panorama.height)
        return (image, out_path)


class Iris360ExtractLatLonPatch:
    """Extract a 4-parameter lat/lon quad from a 2:1 equirectangular panorama.

    Parameters: center longitude, center latitude, width_px, height_px in source
    equirectangular pixels. The north/south polar lines (+/-90 deg) are never allowed
    inside or on the boundary of the patch.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "longitude": (
                    "FLOAT",
                    {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.1},
                ),
                "latitude": (
                    "FLOAT",
                    {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.1},
                ),
                "width_px": (
                    "INT",
                    {"default": 1000, "min": 1, "max": 16384, "step": 1},
                ),
                "height_px": (
                    "INT",
                    {"default": 563, "min": 1, "max": 16384, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("patch",)
    FUNCTION = "extract"
    CATEGORY = "Iris360"

    def extract(self, image, longitude, latitude, width_px, height_px):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise TypeError("image must be a ComfyUI IMAGE tensor [B,H,W,3]")
        outs = []
        info = None
        for i in range(image.shape[0]):
            src = _tensor_to_uint8(image[i])
            out, info = extract_quad(src, float(longitude), float(latitude), int(width_px), int(height_px))
            outs.append(_pil_to_tensor(Image.fromarray(out))[0])
        LOG.info(
            "iris-360 lat/lon patch: lon=%s lat=%s width_px=%s height_px=%s -> lon[%s,%s] lat[%s,%s]",
            info["center_lon_deg"],
            info["center_lat_deg"],
            info["width_px"],
            info["height_px"],
            info["lon_left_deg"],
            info["lon_right_deg"],
            info["lat_bottom_deg"],
            info["lat_top_deg"],
        )
        return (torch.stack(outs, dim=0),)


class Iris360RenderPerspective:
    """Render a rectilinear camera view from a 2:1 equirectangular panorama."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "yaw": (
                    "FLOAT",
                    {"default": 0.0, "min": -360.0, "max": 360.0, "step": 0.1, "tooltip": "Horizontal angle; positive looks right."},
                ),
                "pitch": (
                    "FLOAT",
                    {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.1, "tooltip": "Elevation; positive looks up."},
                ),
                "roll": (
                    "FLOAT",
                    {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.1},
                ),
                "hfov": (
                    "FLOAT",
                    {"default": 90.0, "min": 1.0, "max": 179.0, "step": 0.1, "tooltip": "Horizontal field of view in degrees. Vertical FOV follows from width/height."},
                ),
                "width": ("INT", {"default": 1280, "min": 1, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 720, "min": 1, "max": 16384, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("view",)
    FUNCTION = "render"
    CATEGORY = "Iris360"

    def render(self, image, yaw, pitch, roll, hfov, width, height):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise TypeError("image must be a ComfyUI IMAGE tensor [B,H,W,3]")
        outs = []
        for i in range(image.shape[0]):
            src = _tensor_to_uint8(image[i])
            out = render_view(
                src,
                yaw_deg=float(yaw),
                pitch_deg=float(pitch),
                roll_deg=float(roll),
                hfov_deg=float(hfov),
                width=int(width),
                height=int(height),
            )
            outs.append(_pil_to_tensor(Image.fromarray(out))[0])
        return (torch.stack(outs, dim=0),)


NODE_CLASS_MAPPINGS = {
    "Iris360GeneratePanorama": Iris360GeneratePanorama,
    "Iris360ExtractLatLonPatch": Iris360ExtractLatLonPatch,
    "Iris360RenderPerspective": Iris360RenderPerspective,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Iris360GeneratePanorama": "Iris-360 Generate Panorama",
    "Iris360ExtractLatLonPatch": "Iris-360 Extract Lat/Lon Patch",
    "Iris360RenderPerspective": "Iris-360 Render Perspective",
}
