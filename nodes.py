"""ComfyUI nodes for iris-360 equirectangular panorama generation and projection helpers."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import folder_paths

from .extract_latlon_patch import extract_quad
from .render_equirect_view import render_view

LOG = logging.getLogger("iris360")
GENERATION_TIMEOUT_S = 1800
DEFAULT_IRIS_PYTHON = "/mnt/data/iris-360/.venv/bin/python"
DEFAULT_IRIS_WEIGHTS = "/mnt/data/models/iris-360"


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


def _configure_device(env: dict, device: str) -> str | None:
    """Map the node's device choice onto the iris-360 subprocess.

    Explicit cuda:N is handled by restricting CUDA_VISIBLE_DEVICES to that visible
    device and letting iris-360 use its automatic memory placement (which enables
    tiled decode on 24 GB cards). Passing --device cuda:N would force manual
    placement and can OOM on a 24 GB card during decode.
    """
    if device in ("auto", "cuda"):
        return None
    if device == "cpu":
        return "cpu"
    if device.startswith("cuda:"):
        try:
            index = int(device.split(":", 1)[1])
        except ValueError as exc:
            raise ValueError(f"invalid device choice: {device!r}") from exc
        if index < 0:
            raise ValueError(f"invalid device choice: {device!r}")
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible:
            tokens = [token.strip() for token in visible.split(",") if token.strip()]
            if index >= len(tokens):
                raise ValueError(
                    f"{device} is outside ComfyUI's visible CUDA devices: "
                    f"CUDA_VISIBLE_DEVICES={visible!r}"
                )
            env["CUDA_VISIBLE_DEVICES"] = tokens[index]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(index)
        return None
    raise ValueError(f"invalid device choice: {device!r}")


class Iris360GeneratePanorama:
    """Generate a 3200x1600 equirectangular 360-degree panorama with iris-360."""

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
                        "tooltip": "cuda:0/cuda:1 restrict the subprocess to that visible ComfyUI CUDA device and keep automatic memory placement. If ComfyUI is holding cuda:0, choose cuda:1.",
                    },
                ),
                "weights": (
                    "STRING",
                    {
                        "default": DEFAULT_IRIS_WEIGHTS,
                        "tooltip": "Local directory containing the downloaded iris-360 model repository.",
                    },
                ),
                "python_path": (
                    "STRING",
                    {
                        "default": DEFAULT_IRIS_PYTHON,
                        "tooltip": "Python executable of the isolated iris-360 environment.",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "Iris360/iris360",
                        "tooltip": "Output prefix under ComfyUI's output directory. The PNG keeps its GPano 360 metadata.",
                    },
                ),
            },
            "optional": {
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
        python_path,
        filename_prefix,
        reference_images=None,
    ):
        prompt = (prompt or "").strip()
        python_exe = Path(python_path).expanduser()
        weights_dir = Path(weights).expanduser()
        if not python_exe.is_file():
            raise RuntimeError(f"iris-360 Python executable not found: {python_exe}")
        if not weights_dir.is_dir():
            raise RuntimeError(
                f"iris-360 weights directory not found: {weights_dir}; "
                "run tools/download_weights.py first or set the weights widget"
            )
        if not prompt and reference_images is None:
            raise ValueError("provide a prompt, reference_images, or both")

        image_count = 0
        if reference_images is not None:
            if not isinstance(reference_images, torch.Tensor):
                raise TypeError("reference_images must be a ComfyUI IMAGE tensor")
            if reference_images.ndim != 4:
                raise ValueError(f"reference_images must have shape [B,H,W,3], got {tuple(reference_images.shape)}")
            image_count = int(reference_images.shape[0])
            if not 1 <= image_count <= 4:
                raise ValueError(f"iris-360 accepts 1 to 4 reference photos, got {image_count}")

        out_path, _ = _next_output_path(filename_prefix, 3200, 1600)
        cmd = [
            str(python_exe),
            "-m",
            "iris360.sample",
            "--weights",
            str(weights_dir),
            "--variant",
            variant,
            "--precision",
            precision,
            "--seed",
            str(int(seed)),
            "--out",
            out_path,
        ]
        if prompt:
            cmd += ["--prompt", prompt]
        if not enhance_prompt:
            cmd.append("--no-enhance")

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        explicit_device = _configure_device(env, device)
        if explicit_device is not None:
            cmd += ["--device", explicit_device]
        iris_root = python_exe.absolute().parent.parent.parent
        cwd = str(iris_root) if (iris_root / "iris360").is_dir() else None

        with tempfile.TemporaryDirectory(prefix="iris360_refs_") as tmpdir:
            for i in range(image_count):
                arr = _tensor_to_uint8(reference_images[i])
                ref_path = os.path.join(tmpdir, f"reference_{i}.png")
                Image.fromarray(arr).save(ref_path)
                cmd += ["--image", ref_path]

            LOG.info("iris-360: running %s variant=%s device=%s", " ".join(cmd), variant, device)
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=GENERATION_TIMEOUT_S,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"iris-360 generation timed out after {GENERATION_TIMEOUT_S}s"
                ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"iris-360 failed (exit {proc.returncode}): {detail[-4000:]}")
        if not os.path.isfile(out_path):
            raise RuntimeError(f"iris-360 finished but did not write {out_path}")
        if proc.stderr:
            LOG.info("iris-360 log:\n%s", proc.stderr.strip()[-4000:])

        with Image.open(out_path) as im:
            tensor = _pil_to_tensor(im)
        return (tensor, out_path)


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
