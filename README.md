# ComfyUI-iris360

ComfyUI custom nodes for **Sperid Labs iris-360**: a 9B open-weights model that generates
3200×1600 equirectangular 360° panoramas from a prompt, 1–4 photos, or both.

## Nodes

- **Iris-360 Generate Panorama**
  - Text / photo / text+photo generation.
  - Runs **in-process inside ComfyUI** (no separate server or Python process). The upstream
    `iris360` package is vendored under `vendor/iris-360`.
  - The pipeline is loaded once and cached in host memory, then offloaded to the selected
    CUDA device one component at a time with tiled VAE decode, so idle VRAM is not held
    between requests. ComfyUI's cached models are released before loading/running it.
  - `weights` accepts either a Hugging Face repo id (default: `speridlabs/iris-360`) or a
    local weights directory.
  - Saves the PNG with its GPano 360° metadata under ComfyUI's `output/` directory and
    returns an `IMAGE` plus the saved path.
- **Iris-360 Extract Lat/Lon Patch**
  - Four geometry parameters: center `longitude`, center `latitude`, `width_px`,
    `height_px` in source equirectangular pixels.
  - `3200×1600` source ⇒ `1 px = 0.1125°` in both axes.
  - Strictly rejects patches that cross or touch either polar line (`±90°` latitude).
  - Produces a flattened local lat/lon patch; this is a spherical quad unwrap, not a
    rectilinear pinhole view.
- **Iris-360 Render Perspective**
  - Rectilinear/gnomonic view from a 2:1 equirectangular image.
  - Parameters: `yaw`, `pitch`, `roll`, `hfov`, output `width`/`height`.
  - `vfov` is derived from `hfov` and `width/height`.

## Weights

The vendored code is in `vendor/iris-360` (source and licenses included there). Model
weights are not included. Either let the pipeline load the repo id
`speridlabs/iris-360`, or download a local copy:

```bash
python download_weights.py --dest /path/to/ComfyUI/models/iris-360
```

Then set the node's `weights` widget to that directory. `fast` and `dev` use int8 weights;
`base` uses bf16.

License: non-commercial (iris-360 Dev + FLUX.2 Klein non-commercial); see
`vendor/iris-360/LICENSE.md` and `vendor/iris-360/LICENSE-FLUX.md`.

## GPU selection

`device` uses ComfyUI's visible CUDA mapping (`auto`, `cuda`, `cuda:0`, `cuda:1`, `cpu`).
The pipeline is loaded in host memory and offloaded to the chosen card with tiled decode.
Before loading/running, the node unloads ComfyUI's cached models to free VRAM.

## Tools

- `extract_latlon_patch.py` — standalone four-parameter lat/lon patch CLI
- `render_equirect_view.py` — standalone rectilinear view renderer
- `test_patch_limits.py` — polar-line/limit accuracy tests
- `download_weights.py` — resumable parallel range downloader for the weights

Run tests:

```bash
python test_patch_limits.py
```
