# ComfyUI-iris360

ComfyUI custom nodes for **Sperid Labs iris-360**: a 9B open-weights model that generates
3200×1600 equirectangular 360° panoramas from a prompt, 1–4 photos, or both.

## Nodes

- **Iris-360 Generate Panorama**
  - Text / photo / text+photo generation.
  - Runs **in-process inside ComfyUI** (no separate server or Python process): the
    node imports the `iris360` package from `iris_path` and loads the pipeline once.
  - The cached pipeline lives in host memory and is offloaded to the selected CUDA
    device one component at a time with tiled VAE decode, so idle VRAM is not held
    between requests. ComfyUI's cached models are released before loading/running it
    to avoid VRAM collisions.
  - Saves the PNG with its GPano 360° metadata under ComfyUI's `output/` directory
    and returns an `IMAGE` plus the saved path.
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
  - `vfov` is derived from `hfov` and `width/height`; do not specify incompatible
    horizontal/vertical FOV and aspect ratios.

## Requirements / paths

The node imports iris-360 directly into ComfyUI's Python environment and executes it
in the same process. The original upstream `.venv` is no longer used at runtime; it
can remain for CLI experiments.

Current local defaults:

- iris-360 source checkout: `/mnt/data/iris-360` (`iris_path` widget)
- weights: `/mnt/data/models/iris-360` (`weights` widget)
- non-commercial license (iris-360 Dev + FLUX.2 Klein non-commercial)

Both paths are node widgets and can be changed in the UI. A legacy value pointing to
`/mnt/data/iris-360/.venv/bin/python` is still accepted by `iris_path` for compatibility
with older saved workflows.

## GPU selection

In-process `device` uses ComfyUI's visible CUDA mapping:

- Current `w3090_4080` server order: `cuda:0` = RTX 4080 SUPER, `cuda:1` = RTX 3090 Ti.
- Before loading/running iris-360, the node unloads ComfyUI's cached models to free VRAM;
  the iris pipeline itself is kept in host memory and offloaded to the chosen card.
- `fast` uses 8 steps; `dev` uses 50 steps; `base` is the guided 50-step model.

`iris-360` `fast` + `dev` int8 weights are installed (~27.4 GB total); generation takes
roughly 80 seconds cold on a 3090 Ti with `fast` BEFORE prompt-enhancer rewrite.

## Tools moved into this repo

- `extract_latlon_patch.py` — standalone four-parameter lat/lon patch CLI
- `render_equirect_view.py` — standalone rectilinear view renderer
- `test_patch_limits.py` — polar-line/limit accuracy tests
- `download_weights.py` — resumable parallel range downloader used to fetch the model

Run tests:

```bash
python test_patch_limits.py
```
