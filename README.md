# ComfyUI-iris360

ComfyUI custom nodes for **Sperid Labs iris-360**: a 9B open-weights model that generates
3200×1600 equirectangular 360° panoramas from a prompt, 1–4 photos, or both.

## Nodes

- **Iris-360 Generate Panorama**
  - Text / photo / text+photo generation.
  - Calls the isolated iris-360 environment through a subprocess so ComfyUI's own
    Torch/Transformers environment is not modified.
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

The iris-360 model environment is kept separate because it uses PyTorch 2.13 and
Transformers 5.15 (pinned by the fork), while ComfyUI runs its own environment.

Current local defaults:

- iris-360 code / isolated venv: `/mnt/data/iris-360`
  - Python: `/mnt/data/iris-360/.venv/bin/python`
- weights: `/mnt/data/models/iris-360`
- non-commercial license (iris-360 Dev + FLUX.2 Klein non-commercial)

Both paths are node widgets and can be changed in the UI.

## GPU selection

The subprocess inherits ComfyUI's `CUDA_VISIBLE_DEVICES` mapping:

- Current `w3090_4080` server order: `cuda:0` = RTX 4080 SUPER, `cuda:1` = RTX 3090 Ti.
- If ComfyUI already holds a model on `cuda:0`, pick `device=cuda:1` for iris-360.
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

## Usage note

This repository is currently a local working tree at
`/home/div/Documents/codes/comfy-data/custom_nodes/ComfyUI-iris360` and has not been
committed or pushed.
