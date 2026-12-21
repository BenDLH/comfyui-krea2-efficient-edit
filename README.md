# Krea 2 Efficient Edit

A ComfyUI node that makes Krea 2 Identity Edit faster on local edits: change a mug, add a hat,
recolour a coat, remove an object. It runs the first steps on the whole picture, reads where the
edit is going from the model's own prediction, and runs the remaining steps on that region only.
The result is pasted back into your source, so every pixel outside the edited box is the original.

Built on [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) by Conrad Locke,
which it needs installed.

https://github.com/user-attachments/assets/4080cfcc-536c-4def-80f3-e3ccf98a5578

## How it works

1. **Whole frame, first steps.** The edit starts as normal: the source goes in as reference
   tokens, the target is noise. By about a quarter of the steps (2 of 8 on Turbo) the model's
   clean-image prediction already shows where the edit is heading, even if the details are a blur.
2. **Read the region.** The prediction is compared with the source. The threshold is set
   relative to how much the whole frame moved, so a global colour shift does not mark everything.
   Small, strong changes (glasses, a smile) count too. The region is padded and snapped to the
   model's 16 px token grid.
3. **Finish on the crop.** The partly denoised latent is cut to the box. The edit is set up again
   on the cropped source, and the remaining steps run on that crop alone.
4. **Paste back.** Finishing on a crop can shift its colour by a few levels. The crop is moved
   back by its median colour difference from the source, measured where the edit left the picture
   alone. Near the sides that meet the source, the local difference left over is removed too,
   fading out before it reaches the edit, so flat areas like sky meet the source without a step.
   Then the crop is pasted with a feathered border. There's no seam, and nothing outside the box changes.

If nothing changed, or the box would cover more than `max_crop` of the frame (a relight, a new
background, two edits far apart), the remaining steps run on the whole frame. That costs only
0.1-0.2 s over a plain edit, because the first steps are kept rather than rerun.

## Speed

Krea 2 Turbo fp8, 8 steps, cfg 1, euler / simple, RTX 4090, end to end per image (mean of two seeds):

| edit | size | plain edit | this node | speed-up |
|---|---|---|---|---|
| hat on a woman at a market stall | 2368x1776 | 107.5 s | 35.0 s | 3.1x |
| colour of a distant umbrella | 2368x1776 | 106.6 s | 30.8 s | 3.5x |
| coat on a second shopper | 2368x1776 | 102.4 s | 37.1 s | 2.8x |
| insert a walking man | 2368x1776 | 166.5 s | 72.2 s | 2.3x |
| remove a saucer | 1168x896 | 13.9 s | 5.1 s | 2.7x |
| mug colour | 1168x896 | 14.2 s | 5.4 s | 2.6x |
| add glasses | 1168x896 | 13.9 s | 5.4 s | 2.6x |
| hair colour and curls | 1168x896 | 14.0 s | 5.8 s | 2.4x |
| boat on a lake, with its reflection | 1168x896 | 13.9 s | 7.0 s | 2.0x |
| sweater colour | 896x1168 | 14.1 s | 8.0 s | 1.8x |
| wall behind a person | 896x1168 | 14.3 s | 8.7 s | 1.6x |
| person on a bench (box 2/3 of the frame) | 1168x896 | 21.1 s | 16.5 s | 1.3x |
| relight the whole scene | 1168x896 | 14.3 s | 14.5 s | falls back |

The bigger the picture and the smaller the edit, the bigger the saving.

Krea 2 Raw fp8, 30 steps, cfg 4, euler / simple (the region is read after step 8), one seed:

| edit | size | plain edit | this node | speed-up |
|---|---|---|---|---|
| remove a saucer | 1168x896 | 102.6 s | 37.0 s | 2.8x |
| mug colour | 1168x896 | 103.8 s | 39.7 s | 2.6x |
| add glasses | 1168x896 | 102.6 s | 43.2 s | 2.4x |
| hair colour and curls | 1168x896 | 102.8 s | 49.7 s | 2.1x |
| person on a bench | 1168x896 | 154.0 s | 96.9 s | 1.6x |

## Install

Install [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) (1.2.5 or newer)
and its models first. Then clone this repository into `ComfyUI/custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/BenDLH/comfyui-krea2-efficient-edit
```

Or install it from ComfyUI-Manager. No extra Python dependencies.

## Use

Open `example_workflows/krea2_efficient_edit.json`. Compared with the Krea2Edit example, one node
replaces four (`Krea2EditModelPatch`, `EmptySD3LatentImage`, `KSampler`, `VAEDecode`): wire the
model with the LoRA applied, both `Krea2EditGroundedEncode` outputs, the VAE and your scaled image
into **Krea 2 Efficient Edit**.

| input | what it does |
|---|---|
| `model` | Krea 2 with the Identity Edit LoRA applied. Not patched: the node patches it itself. |
| `image` | the picture to edit, at the output size (around 1 MP, or larger for single-subject edits) |
| `image_b` | optional second reference, e.g. a person to place in the scene |
| `ref_boost`, `ref_boost_a` | as on `Krea2EditModelPatch` (4 is the recommended `ref_boost`) |
| `mode` | `crop`, or `whole frame` for a plain edit to compare against |
| `crop_after` | share of the steps run on the whole frame before the region is read (0.25 = 2 of 8) |
| `max_crop` | a box larger than this share of the frame runs on the whole frame (0.7) |
| `batch_size` | images with seeds `seed`, `seed+1`, ...; each finds its own region |

The second output, `crop_mask`, shows where each result was pasted (all zero when it ran on the
whole frame). The console logs the decision and box for every image.

The output is the input size rounded down to a multiple of 8 pixels, as with a plain
KSampler + VAEDecode.

## Limits

- Tested on Krea 2 Turbo at cfg 1 (euler, euler_ancestral and dpmpp_2m with the simple
  scheduler, euler with beta, 8 and 12 steps) and on Krea 2 Raw at 30 steps, cfg 4, euler /
  simple. Other samplers and settings are untested.
- The beta scheduler's early steps are noisier, so it finds bigger boxes and saves less.
- An ancestral sampler adds fresh noise each step, which can hide a very small edit at the
  early step; that edit then runs on the whole frame.
- A person inserted into a small region can look into the camera more often than in a
  whole-frame edit: in the crop they are the main subject rather than a passer-by.
- The same seed gives a different picture from a whole-frame edit, because the last steps see a
  different canvas.
- Edits whose first steps show nothing (very subtle changes) run on the whole frame.

## Licence

Apache-2.0, the same as comfyui-krea2edit.

Made while building Image Studio, for generating and editing on your own GPU. [Join the waitlist](https://image-studio-phi-nine.vercel.app/auth/login).
