# fluxklein9b

ComfyUI + **FLUX.2 [klein] 9B** on RunPod — text-to-image, mask-driven
inpainting and multi-reference editing — configured entirely through
environment variables, with all
weights living on a network volume so restarts don't re-download 35 GB.

```
Dockerfile                        image for the RunPod template
.github/workflows/build.yml       CI build + publish to GHCR
scripts/entrypoint.sh             wires ComfyUI to the volume, then launches
scripts/provision.py              idempotent downloader (models + LoRAs)
scripts/notify.sh                 push notifications (ntfy)
scripts/fastfetch.py              parallel copies and downloads
scripts/sync_global.py            copies workflows to a global volume
workflows/flux2_klein_t2i.json        text to image, with a LoRA stack
workflows/flux2_klein_inpaint.json    LanPaint inpainting
workflows/flux2_klein_multi_edit.json  multi-reference instruction editing
tools/selftest.py                 offline checks (make check)
tools/gen_workflows.py            regenerates + validates all three graphs
.env.example                      every env var, documented
Makefile                          make check / build / run / workflows
```

No LoRA is baked into the image or the workflows — they ship with placeholder
rows, all switched off. Point `LORAS` at your own Hugging Face bucket, and
everything in it lands on the volume on the next boot.

## Your LoRAs

Set one line, once:

```
LORAS=https://huggingface.co/buckets/<you>/<bucket>
```

Each boot lists the bucket and downloads every `.safetensors` that isn't on the
volume yet, or that changed since. Upload a new LoRA, start a pod, done.

- One folder only: `https://huggingface.co/buckets/<you>/<bucket>/resolve/<folder>`.
- A model repo works too: `https://huggingface.co/<you>/<repo>`.
- A link ending in a filename (what HF's *copy download link* gives you) still
  means just that one file. `name.safetensors=<url>` saves it under another name.
- One entry per line; folders and single files can be mixed.
- A private bucket needs an `HF_TOKEN` that can read it.
- LoRAs deleted from the bucket stay on the volume unless `PRUNE_LORAS=true`.

**Your workflows** can live in the same bucket: put the `.json` files in a folder
called `workflows` and they show up in ComfyUI's sidebar on every pod. One with
the same name as a bundled workflow replaces it. This image is public, so a
private bucket is the place for anything with your own prompts in it. Edits you
make on a pod are not sent back: export the workflow and upload it again.

## What's different from Flux 1

Klein is not a drop-in swap for FLUX.1-dev, so if you're coming from a Flux 1
setup, these will bite:

| | FLUX.1-dev | FLUX.2 klein 9B |
|---|---|---|
| Text encoder | T5-XXL + CLIP-L (`DualCLIPLoader`) | **Qwen3-8B** (`CLIPLoader`, `type=flux2`) |
| Empty latent | `EmptySD3LatentImage` | `EmptyFlux2LatentImage` |
| Sampler | `SamplerCustomAdvanced` + guider | plain `KSampler` |
| Steps / cfg | 20 / n-a | **4 / 1.0** — Klein is step-distilled |
| Image conditioning | n-a | `ReferenceLatent` |
| Model size | 23.8 GB | 18.16 GB (bf16) |

Four steps is the reference configuration, not a speed compromise. Guidance
lives in `FluxGuidance` (default 4.0); `cfg` stays at 1.0, which is why the
negative branch is a `ConditioningZeroOut` that never actually gets evaluated.

## Models

Downloaded automatically on first boot, ~34.9 GB total:

| file | size | subdir | gated |
|---|---|---|---|
| `flux-2-klein-9b.safetensors` | 18.16 GB | `diffusion_models` | **yes** |
| `qwen_3_8b.safetensors` | 16.38 GB | `text_encoders` | no |
| `flux2-vae.safetensors` | 0.34 GB | `vae` | no |

The Black Forest Labs weights are **licence-gated**. Accept the terms at
<https://huggingface.co/black-forest-labs/FLUX.2-klein-9B> and set `HF_TOKEN`.

> Use a classic **Read** token. Fine-grained tokens don't get gated-repo
> access unless you explicitly tick *"Read access to contents of all public
> gated repos you can access"*. That omission shows up as a **403**, not a
> 401 — the token is fine, the account just isn't authorised.

HuggingFace's search API reports `gated: null` for these repos, which is
wrong; a real request returns 401. Don't trust the metadata.

fp8 variants exist (9.43 GB model, 8.66 GB encoder) if you want to trade a
little quality for half the download — see the commented `EXTRA_MODELS` lines
in `.env.example`. On a 32 GB card bf16 fits comfortably, since ComfyUI
evicts the text encoder before loading the transformer.

## How the caching works

`provision.py` writes `<volume>/models/.provision-manifest.json` recording the
source URL and byte size of everything it fetched. On each boot:

1. file missing → download
2. file present and manifest matches url+size → skip, no network call
3. file present but not in the manifest → `HEAD` the URL, compare
   `Content-Length`, skip if equal
4. sizes differ → re-download

So adding one line to `LORAS` fetches exactly that one file. For files that come
from a folder link, one listing request per boot replaces steps 2–4: it carries
each file's size and content hash, so a LoRA replaced under the same name is
re-downloaded even when its size didn't change. Downloads go to
`.part` and are renamed on success, so an interrupted pod won't leave a
truncated file that looks valid.

Files known to be too big for the free space are refused, rather than filling the
disk and dying at 60%. Permanent failures (401/403/404, out of disk) fail
immediately with an explanation instead of five pointless retries.

## Setup

### 1. Build the image

Push to `main` and GitHub Actions publishes
`ghcr.io/dimitar-stanevv/fluxklein9b:latest`. Nothing to run locally. To try a
branch, run the **build image** workflow on it by hand: the image is tagged with
the branch name (`feat/x` becomes `feat-x`) and `:latest` stays as it is.

**Make the package public once**, or RunPod can't pull it — the package page is
linked from the workflow's summary, under *Package settings → Change visibility*.

> Build in CI rather than locally on Apple Silicon: `--platform linux/amd64`
> runs the torch install under qemu emulation and takes roughly an hour.
> `make build` is there for Linux hosts.

### 2. Volume: you probably don't need one

With nothing attached, every pod downloads the models from Hugging Face in
parallel. That was the fastest option when measured on 2027-01-01 (RTX 4090,
EU-RO-1, one run each, deploy to first image):

| | time |
|---|---|
| no volume | 3 min 39 s |
| global volume | 4 min 34 s |
| network volume, before parallel loading | 18 min 46 s |

It costs nothing to store and works in every data center. Images and edited
workflows are gone when the pod is deleted, and a pod can't start while Hugging
Face is down. Speed depends on the data center: EU-RO-1 and US-IL-1 reached over
800 MB/s, EUR-IS-2 about 210 MB/s. Skip to step 3, or for a network volume:

RunPod → Storage → Network Volume. **100 GB minimum** — the stack is ~35 GB,
and you want room for LoRAs, outputs, and enough headroom to *re-download* a
model without deleting the old one first.

That last point is not theoretical: a 50 GB volume holds the models but leaves
no space to replace a corrupted one, which turns into a boot loop.

### 3. Template

| field | value |
|---|---|
| Template name | `fluxklein9b` |
| Template type | Pods |
| Compute type | NVIDIA GPU |
| Container image | `ghcr.io/dimitar-stanevv/fluxklein9b:latest` |
| Start command | *(leave empty — the image has a CMD)* |
| Container disk | **65 GB** (35 GB of models, your LoRAs, room to work; 20 GB is enough with a network volume) |
| Persistent storage mount path | `/workspace` |
| HTTP Ports | label `comfyui`, port `8188` |
| Environment variables | see `.env.example` |

Put `HF_TOKEN` in as a **Secret** (the key icon), not a plain env var.

### 4. Deploy

Deploy a pod. The log shows ~35 GB arriving, which takes under a minute in a fast
data center. Open the pod's `8188` HTTP port → ComfyUI.
All three workflows are seeded into `/workspace/user/default/workflows`.

Delete the pod when you are done.

## Global volume instead of a network volume

A network volume ties you to one data center, so if it has no free GPU you
can't start. A Runpod
[global volume](https://docs.runpod.io/storage/globalvolume/overview) can be
mounted in any of them. It is object storage though, not a real file system
(no atomic rename, no locks, no permissions), so the template uses it only for
files that are written once:

| On the global volume (`/workspace-global/fluxklein9b/`) | On the pod's own disk (`/workspace`) |
|---|---|
| `models/`: the Klein stack and your LoRAs | a copy of them, made on every boot |
| `workflows/`: copies of your workflows | images, inputs, nodes installed through ComfyUI-Manager |

ComfyUI reads a model with a single stream, which took 6 minutes straight from a
global volume. So every boot copies the models to the pod's own disk first, 16
pieces at a time. LoRAs follow while ComfyUI starts: if one is missing from the
list, wait for `LoRAs ready` in the log and press **R**. New files are downloaded
to the pod and sent to the volume afterwards.

Workflows saved by earlier pods are put back on every boot, and edits are copied
over about 10 seconds after you save them. Generated images are not: save the
ones you want before you delete the pod.

**Setup.** Same template settings as above, except:

1. **Storage → New volume → Global volume.** There is no size or data center.
2. Container disk **35 GB plus your LoRAs plus 10 GB**, volume disk **0**.
3. When deploying, attach the global volume and set its mount path to
   **`/workspace-global`**. Runpod suggests `/workspace`, which would put
   everything on object storage.

The log should say `global volume: models and workflows are kept in
/workspace-global/fluxklein9b`.

**Good to know**

- Input images and nodes installed through ComfyUI-Manager are gone with the
  pod. Add nodes you always need to the Dockerfile.
- A workflow you delete comes back on the next pod. Delete it in `workflows/`
  on the global volume too.
- The first 100 GB across all your global volumes is free, then $0.09/GB/month,
  plus small request fees. At a $0 balance they are deleted after 15 days.
- On the very first pod, keep it running until the log says the new files were
  saved to the global volume.

## Notifications

Set `NTFY_TOPIC` and every pod sends a push notification through
[ntfy](https://ntfy.sh) when ComfyUI is ready, with a link that opens it. You
also hear about it when the models can't be downloaded or ComfyUI doesn't start.
Install the ntfy app and subscribe to the same topic. Pick a name that is hard to
guess: whoever knows it can read the notifications, including the pod link.

## The workflows

### `flux2_klein_t2i.json`

`UNETLoader` → `Power Lora Loader (rgthree)` → `CLIPTextEncode` →
`FluxGuidance` → `KSampler` → `VAEDecode` → `SaveImage`.

The Power Lora Loader holds an arbitrary list of LoRAs with per-row on/off
toggles and strength sliders; hit **➕ Add Lora** for more rows. It ships with
three rows, all off — pick a LoRA in a row and flip it on.

Unlike the Flux 1 template, CLIP runs *through* the LoRA loader here. If a
LoRA you load has no text-encoder weights that's harmless; if it does, they
get applied, which is usually what you want.

### `flux2_klein_inpaint.json`

Load an image, right-click it → **Open in MaskEditor**, paint the region to
change, describe what should appear there, queue.

The source image is scaled to ~1 MP and encoded once. That latent gets used
twice: as `ReferenceLatent` conditioning so the model sees the untouched
scene, and as the latent to denoise with `SetLatentNoiseMask` restricting
changes to the painted area. Sampling goes through **LanPaint**, which
iterates ("thinks") a few times per step to make the patch agree with its
surroundings — `LanPaint_NumSteps` is that dial, default 2 here.

An `Image Comparer (rgthree)` node shows before/after with a slider.

The mask deliberately isn't resized: ComfyUI interpolates the noise mask to
the latent's shape at sample time, and `ImageScaleToTotalPixels` preserves
aspect ratio, so the two always agree without extra nodes.

**Tuning:** if the patch doesn't blend, raise `LanPaint_NumSteps` to 4–5
(slower, more coherent). If it ignores your prompt, switch
`LanPaint_PromptMode` to `Prompt First`. If it changes things outside the
mask, check your mask actually covers what you painted — `MaskEditor` writes
into the alpha channel, and re-loading the image resets it.

### `flux2_klein_multi_edit.json`

Instruction editing with up to three reference images — *"replace the car in
image 1 with the car from image 2"*.

There is no separate "edit model": FLUX.2 conditions on images by attaching
them as reference latents, so editing is a wiring pattern on the same
weights. Each reference gets its own `LoadImage` → `ImageScaleToTotalPixels`
→ `VAEEncode` → `ReferenceLatent`, chained conditioning-to-conditioning. The
latent being denoised is **empty**; the references carry the content and the
prompt says what to do with them.

References 2 and 3 ship **bypassed**, so the graph runs with a single image
out of the box. Ctrl+B on a branch to bring it in — a bypassed
`ReferenceLatent` passes its conditioning straight through, so the chain
stays valid with any subset enabled.

Refer to the images by number in the prompt, in the order the branches are
chained. Set **Output size** (`EmptyFlux2LatentImage`) to match your source's
aspect ratio — the result is generated at that size, not inherited from the
reference images.

For masked, localised edits where nothing outside the mask may move, use the
inpainting graph instead. This one regenerates the whole frame.

### Regenerating

```bash
python3 tools/gen_workflows.py
```

All three graphs are generated, not hand-written. The generator refuses to write a
file whose links don't reconcile from both ends — every input's link id must
exist and point back at the right node and slot, and every id in an output's
link list must originate there.

## Custom nodes

Only two are baked into the image; everything else in both graphs is
ComfyUI core.

| node pack | provides |
|---|---|
| [scraed/LanPaint](https://github.com/scraed/LanPaint) | `LanPaint_KSampler` |
| [rgthree/rgthree-comfy](https://github.com/rgthree/rgthree-comfy) | Power Lora Loader, Image Comparer |

ComfyUI-Manager is also installed; anything you add through it lands in
`/workspace/custom_nodes` and persists, and the entrypoint installs its
`requirements.txt` on the next boot.

## Driving it from code

The pod exposes ComfyUI's HTTP API at the same proxy URL:

```
https://<pod-id>-8188.proxy.runpod.net/prompt
```

`POST /prompt` with `{"prompt": <api-format graph>}` queues a job, then poll
`GET /history/<prompt_id>` and fetch results from `GET /view?filename=...`.
To get the API-format graph: **Settings → Enable dev mode options**, then
**Workflow → Export (API)**.

The proxy URL is public and unauthenticated. Anyone with the pod id can queue
jobs on your GPU. Keep the pod short-lived, or put something of your own in
front of it.

## Notes

- **Blackwell needs CUDA 12.8+.** Torch built for cu121/cu124 throws
  `no kernel image is available for execution on the device` on a 5090. The
  Dockerfile pins the cu128 wheel index. cu128 also covers Ada and Ampere, so
  the same image runs on a 4090.
- On 24 GB cards the bf16 stack still works — ComfyUI evicts the encoder
  before loading the transformer, so peak usage is ~18 GB — but it's tight
  once LoRAs are patched in. The fp8 pair is the safer choice there.
- The workflow graphs here are written from scratch against the public node
  vocabulary. They are not derived from the GPL-3.0 workflow collections that
  demonstrate the same techniques.

## Credits

The inpainting approach follows [LanPaint](https://github.com/scraed/LanPaint)
by scraed. [axiomgraph/ComfyUIWorkflow](https://github.com/axiomgraph/ComfyUIWorkflow)
is a large collection of FLUX.2 Klein workflows worth reading (GPL-3.0).
