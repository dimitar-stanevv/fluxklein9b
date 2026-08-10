#!/usr/bin/env python3
"""Generate (and validate) the two bundled FLUX.2 Klein workflows.

Hand-writing ComfyUI's UI-format JSON is how you end up with a graph that
opens with silently missing wires. This builds both graphs from one shared
spec, then checks every link from both ends before writing anything:

  * every input's `link` id exists in `links` and points at that node + slot
  * every id in an output's `links` list has that node + slot as its origin

These graphs are written from scratch against the public node vocabulary.
Nothing is copied from the GPL-3.0 workflow collections that inspired them.

Run from the repo root:

    python tools/gen_workflows.py

Output: workflows/flux2_klein_t2i.json, workflows/flux2_klein_inpaint.json
"""

import json
import os
import sys

MODEL = "flux-2-klein-9b.safetensors"
CLIP = "qwen_3_8b.safetensors"
VAE = "flux2-vae.safetensors"

# Placeholder only — pick your actual LoRA from the dropdown once
# provision.py has pulled it onto the volume via the LORAS env var.
PLACEHOLDER_LORA = "my_lora.safetensors"

# Klein is step-distilled: 4 steps at cfg 1.0 is the reference configuration,
# not a speed compromise. Guidance lives in FluxGuidance instead.
STEPS = 4
CFG = 1.0
GUIDANCE = 4.0

T2I_PROMPT = (
    "A candid portrait photograph of a woman laughing in a sunlit kitchen, "
    "35mm film, visible grain, soft window light, natural skin texture"
)

INPAINT_PROMPT = (
    "a red ceramic coffee mug on the table, matching the lighting and "
    "perspective of the scene"
)

LANPAINT_INFO = "LanPaint KSampler."
LANPAINT_MODE = "\U0001F5BC️ Image Inpainting"


class Graph(object):
    def __init__(self):
        self.nodes = []
        self.links = []
        self._node_id = 0
        self._link_id = 0

    def add(self, type_name, pos, size, widgets=None, inputs=(), outputs=(),
            mode=0, title=None, props=None):
        self._node_id += 1
        node = {
            "id": self._node_id,
            "type": type_name,
            "pos": list(pos),
            "size": list(size),
            "flags": {},
            "order": 0,
            "mode": mode,
            "inputs": [{"name": n, "type": t, "link": None} for n, t in inputs],
            "outputs": [
                {"name": n, "type": t, "links": [], "slot_index": i}
                for i, (n, t) in enumerate(outputs)
            ],
            "properties": {"Node name for S&R": type_name},
            "widgets_values": widgets if widgets is not None else [],
        }
        if props:
            node["properties"].update(props)
        if title:
            node["title"] = title
        self.nodes.append(node)
        return node

    def connect(self, src, src_slot, dst, dst_slot):
        out = src["outputs"][src_slot]
        inp = dst["inputs"][dst_slot]
        if out["type"] != inp["type"]:
            raise ValueError(
                "type mismatch: %s.%s (%s) -> %s.%s (%s)"
                % (src["type"], out["name"], out["type"],
                   dst["type"], inp["name"], inp["type"])
            )
        self._link_id += 1
        lid = self._link_id
        self.links.append([lid, src["id"], src_slot, dst["id"], dst_slot, out["type"]])
        out["links"].append(lid)
        inp["link"] = lid
        return lid

    def _order(self):
        """Topological order, so ComfyUI's own sort has nothing to fix up."""
        incoming = {n["id"]: set() for n in self.nodes}
        outgoing = {n["id"]: set() for n in self.nodes}
        for _, src, _, dst, _, _ in self.links:
            incoming[dst].add(src)
            outgoing[src].add(dst)

        ready = sorted(nid for nid, deps in incoming.items() if not deps)
        order = 0
        while ready:
            nid = ready.pop(0)
            self._by_id(nid)["order"] = order
            order += 1
            for nxt in sorted(outgoing[nid]):
                incoming[nxt].discard(nid)
                if not incoming[nxt]:
                    ready.append(nxt)
                    ready.sort()
        if order != len(self.nodes):
            raise ValueError("graph has a cycle")

    def _by_id(self, nid):
        for n in self.nodes:
            if n["id"] == nid:
                return n
        raise KeyError(nid)

    def build(self):
        self._order()
        return {
            "last_node_id": self._node_id,
            "last_link_id": self._link_id,
            "nodes": self.nodes,
            "links": self.links,
            "groups": [],
            "config": {},
            "extra": {},
            "version": 0.4,
        }


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def validate(graph, name):
    errors = []
    by_id = {n["id"]: n for n in graph["nodes"]}
    links = {}
    for link in graph["links"]:
        if len(link) != 6:
            errors.append("malformed link entry: %r" % (link,))
            continue
        lid, src, src_slot, dst, dst_slot, ltype = link
        if lid in links:
            errors.append("duplicate link id %s" % lid)
        links[lid] = (src, src_slot, dst, dst_slot, ltype)

    for lid, (src, src_slot, dst, dst_slot, ltype) in links.items():
        if src not in by_id:
            errors.append("link %s originates at unknown node %s" % (lid, src))
        if dst not in by_id:
            errors.append("link %s targets unknown node %s" % (lid, dst))
        if src in by_id and not (0 <= src_slot < len(by_id[src]["outputs"])):
            errors.append("link %s: node %s has no output slot %s" % (lid, src, src_slot))
        if dst in by_id and not (0 <= dst_slot < len(by_id[dst]["inputs"])):
            errors.append("link %s: node %s has no input slot %s" % (lid, dst, dst_slot))

    for node in graph["nodes"]:
        for slot, inp in enumerate(node["inputs"]):
            lid = inp.get("link")
            if lid is None:
                errors.append("%s (id %s) input '%s' is not connected"
                              % (node["type"], node["id"], inp["name"]))
                continue
            if lid not in links:
                errors.append("%s (id %s) input '%s' references missing link %s"
                              % (node["type"], node["id"], inp["name"], lid))
                continue
            src, src_slot, dst, dst_slot, ltype = links[lid]
            if dst != node["id"] or dst_slot != slot:
                errors.append(
                    "link %s should target %s slot %s but the link says %s slot %s"
                    % (lid, node["id"], slot, dst, dst_slot))
            if ltype != inp["type"]:
                errors.append("link %s type %s but input '%s' wants %s"
                              % (lid, ltype, inp["name"], inp["type"]))

        for slot, out in enumerate(node["outputs"]):
            for lid in out.get("links") or []:
                if lid not in links:
                    errors.append("%s (id %s) output '%s' lists missing link %s"
                                  % (node["type"], node["id"], out["name"], lid))
                    continue
                src, src_slot, dst, dst_slot, ltype = links[lid]
                if src != node["id"] or src_slot != slot:
                    errors.append(
                        "link %s should originate at %s slot %s but the link says %s slot %s"
                        % (lid, node["id"], slot, src, src_slot))
                if ltype != out["type"]:
                    errors.append("link %s type %s but output '%s' is %s"
                                  % (lid, ltype, out["name"], out["type"]))

    if graph["last_node_id"] != max(by_id):
        errors.append("last_node_id %s but highest node id is %s"
                      % (graph["last_node_id"], max(by_id)))
    if links and graph["last_link_id"] != max(links):
        errors.append("last_link_id %s but highest link id is %s"
                      % (graph["last_link_id"], max(links)))

    if errors:
        print("FAIL %s" % name)
        for err in errors:
            print("  - %s" % err)
        return False
    print("ok   %s: %d nodes, %d links" % (name, len(graph["nodes"]), len(links)))
    return True


# --------------------------------------------------------------------------
# shared pieces
# --------------------------------------------------------------------------

def loaders(g):
    """UNet + Qwen3 text encoder + VAE. FLUX.2 uses a single CLIPLoader with
    type 'flux2', not Flux 1's DualCLIPLoader."""
    unet = g.add("UNETLoader", (40, 40), (340, 82),
                 widgets=[MODEL, "default"],
                 outputs=[("MODEL", "MODEL")])
    clip = g.add("CLIPLoader", (40, 180), (340, 106),
                 widgets=[CLIP, "flux2", "default"],
                 outputs=[("CLIP", "CLIP")])
    vae = g.add("VAELoader", (40, 340), (340, 58),
                widgets=[VAE],
                outputs=[("VAE", "VAE")])
    return unet, clip, vae


def power_lora(g, unet, clip, pos=(430, 40)):
    """rgthree Power Lora Loader: arbitrary LoRA list, per-row on/off.

    Ships with every row off so the graph runs on a fresh volume.
    """
    node = g.add(
        "Power Lora Loader (rgthree)", pos, (400, 240),
        widgets=[
            None,
            {"type": "PowerLoraLoaderHeaderWidget"},
            {"on": False, "lora": PLACEHOLDER_LORA, "strength": 1, "strengthTwo": None},
            {"on": False, "lora": "None", "strength": 1, "strengthTwo": None},
            {"on": False, "lora": "None", "strength": 1, "strengthTwo": None},
            "",
        ],
        inputs=[("model", "MODEL"), ("clip", "CLIP")],
        outputs=[("MODEL", "MODEL"), ("CLIP", "CLIP")],
        props={"Show Strengths": "Single Strength"},
        title="Power Lora Loader (rgthree)",
    )
    g.connect(unet, 0, node, 0)
    g.connect(clip, 0, node, 1)
    return node


# --------------------------------------------------------------------------
# text to image
# --------------------------------------------------------------------------

def build_t2i():
    g = Graph()
    unet, clip, vae = loaders(g)
    lora = power_lora(g, unet, clip)

    text = g.add("CLIPTextEncode", (880, 40), (420, 200),
                 widgets=[T2I_PROMPT],
                 inputs=[("clip", "CLIP")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="Prompt")
    guidance = g.add("FluxGuidance", (1360, 40), (300, 58),
                     widgets=[GUIDANCE],
                     inputs=[("conditioning", "CONDITIONING")],
                     outputs=[("CONDITIONING", "CONDITIONING")])
    # Klein runs at cfg 1.0, so the negative branch is never actually
    # evaluated — but KSampler still requires one. A zeroed-out copy of the
    # positive conditioning is the cheapest thing that satisfies it.
    zero = g.add("ConditioningZeroOut", (1360, 150), (300, 46),
                 inputs=[("conditioning", "CONDITIONING")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="Negative (unused at cfg 1.0)")
    latent = g.add("EmptyFlux2LatentImage", (880, 300), (340, 106),
                   widgets=[1024, 1024, 1],
                   outputs=[("LATENT", "LATENT")])
    sampler = g.add("KSampler", (1360, 250), (340, 262),
                    widgets=[0, "randomize", STEPS, CFG, "euler", "simple", 1.0],
                    inputs=[("model", "MODEL"), ("positive", "CONDITIONING"),
                            ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
                    outputs=[("LATENT", "LATENT")])
    decode = g.add("VAEDecode", (1760, 40), (260, 50),
                   inputs=[("samples", "LATENT"), ("vae", "VAE")],
                   outputs=[("IMAGE", "IMAGE")])
    save = g.add("SaveImage", (1760, 150), (460, 500),
                 widgets=["flux2-klein/t2i"],
                 inputs=[("images", "IMAGE")])

    g.connect(lora, 1, text, 0)
    g.connect(text, 0, guidance, 0)
    g.connect(text, 0, zero, 0)
    g.connect(lora, 0, sampler, 0)
    g.connect(guidance, 0, sampler, 1)
    g.connect(zero, 0, sampler, 2)
    g.connect(latent, 0, sampler, 3)
    g.connect(sampler, 0, decode, 0)
    g.connect(vae, 0, decode, 1)
    g.connect(decode, 0, save, 0)
    return g


# --------------------------------------------------------------------------
# inpainting
# --------------------------------------------------------------------------

def build_inpaint():
    """Mask-driven inpainting via LanPaint.

    The source image is scaled to ~1 MP and encoded once. That latent is used
    twice: as ReferenceLatent conditioning (so the model sees the untouched
    scene) and as the latent to denoise, with SetLatentNoiseMask restricting
    changes to the painted region.

    The mask goes in at the *original* resolution and is not resized here —
    ComfyUI interpolates the noise mask to the latent's shape at sample time,
    and ImageScaleToTotalPixels preserves aspect ratio, so the two agree.
    """
    g = Graph()
    unet, clip, vae = loaders(g)
    lora = power_lora(g, unet, clip, pos=(430, 40))

    load = g.add("LoadImage", (40, 460), (340, 320),
                 widgets=["example.png", "image"],
                 outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                 title="Source image — right-click > Open in MaskEditor")
    # widgets: upscale_method, megapixels, resolution_steps (advanced, default 1)
    scale = g.add("ImageScaleToTotalPixels", (430, 460), (340, 82),
                  widgets=["lanczos", 1.0, 1],
                  inputs=[("image", "IMAGE")],
                  outputs=[("IMAGE", "IMAGE")],
                  title="Fit to ~1 megapixel")
    encode = g.add("VAEEncode", (430, 590), (300, 46),
                   inputs=[("pixels", "IMAGE"), ("vae", "VAE")],
                   outputs=[("LATENT", "LATENT")])
    noise_mask = g.add("SetLatentNoiseMask", (880, 590), (300, 46),
                       inputs=[("samples", "LATENT"), ("mask", "MASK")],
                       outputs=[("LATENT", "LATENT")])

    text = g.add("CLIPTextEncode", (880, 40), (420, 200),
                 widgets=[INPAINT_PROMPT],
                 inputs=[("clip", "CLIP")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="What should appear in the masked area")
    # FLUX.2 conditions on images by attaching them as reference latents.
    reference = g.add("ReferenceLatent", (1360, 40), (300, 58),
                      inputs=[("conditioning", "CONDITIONING"), ("latent", "LATENT")],
                      outputs=[("CONDITIONING", "CONDITIONING")],
                      title="Show the model the original scene")
    guidance = g.add("FluxGuidance", (1360, 140), (300, 58),
                     widgets=[GUIDANCE],
                     inputs=[("conditioning", "CONDITIONING")],
                     outputs=[("CONDITIONING", "CONDITIONING")])
    zero = g.add("ConditioningZeroOut", (1360, 240), (300, 46),
                 inputs=[("conditioning", "CONDITIONING")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="Negative (unused at cfg 1.0)")

    lanpaint = g.add(
        "LanPaint_KSampler", (1360, 330), (360, 340),
        # seed, control, steps, cfg, sampler, scheduler, denoise,
        # LanPaint_NumSteps, LanPaint_PromptMode, LanPaint_Info, Inpainting_mode
        widgets=[0, "randomize", STEPS, CFG, "euler", "simple", 1.0,
                 2, "Image First", LANPAINT_INFO, LANPAINT_MODE],
        inputs=[("model", "MODEL"), ("positive", "CONDITIONING"),
                ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
        outputs=[("LATENT", "LATENT")])

    decode = g.add("VAEDecode", (1780, 40), (260, 50),
                   inputs=[("samples", "LATENT"), ("vae", "VAE")],
                   outputs=[("IMAGE", "IMAGE")])
    save = g.add("SaveImage", (1780, 150), (420, 440),
                 widgets=["flux2-klein/inpaint"],
                 inputs=[("images", "IMAGE")])
    compare = g.add("Image Comparer (rgthree)", (2240, 150), (420, 440),
                    widgets=["list"],
                    inputs=[("image_a", "IMAGE"), ("image_b", "IMAGE")],
                    title="Before / after")

    g.connect(lora, 1, text, 0)
    g.connect(load, 0, scale, 0)
    g.connect(scale, 0, encode, 0)
    g.connect(vae, 0, encode, 1)
    g.connect(encode, 0, noise_mask, 0)
    g.connect(load, 1, noise_mask, 1)

    g.connect(text, 0, reference, 0)
    g.connect(encode, 0, reference, 1)
    g.connect(reference, 0, guidance, 0)
    g.connect(text, 0, zero, 0)

    g.connect(lora, 0, lanpaint, 0)
    g.connect(guidance, 0, lanpaint, 1)
    g.connect(zero, 0, lanpaint, 2)
    g.connect(noise_mask, 0, lanpaint, 3)

    g.connect(lanpaint, 0, decode, 0)
    g.connect(vae, 0, decode, 1)
    g.connect(decode, 0, save, 0)
    g.connect(scale, 0, compare, 0)
    g.connect(decode, 0, compare, 1)
    return g


# --------------------------------------------------------------------------
# multi-reference editing
# --------------------------------------------------------------------------

MULTI_EDIT_PROMPT = (
    "Replace the car in image 1 with the car from image 2, matching the "
    "lighting, perspective and reflections of the original scene"
)

# Reference branches 2 and 3 ship bypassed so the graph runs with one image.
# Bypass (mode 4) on a ReferenceLatent passes its conditioning straight
# through, so the chain stays intact with any subset enabled.
BYPASS = 4


def build_multi_edit():
    """Instruction editing with up to three reference images.

    Same weights as text-to-image — FLUX.2 conditions on images by attaching
    them as reference latents, so 'edit' is a wiring pattern, not a separate
    checkpoint. The latent being denoised is empty; the references carry the
    content, and the prompt says what to do with them.
    """
    g = Graph()
    unet, clip, vae = loaders(g)
    lora = power_lora(g, unet, clip, pos=(430, 40))

    text = g.add("CLIPTextEncode", (880, 40), (420, 180),
                 widgets=[MULTI_EDIT_PROMPT],
                 inputs=[("clip", "CLIP")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="Editing instruction — refer to 'image 1', 'image 2'...")

    # One branch per reference image, chained conditioning -> conditioning.
    upstream, slot = text, 0
    first_scaled = None
    for i in range(3):
        y = 320 + i * 250
        mode = 0 if i == 0 else BYPASS
        suffix = "" if i == 0 else "  (bypassed — Ctrl+B to enable)"
        load = g.add("LoadImage", (40, y), (320, 300),
                     widgets=["example.png", "image"],
                     outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
                     mode=mode,
                     title="Image %d%s" % (i + 1, suffix))
        scale = g.add("ImageScaleToTotalPixels", (430, y), (320, 82),
                      # upscale_method, megapixels, resolution_steps
                      widgets=["lanczos", 1.0, 1],
                      inputs=[("image", "IMAGE")],
                      outputs=[("IMAGE", "IMAGE")],
                      mode=mode)
        encode = g.add("VAEEncode", (430, y + 120), (300, 46),
                       inputs=[("pixels", "IMAGE"), ("vae", "VAE")],
                       outputs=[("LATENT", "LATENT")],
                       mode=mode)
        ref = g.add("ReferenceLatent", (880, y), (300, 58),
                    inputs=[("conditioning", "CONDITIONING"), ("latent", "LATENT")],
                    outputs=[("CONDITIONING", "CONDITIONING")],
                    mode=mode,
                    title="Reference %d" % (i + 1))

        g.connect(load, 0, scale, 0)
        g.connect(scale, 0, encode, 0)
        g.connect(vae, 0, encode, 1)
        g.connect(upstream, slot, ref, 0)
        g.connect(encode, 0, ref, 1)
        upstream, slot = ref, 0
        if i == 0:
            first_scaled = scale

    guidance = g.add("FluxGuidance", (1360, 40), (300, 58),
                     widgets=[GUIDANCE],
                     inputs=[("conditioning", "CONDITIONING")],
                     outputs=[("CONDITIONING", "CONDITIONING")])
    zero = g.add("ConditioningZeroOut", (1360, 140), (300, 46),
                 inputs=[("conditioning", "CONDITIONING")],
                 outputs=[("CONDITIONING", "CONDITIONING")],
                 title="Negative (unused at cfg 1.0)")
    # Match this to your source's aspect ratio — the output is generated at
    # this size, not inherited from the reference images.
    latent = g.add("EmptyFlux2LatentImage", (1360, 220), (300, 106),
                   widgets=[1024, 1024, 1],
                   outputs=[("LATENT", "LATENT")],
                   title="Output size")
    sampler = g.add("KSampler", (1360, 370), (340, 262),
                    widgets=[0, "randomize", STEPS, CFG, "euler", "simple", 1.0],
                    inputs=[("model", "MODEL"), ("positive", "CONDITIONING"),
                            ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
                    outputs=[("LATENT", "LATENT")])
    decode = g.add("VAEDecode", (1760, 40), (260, 50),
                   inputs=[("samples", "LATENT"), ("vae", "VAE")],
                   outputs=[("IMAGE", "IMAGE")])
    save = g.add("SaveImage", (1760, 150), (420, 440),
                 widgets=["flux2-klein/edit"],
                 inputs=[("images", "IMAGE")])
    compare = g.add("Image Comparer (rgthree)", (2220, 150), (420, 440),
                    widgets=["list"],
                    inputs=[("image_a", "IMAGE"), ("image_b", "IMAGE")],
                    title="Image 1 vs result")

    g.connect(lora, 1, text, 0)
    g.connect(upstream, slot, guidance, 0)
    g.connect(text, 0, zero, 0)
    g.connect(lora, 0, sampler, 0)
    g.connect(guidance, 0, sampler, 1)
    g.connect(zero, 0, sampler, 2)
    g.connect(latent, 0, sampler, 3)
    g.connect(sampler, 0, decode, 0)
    g.connect(vae, 0, decode, 1)
    g.connect(decode, 0, save, 0)
    g.connect(first_scaled, 0, compare, 0)
    g.connect(decode, 0, compare, 1)
    return g


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "workflows")
    os.makedirs(out_dir, exist_ok=True)

    targets = [
        ("flux2_klein_t2i.json", build_t2i),
        ("flux2_klein_inpaint.json", build_inpaint),
        ("flux2_klein_multi_edit.json", build_multi_edit),
    ]

    ok = True
    built = []
    for name, builder in targets:
        graph = builder().build()
        if not validate(graph, name):
            ok = False
            continue
        built.append((name, graph))

    if not ok:
        return 1

    for name, graph in built:
        path = os.path.join(out_dir, name)
        with open(path, "w") as fh:
            json.dump(graph, fh, indent=2)
            fh.write("\n")
        print("wrote %s" % os.path.relpath(path, root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
