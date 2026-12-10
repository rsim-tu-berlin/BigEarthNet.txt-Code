import argparse
import contextlib
import glob
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import yaml
import torch.nn.functional as F

BENCH = Path(__file__).resolve().parents[1]  # Bench/ (config.yaml, ben_txt_datamodule.py)
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "EarthMind"))  # bench_earthmind.py

from ben_txt_datamodule import BENTxTDataset  # noqa: E402
from bench_earthmind import extract_answer  # noqa: E402  (official MCQ letter extraction)

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open(BENCH / "config.yaml", "r") as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config['paths']['lmdb_path'])
BEN_TXT_PATH = Path(config['paths']['metadata_path'])

S1_BANDS = ["VV", "VH"]
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
BANDS = S1_BANDS + S2_BANDS
S2_GROUPS = [("B04", "B03", "B02"), ("B05", "B06", "B07"), ("B8A", "B11", "B12"), ("B01", "B09", "B09")]
S2_GROUPS_12 = [("B04", "B03", "B02"), ("B05", "B06", "B07"), ("B8A", "B11", "B12"), ("B01", "B09", "B08")]


def stretch_to_uint8(a):
    """2-98 percentile stretch."""
    a = a.astype(np.float32)
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros_like(a, dtype=np.uint8)
    p2, p98 = np.percentile(v, 2), np.percentile(v, 98)
    if p98 - p2 < 1e-6:
        return np.zeros_like(a, dtype=np.uint8)
    a = np.clip((a - p2) / (p98 - p2), 0, 1)
    return (a * 255.0).astype(np.uint8)


def to_pil(channels):
    return Image.merge("RGB", [Image.fromarray(stretch_to_uint8(c), mode="L") for c in channels])


def minmax_to_uint8(a):
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a, dtype=np.uint8) if hi - lo < 1e-6 else ((a - lo) / (hi - lo) * 255).astype(np.uint8)


def build_inputs(x, mode="groups"):
    """Images for each mode, see the module docstring."""
    d = {b: x[i].numpy() for i, b in enumerate(BANDS)}
    if mode == "groups":
        s1 = to_pil([d["VV"], d["VH"], d["VV"] - d["VH"]])
        s2 = [to_pil([d[b] for b in g]) for g in S2_GROUPS]
        return s1, s2
    vh = np.where(np.abs(d["VH"]) < 1e-6, 1e-6, d["VH"])
    s1 = Image.merge("RGB", [Image.fromarray(minmax_to_uint8(c), mode="L") for c in (d["VV"], d["VH"], d["VV"] / vh)])
    if mode in ("block", "video"):
        # all 12 S2 bands: RGB + the remaining 9 bands as 3 pseudo-RGB images (EarthMind's MS grouping with B08 in
        # place of the duplicated B09), 2-98 percentile stretch, then S1 -> 5 images
        s2 = [to_pil([d[b] for b in g]) for g in S2_GROUPS_12]
        return s1, s2
    rgb = np.stack([d["B04"], d["B03"], d["B02"]], axis=-1)
    s2 = Image.fromarray(np.clip(rgb / 2000.0 * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return s1, s2

def decode_masks(model, gen_out, seg_image):
    """[SEG] tokens -> binary masks at the size of seg_image, as in the model's predict_forward."""
    mod = sys.modules[type(model).__module__]
    hidden = torch.cat([step[-1][0] for step in gen_out.hidden_states], dim=0)  # last layer, all generated tokens
    seg_states = mod.get_seg_hidden_states(hidden, gen_out.sequences[0][:-1], seg_id=model.seg_token_idx)
    if len(seg_states) == 0:
        return []
    seg_states = model.text_hidden_fcs(seg_states)

    w, h = seg_image.size
    g = model.extra_image_processor.apply_image(np.array(seg_image))  # DirectResize to 1024x1024
    g = torch.from_numpy(g).permute(2, 0, 1).contiguous().to(model.torch_dtype)
    g_pixel_values = torch.stack([model.grounding_encoder.preprocess_image(g)]).to(model.torch_dtype)
    sam_states = model.grounding_encoder.get_sam2_embeddings(g_pixel_values)

    masks = []
    for s in seg_states:
        pred = model.grounding_encoder.language_embd_inference(sam_states, [s.unsqueeze(0)])
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
        masks.append((pred[:, 0].sigmoid() > 0.5).cpu().numpy()[0])  # (h, w) bool
    return masks


def predict_block(model, images, text, tokenizer, seg_image=None):
    """predict_forward (single-image branch) of the released remote code, but with several images as tiles of one
    visual block <img>...</img>: the multispectral input format EarthMind was trained with (MS_LLaVADataset)."""
    if not model.init_prediction_config:
        model.preparing_for_generation(tokenizer=tokenizer)
    dynamic_preprocess = sys.modules[type(model).__module__].dynamic_preprocess
    tiles = []
    for im in images:
        sub = dynamic_preprocess(im, model.min_dynamic_patch, model.max_dynamic_patch, model.image_size,
                                 model.use_thumbnail)
        if isinstance(sub, tuple):  # the Oct-2025 code returns (tiles, grid)
            sub = sub[0]
        tiles += [model.transformer(t) for t in sub]
    pixel_values = torch.stack(tiles).to(model.torch_dtype)
    image_token_str = (f"{model.IMG_START_TOKEN}{model.IMG_CONTEXT_TOKEN * (pixel_values.shape[0] * model.patch_token)}"
                       f"{model.IMG_END_TOKEN}")
    input_text = model.template["INSTRUCTION"].format(input=text.replace("<image>", image_token_str), round=1,
                                                      bot_name=model.bot_name)
    ids = torch.tensor(model.tokenizer.encode(input_text)).cuda().unsqueeze(0)
    out = model.generate(pixel_values=pixel_values, input_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool),
                         position_ids=None, past_key_values=None, labels=None, prompt_masks=None, vp_overall_mask=None,
                         generation_config=model.gen_config, streamer=None, bos_token_id=model.tokenizer.bos_token_id,
                         stopping_criteria=model.stop_criteria, output_hidden_states=True, return_dict_in_generate=True)

    prediction = model.tokenizer.decode(out.sequences[0], skip_special_tokens=False).strip()
    masks = decode_masks(model, out, seg_image) if seg_image is not None else []
    return {"prediction": prediction, "prediction_masks": masks}


def mask_to_bbox(mask):
    """[x1, y1, x2, y2] around all True pixels, or 'Empty mask' if the mask is empty."""
    mask = np.asarray(mask).squeeze()
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 'Empty mask'
    return [int(xs.min())/w, int(ys.min())/h, (int(xs.max()) + 1)/w, (int(ys.max()) + 1)/h] # normalized to [0, 1] relative to the image size

def build_prompt(sample):
    """Identical to the official script."""
    formatted_question = sample["text_input"]
    area_prefix = ""
    if (sample["type"] in ("binary", "mcq") and sample.get("category") == "area") \
            or sample["type"] == "captioning":
        area_prefix = "The whole image area is 1440000 square meters. "
    if sample["type"] == "binary":
        formatted_question += ' Answer with a single word: "yes" or "no".'
    elif sample["type"] == "mcq":
        formatted_question += " Answer with exactly one of a, b, c, d."
    elif sample["type"] == "bounding box":
        formatted_question += " Output a segmentation mask instead."
        formatted_question = formatted_question.replace("<ref>", "").replace("</ref>", "")
        formatted_question = formatted_question.replace("<point>", "").replace("</point>", "")
    formatted_question = area_prefix + formatted_question
    return formatted_question, f"<image>{formatted_question}"


def predicted(sample, output_text):
    """Same fields as the official script (the official eval scripts re-derive answers from `response`)."""
    if sample["type"] == "mcq":
        pred = extract_answer(output_text)
        return pred, pred == sample["reference_output"]
    if sample["type"] == "binary":
        t = output_text.lower()
        pred = "yes" if t.startswith("yes") else "no" if t.startswith("no") else "-"
        return pred, pred == sample["reference_output"].lower()
    return output_text, False


def patch_qwen2_flash_attention():
    """EarthMind4B_multi.generate_multi() runs an extra, analysis-only forward pass with
    output_attentions=True after generation (its attentions are discarded by predict_forward_multi).
    transformers 4.42.3 Qwen2FlashAttention2.forward then raises UnboundLocalError ('attn_weights'), because
    flash attention cannot return weights. Return None weights instead; generation itself is untouched."""
    from transformers.models.qwen2 import modeling_qwen2 as mq

    orig = mq.Qwen2FlashAttention2.forward

    def forward(self, *args, **kwargs):
        if len(args) >= 5:  # (hidden_states, attention_mask, position_ids, past_key_value, output_attentions, ...)
            args = args[:4] + (False,) + args[5:]
        else:
            kwargs["output_attentions"] = False
        out, _, past = orig(self, *args, **kwargs)
        return out, None, past

    mq.Qwen2FlashAttention2.forward = forward


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    patch_qwen2_flash_attention()
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype="auto", device_map="cuda:0",
                                                 trust_remote_code=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    ds = BENTxTDataset(lmdb_file=LMDB_PATH, metadata_file=BEN_TXT_PATH, bands=BANDS,
                       types=args.types.split(',') if args.types is not None else None,
                       splits=["bench"])
    idx = list(range(len(ds)))[args.shard::args.num_shards]
    if args.limit:
        idx = idx[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"shard{args.shard}of{args.num_shards}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["ID"] for l in open(out_path)}
    shown = 0
    with open(out_path, "a") as fout:
        for i in tqdm(idx, desc=f"shard {args.shard}", dynamic_ncols=True, mininterval=30):
            sample = ds[i]
            if int(sample["ID"]) in done:
                continue
            s1, s2 = build_inputs(sample["image_input"], args.mode)
            question, text_prompt = build_prompt(sample)
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                if args.mode == "block":
                    result = predict_block(model, s2 + [s1], text_prompt, tokenizer, seg_image=s1)
                elif args.mode == "video":
                    result = model.predict_forward(video=s2 + [s1], text=text_prompt, tokenizer=tokenizer)
                else:
                    result = model.predict_forward_multi(image=s1, rgb_image=s2, text=text_prompt, tokenizer=tokenizer)

            output_text = result.get("prediction", "").strip()
            if sample["type"] == "bounding box":
                if len(result.get("prediction_masks", [])) == 0:
                    pred = 'Empty mask'
                else:
                    pred = mask_to_bbox(result.get("prediction_masks")[0])
                ok = ''
            else:
                pred, ok = predicted(sample, output_text)
            rec = {
                "ID": int(sample["ID"]),
                "patch_id": sample["patch_id"],
                "type": str(sample["type"]),
                "category": str(sample["category"]),
                "country": str(sample["country"]),
                "season": str(sample["season"]),
                "climate_zone": str(sample["climate_zone"]),
                "latitude": float(sample["latitude"]),
                "longitude": float(sample["longitude"]),
                "question": question,
                "response": output_text,
                "predicted_answer": pred,
                "gt_answer": sample["reference_output"],
                "counted_as_correct": ok,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if shown < 5 or (sample["type"] == "captioning" and shown < 8):
                print(f"[{sample['type']}/{sample['category']}] Q: {question[:160]}\n  A: {output_text[:300]}\n"
                      f"  GT: {str(sample['reference_output'])[:120]}", flush=True)
                shown += 1
            torch.cuda.empty_cache()


def merge(args):
    rows = []
    for p in sorted(glob.glob(os.path.join(args.out_dir, f"shard*of{args.num_shards}.jsonl"))):
        rows += [json.loads(l) for l in open(p)]
    rows.sort(key=lambda r: r["ID"])
    assert len({r["ID"] for r in rows}) == len(rows), "duplicate IDs across shards"
    out = {"model": os.path.basename(args.model_path.rstrip("/")) if args.model_path else "EarthMind",
           "results": rows}
    with open(os.path.join(args.out_dir, "earthmind_results.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print({t: sum(r["type"] == t for r in rows) for t in ("binary", "mcq", "captioning")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--types", default="binary,mcq,captioning")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", choices=["groups", "rgb", "block", "video"], default="block",
                    help="input construction, see the module docstring")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)