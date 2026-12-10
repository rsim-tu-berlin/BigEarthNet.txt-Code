import json
import re
import os
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import numpy as np
from pathlib import Path
import yaml
import sys

BENCH = Path(__file__).resolve().parents[1]  # Bench/ (config.yaml, ben_txt_datamodule.py)
sys.path.insert(0, str(BENCH))
from ben_txt_datamodule import BENTxTDataset

# Load the lmdb path and BigEarthNet.txt.parquet path from the config
with open(BENCH / "config.yaml", "r") as f:
    config = yaml.safe_load(f)
LMDB_PATH = Path(config['paths']['lmdb_path'])
BEN_TXT_PATH = Path(config['paths']['metadata_path'])

# -------------------------
# Utility helpers
# -------------------------

def safe_div(a, b):
    return a / b if b > 0 else 0.0


def extract_answer(response):
    response = response.strip().upper()

    if response and response[0] in ['A', 'B', 'C', 'D']:
        return response[0].lower()

    for option in ['A', 'B', 'C', 'D']:
        if f'答案是{option}' in response or f'答案为{option}' in response:
            return option.lower()
        if f'选{option}' in response or f'选择{option}' in response:
            return option.lower()
        if f'ANSWER IS {option}' in response or f'ANSWER: {option}' in response:
            return option.lower()
        if f'THE ANSWER IS {option}' in response:
            return option.lower()
        if f'OPTION {option}' in response:
            return option.lower()

    return '-'

def mask_to_bbox(mask):
    """[x1, y1, x2, y2] around all True pixels, or None if the mask is empty."""
    mask = np.asarray(mask).squeeze()
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 'Empty mask'
    return [int(xs.min())/w, int(ys.min())/h, (int(xs.max()) + 1)/w, (int(ys.max()) + 1)/h] # normalized to [0, 1] relative to the image size

# -------------------------
# Main inference
# -------------------------

def run_earthmind_inference(
    model_path,
    output_json_path,
    lmdb_file=LMDB_PATH,
    metadata_file=BEN_TXT_PATH,
    device="cuda:0",
):
    print("Loading EarthMind model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    results = []

    print("Loading dataset...")
    ds = BENTxTDataset(
        lmdb_file=lmdb_file,
        metadata_file=metadata_file,
        bands=["B04", "B03", "B02"],
        types=["mcq", "binary"],
        splits=["bench"],
    )

    print(f"Dataset size: {len(ds)}")
    print("Starting inference...")

    pbar = tqdm(ds, desc="Evaluating", dynamic_ncols=True)

    for sample in pbar:
        # -------------------------
        # Prepare image: convert raw bands to RGB PIL Image
        # -------------------------
        image = sample['image_input']  # [3, H, W] float tensor
        image = (image / 2000) * 255
        image = image.clamp(0, 255).to(torch.uint8)
        # Convert [C, H, W] -> [H, W, C] -> PIL Image
        image_pil = Image.fromarray(
            image.permute(1, 2, 0).cpu().numpy(), mode='RGB'
        )

        # -------------------------
        # Build prompt
        # -------------------------
        formatted_question = sample['text_input']

        # Prepend area info for tasks that require land cover area analysis
        area_prefix = ""
        if (sample['type'] in ('binary', 'mcq') and sample.get('category') == 'area') \
                or sample['type'] == 'captioning':
            area_prefix = "The whole image area is 1440000 square meters. "

        if sample['type'] == 'binary':
            formatted_question += ' Answer with a single word: "yes" or "no".'
        elif sample['type'] == 'mcq':
            formatted_question += ' Answer with exactly one of a, b, c, d.'
        elif sample['type'] == 'bounding box':
            formatted_question += ' Output a segmentation mask instead.'
            formatted_question = formatted_question.replace("<ref>", "").replace("</ref>", "")
            formatted_question = formatted_question.replace("<point>", "").replace("</point>", "")

        formatted_question = area_prefix + formatted_question
        text_prompt = f"<image>{formatted_question}"

        # -------------------------
        # Run model inference
        # -------------------------
        result = model.predict_forward(
            image=image_pil,
            text=text_prompt,
            tokenizer=tokenizer,
        )
        output_text = result.get('prediction', '').strip()
        
        if sample['type'] == 'bounding box':
            if len(result.get("prediction_masks", [])) == 0:
                pred = 'Empty mask'
            else:
                pred = mask_to_bbox(result.get("prediction_masks")[0])
        elif sample['type'] == 'mcq':
            pred = extract_answer(output_text)
        elif sample['type'] == 'binary':
            if output_text.lower().startswith('yes'):
                pred = 'yes'
            elif output_text.lower().startswith('no'):
                pred = 'no'
            else:
                pred = '-'
        else:
            predicted_answer = output_text

        results.append({
            "ID": int(sample['ID']),
            "patch_id": sample['patch_id'],
            "type": str(sample['type']),
            "category": str(sample['category']),
            "country": str(sample['country']),
            "season": str(sample['season']),
            "climate_zone": str(sample['climate_zone']),
            "latitude": float(sample['latitude']),
            "longitude": float(sample['longitude']),
            "question": formatted_question,
            "response": output_text,
            "predicted_answer": pred,
            "gt_answer": sample['reference_output']
        })

        torch.cuda.empty_cache()

    model_name = os.path.basename(model_path.rstrip("/"))

    output_data = {
        "model": model_name,
        "results": results,
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print("\nInference completed")

    return output_data


# -------------------------
# CLI
# -------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EarthMind Benchmark Inference")
    parser.add_argument("--model-path", type=str, default="/scratch/htc/yshu/EarthMind-4B")
    parser.add_argument("--output-json", type=str, default="earthmind_results.json")
    parser.add_argument("--lmdb-file", type=str,
                        default="/scratch/htc/lhackel/data/BigEarthNet-V2/BENv2.lmdb")
    parser.add_argument("--metadata-file", type=str,
                        default="/scratch/htc/madler/bigearthnet_txt_full.parquet")
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    run_earthmind_inference(
        model_path=args.model_path,
        output_json_path=args.output_json,
        lmdb_file=args.lmdb_file,
        metadata_file=args.metadata_file,
        device=args.device,
    )