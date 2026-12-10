# EarthMind BigEarthNet.txt Benchmarking
Inference of EarthMind on the benchmark split of [BigEarthNet.txt](https://txt.bigearth.net/) for binary VQA, MCQ, captioning, and referring expression detection in two settings:

| Setting | Input | Script |
|---|---|---|
| RGB | Sentinel-2 B04/B03/B02 | `scripts/run_rgb.sh` |
| S1 + S2 | Sentinel-1 VV/VH + the 12 Sentinel-2 bands | `scripts/run_s1s2.sh` |

Both use the weights in [sy1998/EarthMind-BigEarthNet.txt](https://huggingface.co/sy1998/EarthMind-BigEarthNet.txt). Please download the weights locally.

## Set up the Environment

```bash
conda create -n vlm python=3.10
conda activate vlm
conda install pytorch==2.3.1 torchvision==0.18.1 pytorch-cuda=12.1 cuda -c pytorch  -c "nvidia/label/cuda-12.1.0" -c "nvidia/label/cuda-12.1.1"
pip install "setuptools<70" wheel ninja psutil
CUDA_HOME=$CONDA_PREFIX MMCV_WITH_OPS=1 FORCE_CUDA=1 \
  pip install mmcv==2.1.0 --no-build-isolation --no-cache-dir --no-binary mmcv -v
pip install -r requirements.txt

# Download the model weights locally
huggingface-cli download sy1998/EarthMind-BigEarthNet.txt --local-dir path/to/local/dir # Replace with your local directory
```

## Data

The code assumes you have `BENv2.lmdb` and `BigEarthNet.txt.parquet` files both obtainable according to the [huggingface](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt). Please add the respective paths to the `BigEarthNet.txt/Bench/config.yaml`.

## Run the Benchmark

```bash
# RGB setting
export MODEL=path/to/local/dir                                            # Replace with your path to the local weights
# bash scripts/run_rgb.sh <out_dir> <num_gpus> <types>
bash scripts/run_rgb.sh results/rgb_bin_mcq_cap 4 binary,mcq,captioning   # binary, MCQ, and captioning on 4 GPUs
bash scripts/run_rgb.sh results/rgb_bin_mcq 1                             # 1 GPU with default: binary,mcq

# S1 + S2 setting
export MODEL=path/to/local/dir                                            # Replace with your path to the local weights
# bash scripts/run_s1s2.sh <out_dir> <num_gpus> <types>
bash scripts/run_s1s2.sh results/s1s2_ref_exp_det 4 "bounding box"        # Referring expression detection on 4 GPUs
```

Each run writes `<out_dir>/earthmind_results.json` in the format read by the evaluation scripts.
`run_s1s2.sh` resumes an interrupted run (finished samples are skipped).

## Details

- RGB: S2 B04/B03/B02 scaled by x / 2000 · 255.
- S1 + S2: five images, S2 [B04 B03 B02], [B05 B06 B07], [B8A B11 B12], [B01 B09 B08] (2–98 % stretch per
  band) and S1 (VV, VH, VV/VH; min-max per channel).
