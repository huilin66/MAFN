# MAFN

This repository provides the PaddlePaddle/PaddleSeg implementation of the
Modality-Aware Fusion Network (MAFN). The public configuration names use
`MAFN` for the complete model and `MSCM` for the fusion-module configuration;
the internal model registry names are kept unchanged for compatibility.

## Repository Layout

```text
PaddleCD/                 PaddleSeg-based training, validation, prediction code
PaddleCD/c2seg_config/    Experiment configs for MAFN, MSCM, and baselines
tools/                    Analysis, visualization, split, and post-processing scripts
pic/                      Repository-level architecture image
docs/                     Reproducibility notes
upload/                   Release-ready model weights and train/validation logs
```

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/huilin66/MAFN.git
cd MAFN
pip install -r PaddleCD/requirements.txt
```

Install a PaddlePaddle GPU build that matches your CUDA environment. The experiments used an RTX 6000 GPU with CUDA 12.6.

For quick checks, verify that PaddlePaddle can be imported:

```bash
python -c "import paddle; print(paddle.__version__); print(paddle.device.get_device())"
```

## Data Preparation

The experiments use C2Seg-BW from the 2023 IEEE WHISPERS Cross-City Semantic Segmentation Challenge. The dataset is not redistributed in this repository.

Create a local `.env` file in the repository root and define the dataset root:

```bash
C2SEG_BW_ROOT=/path/to/C2Seg_BW/train
```

`PaddleCD/c2seg_config/C2Seg_BW.yml` reads this variable:

```yaml
train_dataset:
  dataset_root: ${C2SEG_BW_ROOT}\train
  train_path: ${C2SEG_BW_ROOT}\train.txt
val_dataset:
  dataset_root: ${C2SEG_BW_ROOT}\train
  val_path: ${C2SEG_BW_ROOT}\val.txt
```

The `.env` file is ignored by git so private dataset paths are not published.

## Geographic-Leakage Experiment (City-Level Split)

The default random patch split can place patches from the same full scene in
both train and validation. To evaluate geographic generalization, build a
city-disjoint split:

```bash
python tools/build_city_split_dataset.py --split train_B_val_W
```

`train_B_val_W` trains on the Beijing full scene and validates on Wuhan;
`--split train_W_val_B` reverses the direction. The generated data uses the
same `msisar/hsi/lbl` layout and `train.txt`/`val.txt` files as the standard
BW configuration. Set the generated split root in `.env`:

```text
C2SEG_CITY_ROOT=/path/to/city_split
C2SEG_BW_CITY_ROOT=/path/to/city_split/C2SEG_TRAIN_B_VAL_W
C2SEG_BW_CITY_WB_ROOT=/path/to/city_split/C2SEG_TRAIN_W_VAL_B
```

Then run the forward or reverse city experiment:

```bash
bash scripts/exp01_city_all_models.sh
bash scripts/exp10_city_all_models.sh
```

For a single MAFN run on the forward split:

```bash
python PaddleCD/train.py \
  --config PaddleCD/c2seg_config/cxup_4b_BW_MAFN_city.yml \
  --save_dir output/cxup_4b_BW_MAFN_city_train_B_val_W \
  --do_eval
```

## Supplementary Datasets

Configuration files for the supplementary benchmarks are included:

- MDAS: `PaddleCD/c2seg_config/MDAS.yml`, with model-specific files such as
  `MAFN_MDAS.yml`, `segformer_MDAS.yml`, and `upernet_MDAS.yml`.
- WHU-H2SR-MT: `PaddleCD/c2seg_config/H2SR.yml`, with model-specific files such
  as `MAFN_H2SR.yml`, `segformer_H2SR.yml`, and `upernet_H2SR.yml`.

Use `bash exp_mdas.sh` or `bash exp_h2sr.sh` to launch the corresponding
experiments; add `--dry-run` to inspect all commands without starting training.

## Training

Run training from the repository root:

```bash
python PaddleCD/train.py \
  --config PaddleCD/c2seg_config/cxup_4b_BW_MAFN.yml \
  --save_dir output/cxup_4b_BW_MAFN \
  --do_eval
```

You can also run the notebook workflow in `main.ipynb`; `aug.ipynb` provides additional examples for model/config path setup.

## Validation

Run validation with a trained checkpoint:

```bash
python PaddleCD/val.py \
  --config PaddleCD/c2seg_config/cxup_4b_BW_MAFN.yml \
  --model_path output/cxup_4b_BW_MAFN/best_model/model.pdparams \
  --batch_size 1
```

For notebook-style validation, refer to the command patterns in `aug.ipynb` and use the same config and checkpoint arguments shown above.

Additional analysis scripts for CAM, t-SNE, per-image mIoU, and summary tables are in `tools/`. See `docs/REPRODUCIBILITY.md` for more details.

## Released Models and Logs

The `upload/` directory is organized by model. Each model folder contains:

```text
model.pdparams    Best validation checkpoint
train.log         Training log
val.log           Validation log
```

Download links:

- Baidu Netdisk: https://pan.baidu.com/s/17bEaPhn7ICAIUG4jpm155A?pwd=a5g6, extraction code: `a5g6`
- Google Drive: https://drive.google.com/drive/folders/1PZLc_urcnLuYBfxbmJhZkUeadLpmFYAc?usp=sharing

When distributing through Google Drive or Baidu Netdisk, keep this per-model folder structure so weights and logs stay paired.


## Acknowledgement

Thanks to PaddleSeg for providing the segmentation framework used in this codebase.

## License

Apache License 2.0.
