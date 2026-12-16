# oclv_lib

Object-centric learning with velocity extraction (Slot Attention / MONet + velocity extractor).

## Training (multi-GPU DDP)
```bash
accelerate launch --num_processes=4 --multi_gpu train_object_discovery_accelerate.py model=sa-v dataset=sprites curr_dir=$RUN_DIR
```

- `model`: `sa-v`, `sa-v_clevr`, `mon-v`, `mon-v_clevr` (`config/model/`)
- `dataset`: `sprites`, `clevr`, `clevr_size64` (`config/dataset/`)
- `batch_size` is the global batch; it is split across processes.
- If the dataset is not in `velocity_extraction/data/<dataset name>/`, it is generated there on the first run.
- `$RUN_DIR` is the run directory under `outputs/runs/`; it is created on the first run, and an existing run is resumed.

## Training (single GPU)
```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch --num_processes=1 --main_process_port=19500 train_object_discovery_accelerate.py model=sa-v dataset=sprites curr_dir=$RUN_DIR
```
