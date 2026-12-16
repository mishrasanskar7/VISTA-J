# VISTA-J Trained Weights

This folder is intentionally empty in the Git repository.

The 4 trained weight files (~52 MB each) are too large for git and are distributed via **GitHub Releases** instead.

Download manually from:
https://github.com/mishrasankar7/VISTA-J/releases/tag/weights-v1

## Expected Files

| File | Size | Description |
|------|------|-------------|
| `vista_j_stage1_visdrone.pt` | ~52 MB | Stage 1: YOLOv8m on VisDrone |
| `vista_j_stage2_jatayu.pt` | ~52 MB | Stage 2: YOLOv8m on JATAYU |
| `vista_j_stage3_ijd_best.pt` | ~52 MB | Stage 3: Best IJD fine-tuned weights |
| `vista_j_stage3_ijd_last.pt` | ~52 MB | Stage 3: Last epoch IJD weights |

**Total:** ~208 MB

## Usage

Place downloaded `.pt` files in this `weights/` folder, then run:

```bash
python scripts/infer_video.py --weights weights/vista_j_stage3_ijd_best.pt --source demo.mp4
```
