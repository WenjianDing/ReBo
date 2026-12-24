# ReBo: Exploring Union and Intersection of Visual Regions for Generating Questions, Answers, and Distractors

This repository contains the code for **ReBo**, published at EMNLP 2024:

> [Exploring Union and Intersection of Visual Regions for Generating Questions, Answers, and Distractors](https://aclanthology.org/2024.emnlp-main.88/)

ReBo uses BLIP-2/InstructBLIP with FLAN-T5-XL to jointly generate questions, answers, and distractors (QADs), while encouraging coverage of diverse image regions. The released configuration uses `blip2_vqadg_t5_instruct_detection2.py`, `modeling_t5_detection2.py`, registry name `new_iou_blip2_vqadg_t5_instruct_det`, and spatial targets from `scores2.pkl`.

## Setup and data preparation

The original experiments used Python 3.8 and CUDA. Create the environment, then run `pip install -r requirements.txt` and `pip install -e .`.

Download Visual7W telling QA/grounding annotations and images, plus A-OKVQA annotations and corresponding COCO images. Some research scripts retain absolute paths; update them for the current machine. The standard LAVIS root `train.py` and `evaluate.py` entrypoints are also required.

- Run `new_dataset/select_over_2.py` for train/val/test to keep grounded images with at least two QADs.
- Run `new_dataset/generate_slice_for_v7w.py` (`transform_train_2`/`transform_test_2`) to create the slice files.
- Run `new_dataset/generate_scores_for_v7w_slice.py` to create the 4/27 ordered-combination `scores2.pkl`, then place it at the path expected by the model.
- Split train and test round-robin with `subset_k = full_data[k::10]`, for `k=0,...,9`.

## ReBo training and QAD evaluation

Configuration chain: `train_vqadg_instruct_v7w_slice_det.sh` → `vqadg_instruct_v7w_ft_slice_det.yaml` → `new_iou_blip2_vqadg_t5_instruct_det` → `blip2_vqadg_t5_instruct_detection2.py`.

For each `k`, expose training subset `k` at the fixed annotation path, provide `scores2.pkl`, use a separate output directory, and run `run_scripts/blip2/train/train_vqadg_instruct_v7w_slice_det.sh`. Then point evaluation to checkpoint/test subset `k` and run `run_scripts/blip2/eval/eval_vqadg_instruct_v7w_slice_det.sh`.

Use `evaluation/qad/` and `evaluation/separate_qad/` to score `val_vqadg_result.json`. Train model `k` on subset `k` and evaluate it on test subset `k`; report mean and standard deviation over ten runs without ensemble.

## Generating augmentation data

Use `evaluation/qa/v7w/generate_more_data/` to repeatedly generate QADs on Visual7W validation images, then merge, deduplicate, filter, and save the selected samples as `downloads/datasets/ours/generated_qa_data.json`. The paper uses 300 iterations (about 500k QADs); current `random.choices` question-type sampling is with replacement. Threshold-sweep outputs should remain separate.

## VQA training and A-OKVQA evaluation

A-OKVQA is not used for training. For **Raw + ReBo**, `vg_vqa` must load raw Visual7W QA (`v7w_vqa_val.json`) and `v7w_vqa` must load ReBo QA (`generated_qa_data.json`); otherwise the generated set may be loaded twice. Train with `run_scripts/blip2/train/train_vqa_instruct_aokvqa_ours.sh`, then point the model config to the checkpoint and run `run_scripts/blip2/eval/eval_aokvqa_instruct.sh`.

## License and acknowledgements

This repository retains the upstream LAVIS notices; external datasets and models follow their own licenses.

## Citation

If you find our paper useful for your research or applications, please cite it using the following BibTeX entry.

```bibtex
@inproceedings{ding2024exploring,
  title={Exploring Union and Intersection of Visual Regions for Generating Questions, Answers, and Distractors},
  author={Ding, Wenjian and Zhang, Yao and Wang, Jun and Jatowt, Adam and Yang, Zhenglu},
  booktitle={Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  pages={1479--1489},
  year={2024}
}
```
