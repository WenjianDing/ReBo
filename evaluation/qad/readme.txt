# QAD Evaluation

## Evaluation Protocol

ReBo (ours) and all baseline models follow the same candidate selection
and evaluation protocol. Only the preprocessing scripts differ to
accommodate model-specific output formats.

For each image and question type, we retain the prediction–reference
pair with the highest BLEU-4 score. All evaluation metrics are then
computed using the same selected pairs. This reference-based selection
strategy is applied uniformly to ReBo and all baselines.

## Evaluation Pipeline

### Step 1: Prediction Preprocessing

Select the appropriate script according to the model's output format:

- Recurrent generation: `step1_recurrent.py`
- Concatenated generation: `step1_concat.py`
- BLIP / BLIP-2: `step1_concat_blip.py`, `step1_concat_blip2.py`
- LLMs: `step1_llm.py`, `step1_llm_recurrent.py`
- Qwen: `step1_qwen.py`, `step1_qwen2.py`

### Step 2: Candidate Selection

Run `step2.py` to select the highest-scoring candidate for each image
and question type based on BLEU-4.

### Step 3: Metric Calculation

Run `step3.py` to compute BLEU, METEOR, ROUGE-L, and CIDEr.

**Note:** Steps 2 and 3 are shared by ReBo and all baseline models
to ensure consistent evaluation.
