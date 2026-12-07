# Scaling Laws for Language Model Cache Compression

Code and paired scalar measurements for allocating cache positions and precision under a byte budget.

## Setup

Use Python 3.11+, NumPy and SciPy for analysis. Model evaluation uses PyTorch with CUDA and Transformers 5.

```sh
pip install -r requirements.txt
python analysis/replay.py
```

`data/loss_measurements.csv` contains document-level NLL, KL, encoded bytes and source-row identities. `data/measurements.json` identifies checkpoints and context lengths. `data/frozen_fits.json` contains the fixed loss coefficients and holdout fits. `data/frozen32b.json` contains the original 32B forecasts and measured outcomes.

## Model measurements

Place model files and the LongBench JSONL release on the experiment machine. Set `MODEL` to the checkpoint and `DATA` to its data directory.

```sh
export PYTHONPATH="$PWD:$PWD/experiments"
python experiments/chinchilla_kv_v2_eval.py --model "$MODEL" \
  --data-dir "$DATA" --out runs/loss --ctx-len 8192 --docs-per-domain 6
```

Shared-document Qasper sessions use:

```sh
python experiments/shared_document_eval.py --model "$MODEL" --data "$DATA" \
  --task qasper --out runs/shared_qasper
```

The primary grid uses SnapKV selection and grouped KIVI-style quantization. Stored selectors also include recent positions and final-query attention. Positions count the retained prompt cache. Encoded bytes include quantization metadata; attention uses reconstructed BF16 values. Phi-3.5 measurements remain identified separately from the primary fits.

`analysis/scaling.py` implements the excess-loss fit and prediction. The replay command reports both response metrics and the frozen 32B forecast errors. The `experiments/` directory also retains the session and question-answering evaluation drivers; `results/` retains their compact published summaries.

## Conversation memory and GPU measurements

`data/downstream.json` contains the recorded LongMemEval, recurrent-retrieval and GPU decoding summaries. LongMemEval uses first-line token F1 and answer-substring matching. Hardware timings use synthetic BF16 KV tensors. Run measurements on a CUDA machine:

```sh
python experiments/longmemeval_budget_eval.py --model "$MODEL" \
  --lme-file "$LME" --count 32 --max-length 32768 --max-new 32 --out runs/memory
python experiments/recurrent_paradigm_eval.py --model "$RECURRENT_MODEL" \
  --start 21000 --count 16 --length 8192 --records 16 --horizon 128 \
  --max-new 12 --out runs/recurrent
python experiments/hw_tpot_benchmark.py --models "$MODEL" \
  --ctx-len 8192 --decode-steps 32 --memory-fraction 0.94 --out runs/hardware
```

## Extended loss measurements

`data/extended_surfaces.json` contains the 25 Qwen, Llama and Mistral-Nemo loss grids, including code contexts and 48K prompts. `data/extended_fits.json` contains their individual KL fits, the six-scale complete-loss fit, length-variable comparisons and retrospective scale holdouts. `analysis/extended_scaling.py` implements the original fitting functions. Each row retains its document count and context length.

## Frozen 32B compression forecast

`data/forecast_components.json` separates uncompressed loss, compression penalty, position loss and quantization increments. Each predicted penalty subtracts the forecast’s own Full BF16 value. `analysis/forecast.py` reports these errors from the stored predictions and contains the original smaller-model fitting procedures. The replay command also reports the component errors and budget choices at the 50 measured byte charges. The scalar file records which documents are shared across the training and test checkpoints.

The forecast comparison includes copying the nearest measured 14B loss curve at each retained width and precision. The hybrid baseline combines the coupled Full forecast with that copied compression penalty. Complete NLL and compression penalties are reported separately.

## Matched scale comparisons

`data/matched_scale_controls.json` reports six checkpoint holdouts using a shared exponent grid and solver. Run the comparison on the experiment machine:

```sh
python analysis/matched_scale_controls.py --input data/extended_surfaces.json \
  --protocol data/matched_scale_protocol.json --out runs/matched_scale
```

The variants separate cache-width dependence from the model-size dependence of quantization. The comparison includes nearest-checkpoint and hybrid transfer.

## New document collections

`data/new_documents/` contains sixteen distinct source identities, the fixed prediction curves, and paired scalar measurements at Qwen-0.5B, Qwen-3B and Llama-1B. The native-forward records include FP32 arithmetic checks and the BF16 comparisons. Run a model measurement with its matching manifest:

```sh
export PYTHONPATH="$PWD:$PWD/experiments:$PWD/analysis"
python experiments/new_document_eval.py --role q3b --model "$MODEL" \
  --data-dir "$DATA" --documents data/new_documents/gpu_inputs/documents_q3b.json \
  --predictions data/new_documents/gpu_inputs/frozen_predictions.json --out runs/newdocs/q3b
python analysis/corpus_transfer.py --root data/new_documents
```

The collection analysis calibrates three coefficients on 0.5B measurements and evaluates 3B with fixed exponents. Its primary source split uses separate calibration and test passages. `results/corpus_transfer.json` and `results/new_document_forecasts.json` contain the reported comparisons.

`data/paired_precision_controls.json` records the full-position precision comparisons and paired intervals. Compare the unchanged forecasts on the same eight test sources used for collection calibration:

```sh
python analysis/frozen_source_control.py --root data/new_documents --out runs/frozen_source_control.json
```

The saved comparison is `results/frozen_source_control.json`.

## Paired 14B and 32B passages

`data/large_checkpoints/` contains the paired scalar measurements and fixed comparison curves. The primary comparison uses 24 distinct texts absent from the original calibration sources. The report also includes all 26 distinct texts and the original 28 dataset rows. Run the source checks and paired analysis on the experiment machine:

```sh
python analysis/large_checkpoint_transfer.py --root data/large_checkpoints \
  --data-dir "$DATA" --tokenizer "$MODEL14" --out runs/large_checkpoint_transfer.json
```

`results/large_checkpoint_transfer.json` contains component errors, paired source intervals and budget choices. `experiments/large_checkpoint_eval.py` repeats the original measured grid with `--role`, `--model`, `--data-dir`, `--documents`, `--predictions` and `--out`; add the repository and `experiments` to `PYTHONPATH`. The manifest fixes the selected rows.

## Combining context and precision forecasts

`analysis/component_transfer.py` combines measured 14B BF16 context costs with the frozen 32B precision increments. `results/component_transfer.json` retains the retrospective comparisons, all three source populations and paired text intervals. Run on the analysis machine:

```sh
python analysis/component_transfer.py --root data/large_checkpoints \
  --reference-analysis analysis/large_checkpoint_transfer.py \
  --reference-report results/large_checkpoint_transfer.json \
  --out runs/component_transfer.json
PYTHONPATH=analysis python -m unittest discover -s tests -p 'test_component_transfer.py'
```
