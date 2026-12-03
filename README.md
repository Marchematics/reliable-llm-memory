# Memory Requirements for Repeated Language Model Queries

Code and scalar summaries for measuring how cache capacity, relevant facts, task length, and numerical precision affect language model memory.

## Setup

Use Python 3.11+, PyTorch with CUDA, and Transformers 5.

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/experiments"
export MODEL=/path/to/model
export DATA=/path/to/LongBench/data
```

Place downloaded model files and LongBench JSONL files on the GPU machine. LongBench's `dataset2prompt.json` and `dataset2maxlen.json` belong in the parent of `$DATA`.

## Measurements

```bash
# Repeated queries: prepare inputs, then evaluate the same sessions.
python experiments/run.py --model "$MODEL" --out runs/session \
  --start 21000 --count 32 --records 4 --length 8192 --horizon 128 \
  --protocols reset continuous --input-manifest runs/input.json --prepare
python experiments/run.py --model "$MODEL" --out runs/session \
  --start 21000 --count 32 --records 4 --length 8192 --horizon 128 \
  --protocols reset continuous --input-manifest runs/input.json

# Prompt slots versus precision, including the BF16 interaction history.
python experiments/quant_vs_select_eval.py --model "$MODEL" \
  --out runs/quant --records 16 --count 32 --budgets 256 512 1024

# Predictive loss over retained positions and bit widths.
python experiments/chinchilla_kv_v2_eval.py --model "$MODEL" \
  --data-dir "$DATA" --out runs/loss --ctx-len 8192 --docs-per-domain 6

# Natural-language score curves and attention features.
for TASK in hotpotqa 2wikimqa qasper passage_retrieval_en; do
  python experiments/longbench_budget_eval.py --model "$MODEL" \
    --data-dir "$DATA" --task "$TASK" --count 64 --out "runs/q7b_lb_$TASK"
done
python experiments/attention_tail_probe.py --mode longbench --model "$MODEL" \
  --data-dir "$DATA" --count 64 --out runs/features
python experiments/calibrate_allocator.py --jobs runs --features runs/features \
  --prefix q7b --out results/allocator.json

# Conversation memory and external rereading.
python experiments/longmemeval_budget_eval.py --model "$MODEL" \
  --count 32 --out runs/conversation
python experiments/rag_vs_kv_eval.py --model "$MODEL" \
  --records 4 --count 24 --distractor similar --out runs/rereading
```

A slot stores one position's keys and values across all layers and KV heads. The repeated-query protocol pins prompt state in half the resident budget and rotates later query and answer history through the other half. INT8 applies to the prompt archive; new history remains BF16. The encoded peak counts archive values and scales plus BF16 history. Attention uses reconstructed BF16 tensors. LongMemEval uses the first answer line's normalized token F1 or gold-answer substring score.

For short record probes, use `run.py --census --protocols reset --horizon 12` with four records. Repeat the input preparation step for that configuration. Vary `--records`, `--length`, and `--budgets` to collect the capacity grid.

## Analysis and figures

`results/summary.json` contains aggregate measurements and saved fits. Repeated-query memory charges account separately for the pinned prompt archive and appended BF16 history. LongMemEval's BF16 entries record peak KV during generation; its INT8 entries record encoded prompt state. The conversation plots compare BF16 entries on the same peak-memory basis.

```bash
python plots/render_figures.py
python experiments/fit_demand.py --summary results/summary.json --out results/demand_fit.json
python experiments/fit_loss.py --summary results/summary.json --out results/loss_fit.json
python experiments/scaling_suite.py --jobs-dir runs --out results/session_summary.json
python experiments/scaling_law_fit.py --census results/session_summary.json \
  --out results/hazard_fit.json
```

Run measurements and fitting on the experiment machine. Figure rendering reads the saved scalar summaries.
