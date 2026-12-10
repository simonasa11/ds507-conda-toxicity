# Dota 2 chat toxicity on CONDA

DATASCI 507 final project by Shaozhou Shen, University of Michigan. The task assigns a binary toxicity label to one chat utterance. CONDA intent labels explicit (E) and implicit (I) map to toxic. Action (A) and other (O) map to non-toxic.

## Reproduce

The measured system used Python 3.12.7 on Windows, an NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB, compute capability 12.0), NVIDIA driver 616.56, and PyTorch 2.11.0 with a CUDA 12.8 runtime. A standalone CUDA toolkit is unnecessary for the published PyTorch wheel. Model weights are fetched from Hugging Face. Allow about 12 GB of disk space for the model cache, plus the virtual environment and CUDA wheels. Run the following in the repository root with a Python 3.12 interpreter. Report compilation also requires Tectonic with access to its TeX bundle on first use.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt -r requirements-dev.txt
& $python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
.\reproduce.ps1 -Include4B
```

Run the script without the switch to reproduce only the 0.6B experiments. To run stages individually, use the same interpreter.

```powershell
& $python -m pytest -q
& $python -m ds507.data
& $python -m ds507.baselines
& $python -m ds507.qwen --size 0.6B --epochs 1
& $python -m ds507.qwen --size 4B --quantized --epochs 1 --train-limit 4096 --train-batch 8 --accumulation 4
& $python -m ds507.evaluate --require-qwen
& $python -m ds507.report
tectonic --outdir output/pdf report/ds507_final.tex
```

The 0.6B sequence runs both BF16 zero-shot and BF16 LoRA. The optional 4B sequence runs NF4 zero-shot and QLoRA with identical quantization for that pair. Use a fresh checkout for an exact experiment or keep complete result pairs together when reusing a working tree. Add `--core-only` to evaluation when reproducing only the 0.6B models. Exact timestamps and GPU inference timings vary by host. GPU arithmetic can lead to small differences even with the fixed seeds.

## Data and isolation

- The downloader pins the [authors' CONDA release](https://github.com/usydnlp/CONDA/tree/3fb90675f881079c85c1de1f25df1bf8d521194f) and verifies SHA-256 for all three CSV files. The published test CSV has no labels. The labeled pool consists of the published train and validation files.
- We drop blank text, exclude normalized text groups with conflicting original intent annotations, and retain the lowest source ID in each consistent duplicate group. The duplicate key applies NFKC, Unicode case folding, and whitespace collapsing. Models receive the original text with outer whitespace removed. Player IDs, slot annotations, match IDs, and conversation IDs are excluded from model features.
- Seven-fold intent-stratified grouping by match with seed 507 yields 17,063 training messages, 3,413 validation messages, and 3,411 test messages. Fold 0 is test, fold 1 is validation, and folds 2 through 6 are training. Code verifies pairwise disjoint IDs, matches, conversations, and normalized text. Source IDs are recorded in `results/split_manifest.csv`.
- Classical vectorizers and estimators fit on training rows. Class weights and the regularization grid are selected by validation toxic F1. Qwen trains on training rows only. Its saved adapter is chosen by validation toxic F1. The test labels are used for evaluation and post hoc analysis.
- The split covers unique, consistently annotated utterances. Removing conflicting and repeated phrases shifts the class balance and limits generalization to a live stream with repeats. Near-duplicates and possible pretrained exposure to the public dataset were outside the split audit.

## Qwen decision rule

Thinking mode is disabled via the chat template. The assistant is constrained to the strings `TOXIC` and `NON_TOXIC`. Their first token IDs differ. We compare the model's two allowed first-token logits, which determines the complete label under greedy constrained decoding. The CSV score is the toxic minus non-toxic logit, with ties assigned non-toxic. Invalid outputs are structurally excluded. Training uses next-token loss on the gold label and assistant end token only. LoRA uses rank 8 and alpha 16 on the query and value projections. The code stores the selected adapter locally. Reproduce the checkpoints with the commands above.

## Results and audit trail

The same 3,411 test rows were scored by every model.

| Model | Toxic F1 | Macro F1 | Explicit recall | Implicit recall |
| --- | ---: | ---: | ---: | ---: |
| Majority | 0.000 | 0.432 | 0.0% | 0.0% |
| TF–IDF + Logistic Regression | 0.788 | 0.860 | 83.8% | 65.2% |
| TF–IDF + Linear SVM | 0.785 | 0.863 | 78.6% | 51.0% |
| Qwen3-0.6B zero-shot | 0.000 | 0.432 | 0.0% | 0.0% |
| Qwen3-0.6B LoRA | 0.821 | 0.884 | 87.4% | 49.5% |
| Qwen3-4B NF4 zero-shot | 0.574 | 0.679 | 91.7% | 50.5% |
| Qwen3-4B QLoRA | 0.776 | 0.857 | 79.5% | 40.5% |

- [IEEE conference report](output/pdf/ds507_final.pdf)
- [Held-out metrics](results/metrics.csv) and [match-bootstrap analysis](results/paired_analysis.json)
- [Dataset audit](results/data_audit.json) and [split manifest](results/split_manifest.csv)
- [Figures](results/figures) and [row-level predictions](results/predictions)
- Run metadata in `results/` contains validation choices, model revisions, timing, training losses, and accelerator memory.
- `python -m ds507.evaluate --require-qwen --local-examples` writes a local review file of fixed-seed false-positive and false-negative examples. Original chat and player handles are excluded from this repository. The CONDA repository did not expose a dataset license at the pinned revision, so the data is downloaded from upstream. The raw and cleaned chat, checkpoints, and local logs are ignored by Git.

## GenAI disclosure

OpenAI Codex assisted with implementing and debugging the pipeline, running experiments, generating plots and tests, and drafting and compiling the report. The prompt asked it to execute the existing DATASCI 507 proposal through reproducible experimentation and delivery, using real CONDA data and excluding fabricated results and references. Reported values come from saved run artifacts, and cited works were verified against their original publication records. The Qwen models are experimental subjects. Student review and course approval of the scope of GenAI assistance remain separate from machine verification. See the [U-M guidance for students](https://genai.umich.edu/resources/students).
