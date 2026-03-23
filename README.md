# StoryWriter

Fine-tuning Mistral 7B with LoRA to generate Shakespearean prose, with a RoBERTa classifier that scores how convincing the output actually is.

---

## What this is

The project has two parts that work together. First, a generator: Mistral 7B Instruct fine-tuned on Shakespeare plays and sonnets using LoRA, so it produces archaic prose with the right vocabulary and rhythm. Second, a classifier: RoBERTa trained for binary classification (Shakespeare vs. not-Shakespeare) that acts as a learned evaluation metric.

The idea was to avoid eyeballing the results. Instead of asking "does this sound right?", I wanted a model-based score I could trust — and then use that to benchmark different generation conditions systematically.

---

## The problem worth solving

LLMs can sort of mimic writing styles out of the box, but without a way to measure the output you're flying blind. This project tries to answer two specific questions:

- Can you fine-tune a modern LLM to produce convincing Elizabethan prose using parameter-efficient methods (LoRA)?
- Can you build a classifier that reliably quantifies "how Shakespearean" a text sounds?

The second question turned out to be the more interesting one.

---

## Dataset

For the generator: 2,395 chunks (~512 words each) from Shakespeare plays and sonnets, sourced from Project Gutenberg.

For the classifier: 610 authentic Shakespeare passages as positives, plus two negative sets — 600 samples from other classic literature (Marlowe, Donne, etc.) as coarse negatives, and 113 samples from similar-era, similar-style non-Shakespeare texts as hard negatives. The fine-grained negatives matter a lot — without them, the classifier might just be detecting "old English" rather than Shakespeare specifically.

For evaluation: a 182-sample benchmark across 7 conditions (see Results).

Data files aren't tracked in this repo. See [Data Setup](#data-setup).

---

## How it works

Raw Shakespeare texts go through a chunking and preprocessing pipeline that produces two separate datasets — one for fine-tuning Mistral, one for training RoBERTa. Once both models are trained, the fine-tuned generator produces samples under different conditions, and the classifier scores each one. The benchmark compares all conditions side by side.

### Generator (Mistral 7B + LoRA)

- Base model: `mistralai/Mistral-7B-Instruct-v0.3`
- LoRA config: r=32, α=32, dropout=0.05, targeting all attention projections and MLP gates
- Trained for 2 epochs with lr=2e-5, cosine scheduler, 4-bit quantization (NF4 via bitsandbytes)
- Ran on Google Colab with a T4/L4 GPU — NF4 quantization is what makes it fit in free-tier VRAM

### Classifier (RoBERTa)

- Base model: `roberta-base`
- Binary sequence classification, 4 epochs, lr=2e-5, weight_decay=0.01
- Final training loss: 0.023 — the boundary between Shakespeare and everything else is quite learnable

---

## Results

The classifier works cleanly. Scores are bimodal (near 0 or near 1), control sets have very low variance, and the authentic Shakespeare samples score 0.992 on average. The interesting part is what happened in the benchmark.

| Condition | N | Mean Score | Std | % Shakespeare |
|---|---|---|---|---|
| Authentic Shakespeare *(upper bound)* | 41 | **0.992** | 0.042 | **100%** |
| Mistral LoRA + professional prompt | 20 | **0.650** | 0.425 | **70%** |
| Mistral Base + professional prompt | 20 | 0.609 | 0.477 | 60% |
| Mistral LoRA + basic prompt | 20 | 0.096 | 0.289 | 10% |
| Mistral Base + basic prompt | 20 | 0.100 | 0.299 | 10% |
| Similar-era non-Shakespeare *(fine neg.)* | 21 | 0.000 | 0.000 | 0% |
| Other classic literature *(coarse neg.)* | 40 | 0.001 | 0.005 | 0% |

**Prompt engineering matters more than fine-tuning.** With a basic prompt, both the base model and the LoRA-tuned model score around 10%. Add a detailed stylistic prompt, and both jump to 60–65%. Mistral already absorbed a lot of Shakespeare during pretraining — the prompt unlocks it more than the LoRA weights do.

**Fine-tuning still adds something.** The LoRA adapter gives a consistent +10pp when both models use the same professional prompt (70% vs 60%). Not a dramatic gain, but it's real and reproducible.

**High variance on generated conditions** (std ≈ 0.43–0.48) means each generation tends to be all-or-nothing — either it sounds convincingly Shakespearean or it doesn't at all. This is pretty typical for style transfer with LLMs.

Full plots and statistical tests (Kruskal-Wallis, Mann-Whitney U): [notebooks/05_benchmark_evaluation.ipynb](notebooks/05_benchmark_evaluation.ipynb)

---

## Repository structure

```
storywriter/
├── config/
│   └── config.yaml                # all paths and hyperparameters in one place
├── data/
│   ├── raw/                       # original texts (not tracked)
│   ├── processed/
│   │   ├── generator_train/       # chunked samples for Mistral fine-tuning
│   │   └── classifier_train/      # labeled data for RoBERTa
│   └── benchmark/                 # evaluation sets per condition
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_finetune_mistral.ipynb
│   ├── 04_train_classifier.ipynb
│   ├── 05_benchmark_evaluation.ipynb
│   └── 06_demo.ipynb
├── src/storywriter/
│   ├── data/                      # dataset loaders and preprocessing
│   ├── models/                    # generator and classifier wrappers
│   ├── training/                  # fine-tuning configs
│   ├── evaluation/                # benchmark metrics and plots
│   └── utils/                     # config loader, text helpers
├── scripts/
│   ├── download_models.py
│   ├── train_generator.py
│   ├── train_classifier.py
│   ├── generate_story.py
│   └── run_benchmark.py
└── tests/
```

---

## Installation

```bash
git clone https://github.com/your-username/storywriter.git
cd storywriter

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### Data setup

Training data and model weights aren't included due to size.

To process from scratch: download Shakespeare's works from [Project Gutenberg](https://www.gutenberg.org/), put the `.txt` files in `data/raw/`, then run:

```bash
python -c "
from src.storywriter.data.preprocessing import build_generator_dataset
build_generator_dataset('data/raw', 'data/processed/generator_train')
"
```

To download the base Mistral model (~28GB):

```bash
HF_TOKEN=your_token python scripts/download_models.py
```

---

## Usage

Generate a story from the CLI:

```bash
python scripts/generate_story.py \
  --concept "A prince betrayed by his closest ally" \
  --prompt-style professional
```

To run on Colab, open [notebooks/06_demo.ipynb](notebooks/06_demo.ipynb). It covers mounting Drive, loading the fine-tuned model, and generating + scoring stories interactively.

To reproduce the full training pipeline:

```bash
python scripts/train_generator.py
python scripts/train_classifier.py
python scripts/run_benchmark.py --save-figures
```

```bash
pytest tests/ -v
```

---

## Stack

PyTorch · Hugging Face (transformers, datasets, peft, trl) · scikit-learn · bitsandbytes · matplotlib / seaborn
