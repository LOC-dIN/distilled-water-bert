# Distilled-Water-BERT

Fake news detection for Filipino (Tagalog) news articles. The project fine-tunes multilingual DistilBERT and tests whether **back-translation data augmentation** improves classification on a low-resource language.

## Overview

- **Task:** binary classification of news articles as `real` or `fake`
- **Dataset:** [`renshhhh/fake_news_filipino_parquet`](https://huggingface.co/datasets/renshhhh/fake_news_filipino_parquet) (Filipino Fake News corpus)
- **Classifier:** [`distilbert/distilbert-base-multilingual-cased`](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)
- **Augmentation model:** [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)

## Experiments

Each experiment trains the same classifier. Only the augmentation applied to the training split changes:

| Experiment | Training-data augmentation |
|---|---|
| `baseline` | None (text cleaning only) |
| `backtranslation_en` | Sentence-level back-translation, Tagalog → English → Tagalog |
| `backtranslation_ko` | Sentence-level back-translation, Tagalog → Korean → Tagalog |

Validation and test splits are never augmented.

### Results (validation set, checkpoint-435)

| Experiment | Accuracy | Weighted F1 |
|---|---|---|
| `baseline` | 0.930 | 0.930 |
| `backtranslation_en` | **0.938** | **0.938** |
| `backtranslation_ko` | 0.914 | 0.914 |

Back-translation through English gives a small gain over the baseline. Going through Korean, a language further from Tagalog, lowers performance. Run `main.py` to get the full test-set evaluation and significance tests.

## Evaluation pipeline

`main.py` runs all three experiments, then:

1. **Full evaluation:** accuracy, weighted precision, recall and F1, ROC-AUC and confusion matrix (`src/evaluate.py`)
2. **Ablation:** side-by-side table, deltas against the baseline and a train-vs-test overfitting check (`src/ablation.py`)
3. **Error analysis:** misclassified samples for each experiment and a comparison across experiments (`src/error_analysis.py`)
4. **Significance testing:** McNemar's test on paired predictions (`src/cross_validate.py`)
5. **Cross-validation (optional):** stratified 5-fold CV with Wilcoxon signed-rank tests between experiments (`--cv`)

## Project structure

```
├── main.py                 # Runs every experiment and the evaluation pipeline
├── Sanity_Tests.ipynb      # Quick checks of the data, tokenizer and augmentation
├── requirements.txt
└── src/
    ├── config.py           # Model names, hyperparameters, experiment map
    ├── dataset.py          # Loading, train/val/test split, tokenization
    ├── preprocess.py       # Text cleaning
    ├── augment.py          # NLLB back-translation (EN / KO pivot)
    ├── train.py            # Hugging Face Trainer setup and run_experiment()
    ├── evaluate.py         # Metrics and full evaluation report
    ├── ablation.py         # Ablation table and overfitting check
    ├── error_analysis.py   # Misclassification analysis
    ├── cross_validate.py   # McNemar, Wilcoxon, stratified k-fold CV
    ├── test_translations.py
    └── utils.py            # Seeding
```

## Getting started

```bash
git clone https://github.com/LOC-dIN/distilled-water-bert.git
cd distilled-water-bert

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Run every experiment and the evaluation pipeline:

```bash
python main.py
```

Add stratified 5-fold cross-validation and Wilcoxon tests (much slower):

```bash
python main.py --cv
```

A CUDA GPU is strongly recommended: back-translation runs NLLB on every training sentence.

## Configuration

All settings are in `src/config.py`:

| Setting | Value |
|---|---|
| Max sequence length | 512 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Epochs | 3 |
| Weight decay | 0.01 |
| Split | 80/20 train/test, then 10% of train held out for validation |
| Seed | 2026 |
