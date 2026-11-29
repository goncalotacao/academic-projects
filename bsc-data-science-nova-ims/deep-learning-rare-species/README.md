# Image Classification of Rare Species

**Course:** Deep Learning — NOVA IMS · December 2025

Classification of images of rare species into 202 taxonomic families (Phylum + Family), using data from the Encyclopedia of Life curated in the BioCLIP study.

## Approach
1. **Data cleaning** — duplicate removal by hashing; detection of inconsistent images (maps, manuscripts, mislabels) by extracting CLIP embeddings and applying DBSCAN per class (243 outliers removed).
2. **Custom CNN baselines** — Keras Tuner (Hyperband); experiments with augmentation, class weights, contrast normalization (GCN vs LCN) and grayscale.
3. **Transfer learning** — ResNet50V2 (frozen and fine-tuned) vs BioCLIP embeddings with a tuned classification head.
4. **Evaluation** — error analysis by family, overfitting analysis and regularization.

## Results
| Model | Macro F1 (validation) |
|---|---|
| Best custom CNN (with augmentation) | 0.23 |
| ResNet50V2 fine-tuned | 0.67 |
| BioCLIP + tuned head | **0.77** |

## Files
- `report.pdf` — project report
- `notebook.ipynb` — full experimental workflow (outputs stripped for size; training runs took several hours on GPU)
- `functions.py` — helper functions (deduplication, embedding extraction, outlier detection, plotting)

## Role
Sole developer: designed and implemented the full pipeline (data cleaning, modelling, evaluation) and wrote the report. Submitted as a group project (team: Constança Sá, Francisco Ferreira, Gonçalo Tacão, Pedro Silva).
