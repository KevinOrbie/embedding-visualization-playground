# RAG Embedding Visualization Experiments

This repository is a small experimentation project to explore whether PCA and t-SNE can help visualize query and data embeddings in 2D.

The goal here is learning and intuition, not production-ready pipelines.

## Results

All experiment outputs and visual results are in the notebooks.

- PCA notebook: `embedding_pca_visualization.ipynb`
- t-SNE notebook: `embedding_tsne_visualization.ipynb`

Use the notebook to see plots, compare PCA vs t-SNE behavior, and inspect how query vectors relate to document vectors.

## Quick Start

1. Clone the repository and enter the project directory.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Open and run the notebook.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook embedding_pca_visualization.ipynb
```

If `jupyter` is not installed in your environment:

```bash
pip install notebook
```

## Project Structure

```text
.
├── embedding_pca_visualization.ipynb      # Notebook containing the main visual experiments and results
├── embedding_tsne_visualization.ipynb     # Notebook containing t-SNE visual experiments and results
├── requirements.txt                       # Python dependencies
├── README.md                              # This file
├── data/
│   ├── cat-facts.txt
│   └── README.md
└── scripts/
    └── experiments/
        ├── embedding_distance_plot.py
        ├── embedding_location_plot.py
        ├── pca_example.py
        └── tsne_example.py
```

## What This Project Explores

- PCA for linear dimensionality reduction and fast visualization baselines
- t-SNE for nonlinear neighborhood-preserving projections
- Visual positioning of query embeddings relative to corpus embeddings
- Distance and location-based diagnostics for embeddings

## Notes

- This repository is intentionally lightweight and exploratory.
- Scripts in `scripts/experiments/` are supporting experiments and short code snippets used during development. They are not the main source of results.
- The notebooks are the primary source of outputs and conclusions.

## Dependencies

Dependencies are listed in `requirements.txt`.

Core packages used:

- scikit-learn
- matplotlib
- pandas
- plotly
- sentence-transformers
- openTSNE