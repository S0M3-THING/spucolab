# SpuCoMNIST Reweighting Experiment

A PyTorch notebook exploring a two-stage training workflow on SpuCoMNIST: train a baseline classifier, cluster its output vectors, then train a second classifier with inverse-cluster-size sampling weights.

The notebook compares overall test accuracy for the baseline and reweighted models. It does not establish that reweighting improves robustness or report worst-group accuracy.

## Experiment at a glance

| Setting | Notebook value |
| --- | --- |
| Dataset | SpuCoMNIST |
| Digit classes | `[0, 1]`, `[2, 3]`, `[4, 5]`, `[6, 7]`, `[8, 9]` |
| Spurious feature difficulty | `MAGNITUDE_LARGE` |
| Training spurious correlation strength | `0.995` |
| Classifier | Two convolutional layers followed by fully connected layers; five output classes |
| Training | 20 epochs per model, Adam with learning rate `0.001` |
| Batch size | 128 |
| Clustering | KMeans on baseline output vectors, two clusters, `random_state=42`, `n_init=10` |
| Reweighting | Inverse cluster size, sampled with replacement |

## Repository contents

- [`spuco.ipynb`](spuco.ipynb): dataset initialization, baseline training, clustering, reweighted training, and test comparison.
- `data/mnist/MNIST/raw/`: checked-in MNIST data files used by the dataset workflow.

## Environment and setup

The saved notebook metadata records Python 3.11.5. There is no pinned dependency file, so a fully reproducible environment is not provided.

Create a separate environment and install the packages imported by the notebook plus Jupyter:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab spuco torch torchvision scikit-learn numpy
python -m jupyter lab
```

On Windows, use `.venv\Scripts\activate` instead. Package versions and platform compatibility need to be checked in your environment; the command above is not a tested dependency lock.

The notebook selects `torch.device("mps")`, so it currently expects an available Apple Metal backend. For a CPU run, change that cell to `torch.device("cpu")`; for an appropriate CUDA environment, select a supported CUDA device. Device portability has not been tested here.

## Run the experiment

1. Start Jupyter from the repository root so `./data/mnist/` resolves to the intended directory.
2. Open `spuco.ipynb` and select the environment where the dependencies are installed.
3. Check the device cell before training.
4. Run cells in order: initialize datasets, train the baseline, collect outputs, cluster them, build a sampler, and train the second model.
5. Read the final printed overall test accuracies for both models.

The first notebook cell also installs `spuco`; it requires package download access. Dataset initialization may require download access if expected files are missing. Both models are trained in memory; the notebook does not save model checkpoints.

## Interpretation and current limitations

- **Sample ordering:** baseline outputs are collected through `train_loader`, which has `shuffle=True`. The resulting cluster weights are then applied by position to the original `trainset`. Those positions are not guaranteed to refer to the same samples. Correct sample alignment is needed before interpreting the reweighting experiment.
- **Groups:** the two output-space clusters are inferred groups, not verified spurious-feature or label groups.
- **Evaluation:** only overall test accuracy is calculated; no worst-group accuracy or repeated-run uncertainty is measured.
- **Reproducibility:** KMeans has a fixed seed, but model initialization, loader shuffling, and weighted sampling are not fully seeded.
- **Validation:** there is no automated test suite or CI workflow. Full execution requires compatible dependencies, the dataset, and a supported compute device.

No performance improvement is claimed from the saved notebook alone.
