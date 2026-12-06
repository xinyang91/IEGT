# IEGT

Interpretable Entropy-Guided Transformer for Few-Shot Hyperspectral Image Classification.

The experiment script documented here is for Indian Pines. Its entry point is `main_IP.py`.

## Setup

Install a [CUDA-enabled build of PyTorch](https://pytorch.org/get-started/locally/) for your system. Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

### Experiment environment

The manuscript reports **PyTorch 1.13.1** and an **NVIDIA RTX 3060**. The original Python and CUDA versions and the exact versions of NumPy, SciPy, scikit-learn, Matplotlib, and einops have not been verified for the IEGT runs. The packages in `requirements.txt` are therefore listed without version pins. See [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/) for installation instructions for PyTorch 1.13.1.

To record the versions from the original training environment, activate that environment and run:

```bash
python --version
python -m pip show torch numpy scipy scikit-learn matplotlib einops
python -c "import torch; print(torch.version.cuda)"
```


## Datasets

Download the dataset archives from the [Datasets release](https://github.com/xinyang91/IEGT/releases/tag/datasets-v1) under **Assets**.

| Dataset | Suggested extraction directory |
| --- | --- |
| Indian Pines (IP) | `Datasets/IP/` |
| University of Pavia (UP) | `Datasets/UP/` |
| Salinas (SA) | `Datasets/SA/` |
| Houston 2013 (HU) | `Datasets/HU/` |

For dataset attribution and usage terms, see the [UPV/EHU dataset catalog](https://www.ehu.eus/ccwintco/index.php?title=Hyperspectral_Remote_Sensing_Scenes) for IP, UP, and SA, and the [2013 IEEE GRSS Data Fusion Contest page](https://machinelearning.ee.uh.edu/2013-ieee-grss-data-fusion-contest/) for HU.


## Run the Indian Pines experiment

1. Download the Indian Pines archive from the Datasets release. Extract `Indian_pines_corrected.mat` and `Indian_pines_gt.mat` to `Datasets/IP/`.
2. In `main_IP.py`, set `test_data` and `test_label` to the paths of the downloaded files. Update the output path in the final `utils.classification_map(...)` call to a writable location, such as `classificationMap/IP_result.svg`.
3. From the repository root, run:

   ```bash
   python main_IP.py
   ```

## Acknowledgments

The source package credits [DMCM](https://github.com/HlEvag/DMCM) by Hu et al. for the hyperspectral classification code framework.
