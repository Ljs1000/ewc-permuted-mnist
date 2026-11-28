# Elastic Weight Consolidation on Permuted MNIST

This continual learning experiment compares plain stochastic gradient descent (SGD) with SGD plus Elastic Weight Consolidation (EWC). Two neural networks train sequentially on three MNIST tasks. Each task applies a different fixed pixel permutation to its training and test images. After training, the script prints the test accuracy of both models on all three tasks, so you can compare how well each model retains earlier tasks.

## Setup

Use Python 3.12. From the folder containing `EWC_Model.py`, create a virtual environment and install the pinned dependencies.

Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe EWC_Model.py
```

macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python EWC_Model.py
```

The script uses CUDA when the installed PyTorch build detects it and otherwise runs on the CPU. It prints training loss after each epoch and final test accuracy as a percentage. The script draws new permutations and uses random initialization and shuffling, so results can vary between runs.

## Dataset

The `data/MNIST/raw/` directory contains all four MNIST image and label files in both extracted IDX and original gzip form. The extracted files let the script load the 60,000 training images and 10,000 test images locally. Run the script from the project folder so its `./data` path resolves correctly.

MNIST is credited to Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. The dataset is distributed under the Creative Commons Attribution-ShareAlike 3.0 license, as documented by Keras. [MNIST dataset documentation](https://keras.io/api/datasets/mnist/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

## Reference

James Kirkpatrick et al. (2017). *Overcoming catastrophic forgetting in neural networks*. [Proceedings of the National Academy of Sciences](https://doi.org/10.1073/pnas.1611835114).
