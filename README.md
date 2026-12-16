# RSVP-EEG Dataset for Single- and Dual-Target Detection of Familiar Faces

Analysis code accompanying the Data Descriptor **An RSVP-EEG dataset for single- and dual-target detection of familiar faces** (manuscript in preparation for submission to *Scientific Data*).

## Overview

This repository (`CIS-ET-RSVP-Code`) provides utilities for reading and converting BIDS-organized electroencephalography (EEG) recordings acquired during rapid serial visual presentation (RSVP), and an EEGNet-based binary classification benchmark.

The dataset described in the manuscript comprises 32 healthy young adults, two experimental sessions per participant, eight EEG channels (Fpz, F3, F4, FCz, POz, O1, Oz and O2), an original sampling rate of 1000 Hz, and a nominal stimulus presentation rate of 10 Hz. The single- and dual-target tasks contain 53,760 and 56,320 visual stimulus events, respectively (110,080 in total). Event labels describe designated stimulus categories, not independently verified behavioral recognition outcomes.

## Data availability

- Repository: [OpenNeuro](https://openneuro.org/datasets/ds007683/versions/1.0.2)
- Dataset identifier and version listed in the manuscript: `ds007683`, `1.0.2`
- Dataset DOI listed in the manuscript: [10.18112/openneuro.ds007683.v1.0.2](https://doi.org/10.18112/openneuro.ds007683.v1.0.2)

Consult the repository metadata for the dataset title, BIDS specification version, license and access conditions. The dataset release version is distinct from the BIDS specification version. The identifiers above should be checked against the final public dataset record before submission.

## Repository contents

| File | Description |
| --- | --- |
| `BIDS-process.py` | Converts BrainVision EEG recordings to CSV and aligns event markers. |
| `EEGNet-RSVP.py` | Trains and evaluates a subject-specific EEGNet binary classifier using separate training and test partitions. |
| `README.md` | Installation, input data, evaluation protocol and usage instructions. |

The EEGNet script supplied here supports **binary classification only**. It does not implement dual-target three-class classification, the other benchmark networks, ERP statistics, channel ablation or SHAP analysis. Additional scripts and preprocessing documentation are required to reproduce those analyses in the manuscript.

## Installation

Use a Python environment compatible with the selected TensorFlow 2.x version. The dependencies used by the two scripts can be installed with:

```bash
python -m pip install tensorflow numpy pandas h5py scikit-learn mne mne-bids openpyxl
```

The EEGNet script automatically detects available GPUs and otherwise uses the CPU. GPU support depends on the TensorFlow installation and operating system. The package list above is not a verified, version-pinned reproduction environment. Record the exact Python and package versions used for the final benchmark (for example, `python -m pip freeze > requirements.txt`).

## 1. BIDS data conversion

### Input data

Download the dataset and retain its BIDS directory structure. The following is an illustrative path using the existing task identifiers:

```text
bids_data/
└── sub-01/
    ├── ses-01/
    │   └── eeg/
    │       ├── sub-01_ses-01_task-SingleTarget_run-01_eeg.vhdr
    │       ├── sub-01_ses-01_task-SingleTarget_run-01_eeg.vmrk
    │       └── sub-01_ses-01_task-SingleTarget_run-01_eeg.eeg
    └── ses-02/
        └── eeg/
            └── ...
```

Keep the accompanying event and metadata files with the original recordings.

### Configuration and execution

Edit the configuration at the top of `BIDS-process.py`:

```python
TARGET_SUBJECT = "01"
TARGET_TASK = "SingleTarget"
BIDS_ROOT = './bids_data'
```

Supported task identifiers in the original conversion script are `SingleTarget` and `MultiTarget` (the latter corresponds to the dual-target paradigm in the manuscript). The converter uses stimulus marker values 0 (non-target), 1 (target 1 or single target) and 2 (target 2 in the dual-target task). Consult the actual dataset event metadata for the complete marker definitions.

Run:

```bash
python BIDS-process.py
```

The conversion script produces EEG CSV files, aligned event files and processing summaries.

## 2. Preparing EEGNet input

`EEGNet-RSVP.py` reads preprocessed MATLAB HDF5 files (e.g., MATLAB v7.3), not the CSV output directly. The current repository does not provide a complete CSV-to-MAT preprocessing pipeline. Prepare the epoch files separately according to the documented manuscript methods and the requirements below.

```text
data/
├── S01.mat
├── S02.mat
├── ...
└── S32.mat
```

Each subject file must contain:

| HDF5 path | Contents |
| --- | --- |
| `train_data/X` | Training EEG epochs |
| `train_data/Y` | Training labels (0 or 1) |
| `test_data/X` | Independent test EEG epochs |
| `test_data/Y` | Test labels (0 or 1) |

At the h5py reading interface, `X` must have shape `(8, 250, N)` or `(250, 8, N)`, where `N` is the number of epochs in the partition. The script converts this to `(N, 8, 250, 1)` for EEGNet. Check the actual HDF5 dimensions after MATLAB export, because MATLAB and Python may expose array dimensions differently. Each label array must contain one label per epoch, and both binary classes must be present in each partition.

The model expects eight channels and 250 time samples per epoch (1 s at 250 Hz). For a dual-target binary benchmark, the two target labels must be merged into label 1 during data preparation; label 2 must not be passed directly to this binary classifier.

Preserve the session and run provenance during preprocessing. For the manuscript's 50:50 cross-session protocol, prepare one complete session as `train_data` and the other complete session as `test_data`. Do not randomly distribute overlapping RSVP epochs across the two partitions. The MAT reader does not itself establish or verify session independence.

Any data-dependent upstream preprocessing (including ICA fitting and artifact-component selection, if used) must be determined without access to the held-out test data. The classifier performs channel-wise normalization and class weighting but does not implement the preceding filtering, resampling, ICA or epoch extraction steps.

## 3. EEGNet benchmark

### Evaluation protocol (50:50 cross-session holdout)

The default `fixed` mode implements a single-direction, subject-specific train/test evaluation using the partitions supplied in each MAT file:

1. Read the training partition only.
2. Estimate channel-wise normalization statistics and inverse-frequency class weights exclusively from the training partition.
3. Train EEGNet for a predetermined 200 epochs using weighted sparse categorical cross-entropy.
4. Retain the final epoch's model weights. No test-set metrics are computed during training and no checkpoint is selected using test performance.
5. Load the independent test partition, apply the training-derived normalization statistics and evaluate the trained model.

When the two MAT partitions correspond to separate sessions, this is a 50:50 cross-session holdout protocol. It is not five-fold cross-validation, bidirectional cross-session evaluation or cross-subject evaluation. The script does not automatically exchange training and test sessions.

### Configuration

Edit the `Config` class in `EEGNet-RSVP.py`:

```python
data_path = './data'
output_excel = './results/eegnet_results_corrected.xlsx'
start_subjects = 1
n_subjects = 32
Chans = 8
nb_classes = 2
Samples = 250
fs = 250
epochs = 200
batch_size = 64
lr = 0.005
selection_mode = 'fixed'
```

The distributed script defaults to `n_subjects = 1` for a single-subject run. Set it to `32` to evaluate subjects S01–S32. Fix the protocol and hyperparameters before inspecting test outcomes.

### Architecture and training settings

| Parameter | Value |
| --- | --- |
| Input | 8 channels × 250 samples |
| Output classes | 2 |
| Temporal convolution kernel length | 64 |
| Temporal filters (F1) | 8 |
| Depth multiplier (D) | 2 |
| Separable convolution filters (F2) | 16 |
| Dropout rate | 0.5 |
| Dense MaxNorm constraint | 0.25 |
| Optimizer | Adam |
| Learning rate | 0.005 |
| Batch size | 64 |
| Training epochs | 200 |
| Decision rule | Target probability > 0.5 |
| Model selection (default) | Final epoch |

The network comprises temporal and depthwise convolutions, batch normalization, ELU activation, average pooling and dropout, followed by separable convolution and a dense softmax classifier.

### Run the benchmark

```bash
python EEGNet-RSVP.py
```

### Output and metrics

The script writes participant-level results to `./results/eegnet_results_corrected.xlsx`, including subject ID, selection mode, selected epoch, class counts, class weights and the following metrics:

- **BA**: balanced accuracy, the mean of sensitivity and specificity.
- **TPR**: true positive rate (target recall).
- **FPR**: false positive rate.
- **AUC**: area under the binary ROC curve, computed from target-class probabilities.

Training logs display loss and accuracy; test metrics are reported only after training. The console reports the mean metrics across successfully completed subjects. Check that all 32 subjects completed successfully before reporting dataset-level results. Calculate participant-level sample standard deviations (ddof=1) from the Excel file when reporting mean ± SD in the manuscript. The script does not set a global random seed; repeated runs may therefore differ.

### Optional validation-based selection (not the default manuscript protocol)

The script additionally supports `selection_mode = 'validation'` if each MAT file contains `val_data/X` and `val_data/Y`. In that mode, model weights are selected by validation BA every `validation_interval = 5` epochs and at the final epoch. The validation partition must be prepared from disjoint complete runs within the training data source before fitting data-dependent preprocessing parameters. The test partition remains independent and is evaluated only after model selection. This optional mode is distinct from the default 50:50 fixed-epoch benchmark and must be documented separately if used.

## 4. Usage considerations

- At a 10 Hz presentation rate, adjacent 1 s EEG epochs can overlap substantially. Use disjoint runs or sessions to avoid sharing time samples between partitions.
- The target and non-target conditions differ in familiarity, task relevance, stimulus probability and image source. Classification performance should not be interpreted as isolating familiarity effects or measuring behavioral recognition accuracy.
- The dataset contains healthy young adults and eight recording channels. Generalization to clinical populations and high-resolution source localization are not established by these data.

## Citation

If you use the dataset, cite its versioned OpenNeuro record. Cite the associated Data Descriptor when its bibliographic details become available.

For the EEGNet architecture, please also cite:

Lawhern, V. J. et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering* **15**, 056013 (2018). https://doi.org/10.1088/1741-2552/aace8c

## Code availability and license

Source repository: https://github.com/Luser-hub/CIS-ET-RSVP-Code

The original repository describes the code as provided for research purposes. A specific software license is not established by that statement; consult the repository owner for reuse and redistribution permissions until an explicit license is added. The data license is separate and is specified in the OpenNeuro record.

For the final manuscript, archive the exact code version used to generate the reported results, together with its preprocessing scripts, configuration and dependency versions, and cite the release or archived DOI. The revised evaluation protocol should be used to regenerate the benchmark results before they are reported in the manuscript.
