#CIS-ET-RSVP-Code
#####
# EEGNet for RSVP Classification

## Overview
This repository contains tools for EEG signal processing and classification using deep learning approaches, specifically designed for RSVP (Rapid Serial Visual Presentation) paradigms.

## Scripts

### 1. BIDS-process.py
**Purpose**: Converts BIDS-formatted EEG data to CSV format and performs event marker alignment.

**Features**:
- Converts BrainVision BIDS format to CSV compatible with downstream processing
- Aligns EEG signals with event markers based on timestamps
- Supports both SingleTarget (10 trials) and MultiTarget (20 trials) tasks
- Handles marker types: 0 (non-target), 1 (target 1), 2 (target 2, MultiTarget only)
- Generates processing summary reports

**Configuration**:
Edit the configuration section at the top of the file:
```python
TARGET_SUBJECT = "01"  # Subject ID to process
TARGET_TASK = "SingleTarget"  # Task type
BIDS_ROOT = './bids_data'  # BIDS root directory
```

**Usage**:
```bash
python BIDS-process.py
```

**Output**:
- Converted EEG CSV files with event markers
- Aligned event files
- Processing summary statistics

### 2. EEGNet-RSVP.py
**Purpose**: Trains and evaluates EEGNet model for binary classification of RSVP EEG signals.

**Features**:
- Implements standard EEGNet architecture
- Automatic class weight balancing for imbalanced datasets
- Real-time monitoring of training metrics (BA, TPR, FPR, AUC)
- Saves best model based on Balanced Accuracy
- GPU/CPU support with automatic detection

**Configuration**:
Edit the `Config` class:
```python
data_path = './data'  # Data directory
output_excel = './results/eegnet_results.xlsx'  # Results output
Chans = 8  # Number of EEG channels
Samples = 250  # Time samples
epochs = 200  # Training epochs
```

**Usage**:
```bash
python EEGNet-RSVP.py
```

**Output**:
- Excel file with per-subject performance metrics
- Training logs with periodic testing

## Requirements
- Python 3.7+
- TensorFlow 2.x
- NumPy
- Pandas
- h5py
- scikit-learn
- MNE
- mne-bids

## Data Format

### For BIDS-process.py
The code expects BIDS-formatted data with BrainVision files:
```
bids_data/
├── sub-01/
│   ├── ses-01/
│   │   └── eeg/
│   │       ├── sub-01_ses-01_task-SingleTarget_run-01_eeg.vhdr
│   │       ├── sub-01_ses-01_task-SingleTarget_run-01_eeg.vmrk
│   │       └── sub-01_ses-01_task-SingleTarget_run-01_eeg.eeg
```

### For EEGNet-RSVP.py
The code expects `.mat` files with the following structure:
- `train_data/X`: Training EEG signals (channels × samples × trials)
- `train_data/Y`: Training labels
- `test_data/X`: Testing EEG signals
- `test_data/Y`: Testing labels

Files should be named as `S01.mat`, `S02.mat`, etc.

## Typical Workflow

1. **Data Preparation**: Convert raw BIDS data to CSV format
   ```bash
   python BIDS-process.py
   ```

2. **Model Training**: Train EEGNet on processed data
   ```bash
   python EEGNet-RSVP.py
   ```

3. **Results Analysis**: Check the output Excel file for performance metrics

## Model Architecture

### EEGNet Structure
- **Block 1**: Temporal convolution (kernLength=64) + BatchNorm + Depthwise convolution + ELU + AvgPool
- **Block 2**: Separable convolution (F2=16) + BatchNorm + ELU + AvgPool + Dropout
- **Classifier**: Flatten + Dense (2 classes) + Softmax

### Key Parameters
- Temporal filter length: 64
- Spatial filters: F1=8, D=2
- Pointwise filters: F2=16
- Dropout rate: 0.5
- Learning rate: 0.005 (Adam optimizer)
- MaxNorm constraints applied for regularization

## License
This code is provided for research purposes.
