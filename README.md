#CIS-ET-RSVP-代码
用于刑事调查场景中目击者单目标与多目标识别的 RSVP 脑电数据集
#用于RSVP分类的EEGNet

##概述
此仓库包含用于基于深度学习方法处理和分类脑电图信号的工具，专为 RSVP（快速序列视觉呈现）范式而设计。

##脚本

### 1. BIDS-process.py
**目的**：将BIDS格式的脑电数据转换为CSV格式，并进行事件标记对齐。

**Features**:
-将BrainVision BIDS格式转换为可兼容下游处理的CSV格式
-根据时间戳将脑电图信号与事件标记对齐
-同时支持单目标（10次试验）和多目标（20次试验）任务
-处理标记类型：0（非目标），1（目标1），2（目标2，仅限MultiTarget）
-生成处理汇总报告

**Configuration**:
编辑文件顶部的配置部分：
```python
TARGET_SUBJECT = "01" # 要处理的科目ID
TARGET_TASK = "SingleTarget" # 任务类型
BIDS_ROOT = './bids_data' # BIDS根目录
```

**使用方法**:
```bash
python BIDS-process.py
```

**输出**:
-带有事件标记的已转换EEG CSV文件
-配准后的事件文件
-处理汇总统计信息

### 2. EEGNet-RSVP.py
**目的**：训练并评估EEGNet模型，以对RSVP脑电图信号进行二分类。

**功能**:
-实现标准EEGNet架构
-针对不平衡数据集的自动类别权重平衡

-基于平衡准确率保存最佳模型
-支持GPU/CPU并自动检测

**配置**:
编辑Config`类：
```python
data_path = './data' # 数据目录
output_excel = './results/eegnet_results.xlsx' # 结果输出
通道数 = 8 # 脑电通道数

训练轮次 = 200 # 训练轮次
```

**使用方法**:
```bash
python EEGNet-RSVP.py
```

**输出**:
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
