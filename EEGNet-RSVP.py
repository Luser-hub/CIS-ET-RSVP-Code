import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import Callback
import pandas as pd
import h5py
import platform
from sklearn.metrics import roc_auc_score


# Configuration parameters
class Config:
    data_path = './data'  # Data directory path
    output_excel = './results/eegnet_results_corrected.xlsx'  # Keep original results intact
    n_subjects = 1  # Total number of subjects
    start_subjects = 1  # Starting subject ID
    Chans = 8  # Number of EEG channels
    nb_classes = 2  # Number of classification classes
    Samples = 250  # Number of time samples
    epochs = 200  # Training epochs
    batch_size = 64  # Batch size for training
    lr = 0.005  # Learning rate
    fs = 250  # Sampling frequency (Hz)
    # Select the protocol BEFORE examining test results.
    # 'fixed': train for the preset epochs and test the final weights once.
    # 'validation': requires a separate val_data group from non-overlapping runs.
    selection_mode = 'fixed'
    validation_interval = 5  # Used only in validation mode
    n_workers = 0 if platform.system() == 'Windows' else 1  # Workers for data loading


# EEGNet model architecture
def EEGNet(nb_classes, Chans=64, Samples=128,
           dropoutRate=0.5, kernLength=64, F1=8,
           D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):
    input_shape = (Chans, Samples, 1)

    inputs = tf.keras.layers.Input(shape=input_shape)

    block1 = tf.keras.layers.Conv2D(F1, (1, kernLength), padding='same',
                                    input_shape=input_shape,
                                    use_bias=False)(inputs)
    block1 = tf.keras.layers.BatchNormalization()(block1)
    block1 = tf.keras.layers.DepthwiseConv2D((Chans, 1), use_bias=False,
                                             depth_multiplier=D,
                                             depthwise_constraint=tf.keras.constraints.MaxNorm(max_value=1.))(block1)
    block1 = tf.keras.layers.BatchNormalization()(block1)
    block1 = tf.keras.layers.Activation('elu')(block1)
    block1 = tf.keras.layers.AveragePooling2D((1, 4))(block1)
    block1 = tf.keras.layers.Dropout(dropoutRate)(block1)

    block2 = tf.keras.layers.SeparableConv2D(F2, (1, 16),
                                             use_bias=False, padding='same')(block1)
    block2 = tf.keras.layers.BatchNormalization()(block2)
    block2 = tf.keras.layers.Activation('elu')(block2)
    block2 = tf.keras.layers.AveragePooling2D((1, 8))(block2)
    block2 = tf.keras.layers.Dropout(dropoutRate)(block2)

    flatten = tf.keras.layers.Flatten(name='flatten')(block2)
    dense = tf.keras.layers.Dense(nb_classes, name='dense',
                                  kernel_constraint=tf.keras.constraints.MaxNorm(max_value=norm_rate))(flatten)
    softmax = tf.keras.layers.Activation('softmax', name='softmax')(dense)

    model = tf.keras.models.Model(inputs=inputs, outputs=softmax)

    return model


# Training logger: never receives test data.
class EpochLogger(Callback):
    def __init__(self, X_val=None, y_val=None):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.best_ba = -np.inf
        self.best_weights = None
        self.best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current_epoch = epoch + 1
        print(f"\nEpoch {current_epoch}/{Config.epochs} - "
              f"loss: {logs.get('loss', 0):.4f} - "
              f"accuracy: {logs.get('accuracy', 0):.4f}")

        # Fixed-epoch mode: no evaluation on held-out data during training.
        if self.X_val is None:
            return

        # Optional validation mode: only the independent validation set is used.
        if (current_epoch % Config.validation_interval == 0
                or current_epoch == Config.epochs):
            print(f"----- Validation at epoch {current_epoch} -----")
            y_val_prob = self.model.predict(
                self.X_val, batch_size=Config.batch_size * 4, verbose=0)
            y_pred = (y_val_prob[:, 1] > 0.5).astype(int)
            metrics = calculate_metrics(self.y_val, y_pred, y_val_prob)
            print(f"Validation Metrics - BA: {metrics['BA']}, "
                  f"TPR: {metrics['TPR']}, FPR: {metrics['FPR']}, AUC: {metrics['AUC']}")
            if metrics['BA'] > self.best_ba:
                self.best_ba = metrics['BA']
                self.best_weights = self.model.get_weights()
                self.best_epoch = current_epoch
                print(f"Best validation model updated (BA: {self.best_ba:.4f})")


# Read one MAT partition using the original HDF5 layout.
def read_partition(f, partition):
    X = np.array(f[partition]['X'], dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"{partition}/X must be a three-dimensional array")
    if X.shape[:2] == (Config.Chans, Config.Samples):
        X = np.transpose(X, (2, 0, 1))
    elif X.shape[:2] == (Config.Samples, Config.Chans):
        X = np.transpose(X, (2, 1, 0))
    else:
        raise ValueError(f"Unexpected {partition}/X shape: {X.shape}")
    y = np.array(f[partition]['Y']).flatten().astype(np.int64)
    if len(X) != len(y) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError(f"{partition} must contain aligned samples and both binary labels 0 and 1")
    return X, y


def standardize(X, mean, std):
    return ((X - mean) / std)[..., np.newaxis]


# Fit all normalization statistics and class weights on training data only.
# In validation mode, val_data must be prepared from complete disjoint runs
# BEFORE any data-driven preprocessing; this script cannot verify run provenance.
def load_and_preprocess_data(subject_id):
    mat_path = os.path.join(Config.data_path, f'S{subject_id:02d}.mat')
    if Config.selection_mode not in ('fixed', 'validation'):
        raise ValueError("selection_mode must be 'fixed' or 'validation'")
    X_val, y_val = None, None
    with h5py.File(mat_path, 'r') as f:
        X_train, y_train = read_partition(f, 'train_data')
        if Config.selection_mode == 'validation':
            if 'val_data' not in f:
                raise ValueError("Validation mode requires val_data/X and val_data/Y "
                                 "from independent runs; do not randomly split RSVP epochs.")
            X_val, y_val = read_partition(f, 'val_data')

    print(f"Training label distribution: {np.bincount(y_train)} (class 0, class 1)")
    mean = np.mean(X_train, axis=(0, 2), keepdims=True).astype(np.float32)
    std = np.std(X_train, axis=(0, 2), keepdims=True).astype(np.float32) + 1e-8
    X_train = standardize(X_train, mean, std)
    if X_val is not None:
        X_val = standardize(X_val, mean, std)
        print(f"Validation label distribution: {np.bincount(y_val)}")

    class_counts = np.bincount(y_train, minlength=2)
    total_samples = len(y_train)
    class_weights = {i: total_samples / (2 * class_counts[i]) for i in range(2)}
    print(f"Class weights: class 0={class_weights[0]:.4f}, class 1={class_weights[1]:.4f}")
    return X_train, y_train, X_val, y_val, class_weights, mean, std


# The independent test partition is not even read until training/model selection ends.
def load_test_data(subject_id, mean, std):
    mat_path = os.path.join(Config.data_path, f'S{subject_id:02d}.mat')
    with h5py.File(mat_path, 'r') as f:
        X_test, y_test = read_partition(f, 'test_data')
    return standardize(X_test, mean, std), y_test


# Evaluation metrics calculation
def calculate_metrics(y_true, y_pred, y_prob):
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    ba = (tpr + (tn / (tn + fp) if (tn + fp) > 0 else 0.0)) / 2

    # Calculate AUC with error handling
    auc = 0.0
    try:
        unique_labels = np.unique(y_true)
        if len(unique_labels) < 2:
            print(f"Warning: Only one class {unique_labels} present, AUC set to 0.0")
        else:
            auc = roc_auc_score(y_true, y_prob[:, 1])
            auc = round(auc, 4)
    except Exception as e:
        print(f"Warning: AUC calculation failed, set to 0.0. Error: {str(e)}")

    return {
        'BA': round(ba, 4),
        'TPR': round(tpr, 4),
        'FPR': round(fpr, 4),
        'AUC': auc
    }


# Main training and evaluation function
def train_and_evaluate():
    results = []
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
            print("GPU acceleration enabled")
        except:
            print("GPU acceleration failed, using CPU")
    else:
        print("No GPU detected, using CPU")

    for subj in range(Config.start_subjects, Config.n_subjects + 1):
        print(f"\n{'=' * 50}")
        print(f"Processing subject {subj}/{Config.n_subjects}")
        print(f"{'=' * 50}")

        try:
            # Load and preprocess data
            X_train, y_train, X_val, y_val, class_weights, mean, std = load_and_preprocess_data(subj)
            print(f"Data shape - Train: {X_train.shape}; protocol: {Config.selection_mode}")

            # Create model
            model = EEGNet(
                nb_classes=Config.nb_classes,
                Chans=Config.Chans,
                Samples=Config.Samples,
                dropoutRate=0.5,
                kernLength=64,
                F1=8,
                D=2,
                F2=16,
                norm_rate=0.25,
                dropoutType='Dropout'
            )

            # Compile model with weighted loss
            model.compile(
                loss='sparse_categorical_crossentropy',
                optimizer=Adam(learning_rate=Config.lr),
                metrics=['accuracy']
            )

            # Train model
            epoch_logger = EpochLogger(X_val, y_val)
            print("\nStarting training...")
            model.fit(
                X_train, y_train,
                epochs=Config.epochs,
                batch_size=Config.batch_size,
                verbose=0,
                callbacks=[epoch_logger],
                class_weight=class_weights,
                shuffle=True
            )

            # Fixed mode uses the final epoch; validation mode restores weights
            # selected exclusively by validation BA.
            selected_epoch = Config.epochs
            if Config.selection_mode == 'validation':
                if epoch_logger.best_weights is None:
                    raise RuntimeError("No validation checkpoint was selected")
                model.set_weights(epoch_logger.best_weights)
                selected_epoch = epoch_logger.best_epoch
            print(f"Selected epoch: {selected_epoch} ({Config.selection_mode})")

            # Final independent evaluation: test set is accessed only here.
            X_test, y_test = load_test_data(subj, mean, std)
            print(f"Test shape: {X_test.shape}; labels: {np.bincount(y_test)}")
            y_test_prob = []
            for i in range(0, len(X_test), Config.batch_size * 4):
                batch = X_test[i:i + Config.batch_size * 4]
                y_test_prob.append(model.predict(batch, verbose=0))
            y_test_prob = np.concatenate(y_test_prob, axis=0)

            y_pred = (y_test_prob[:, 1] > 0.5).astype(int)
            final_metrics = calculate_metrics(y_test, y_pred, y_test_prob)

            print(f"\nSubject {subj} final test metrics:")
            for key, val in final_metrics.items():
                print(f"  {key}: {val}")

            # Record results
            results.append({
                'SubjectID': subj,
                'SelectionMode': Config.selection_mode,
                'SelectedEpoch': selected_epoch,
                'TrainSamples_Class0': np.sum(y_train == 0),
                'TrainSamples_Class1': np.sum(y_train == 1),
                'TestSamples_Class0': np.sum(y_test == 0),
                'TestSamples_Class1': np.sum(y_test == 1),
                'Weight_Class0': round(class_weights[0], 4),
                'Weight_Class1': round(class_weights[1], 4),
                **final_metrics
            })

        except Exception as e:
            print(f"Error processing subject {subj}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Save results to Excel
    if not results:
        raise RuntimeError("No subject completed evaluation; no results were saved.")
    output_dir = os.path.dirname(Config.output_excel)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_excel(Config.output_excel, index=False)
    print(f"\nResults saved to {Config.output_excel}")

    # Print summary
    if results:
        print(f"\nSummary Results ({len(results)} completed subjects):")
        print(f"Average BA: {np.mean([r['BA'] for r in results]):.4f}")
        print(f"Average TPR: {np.mean([r['TPR'] for r in results]):.4f}")
        print(f"Average FPR: {np.mean([r['FPR'] for r in results]):.4f}")
        print(f"Average AUC: {np.mean([r['AUC'] for r in results]):.4f}")


if __name__ == "__main__":
    # Windows multiprocessing setup
    if platform.system() == 'Windows':
        import multiprocessing
        multiprocessing.freeze_support()
        multiprocessing.set_start_method('spawn', force=True)
    train_and_evaluate()
