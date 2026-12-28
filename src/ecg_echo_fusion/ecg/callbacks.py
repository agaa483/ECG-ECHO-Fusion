"""Keras callbacks for monitoring ECG model training."""

import sys

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras import callbacks


class R2MonitorCallback(callbacks.Callback):
    """
    Monitor R² per epoch to detect regression-to-mean problems.

    This is crucial for age prediction - if R² starts declining significantly,
    it often means the model is overfitting or converging to mean prediction.
    """

    def __init__(self, val_dataset, steps_per_epoch, log_frequency=1, max_eval_batches=50):
        super().__init__()
        self.val_dataset = val_dataset
        self.steps_per_epoch = steps_per_epoch
        self.log_frequency = log_frequency
        self.max_eval_batches = max_eval_batches
        self.r2_history = []

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.log_frequency == 0:
            all_preds = []
            all_labels = []

            for i, (X_batch, y_batch_dict, w_batch_dict) in enumerate(self.val_dataset):
                if i >= min(self.max_eval_batches, self.steps_per_epoch):
                    break

                model_outputs = self.model(X_batch, training=False)
                age_preds = model_outputs[0] if isinstance(model_outputs, list) else model_outputs

                all_preds.extend(age_preds.numpy().flatten())
                all_labels.extend(y_batch_dict['age_output'].numpy())

            if len(all_labels) > 0:
                y_true = np.array(all_labels)
                y_pred = np.array(all_preds)

                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)

                self.r2_history.append(r2)

                print(f"Epoch {epoch + 1:3d} - Validation R²: {r2:.4f}, MAE: {mae:.3f} years")

                # Detect regression-to-mean trend
                if len(self.r2_history) >= 6:
                    recent_trend = np.mean(self.r2_history[-3:]) - np.mean(self.r2_history[-6:-3])
                    if recent_trend < -0.05:
                        print(f"  ⚠️  WARNING: R² declining trend detected ({recent_trend:.4f})")


class PerBatchMAECallback(callbacks.Callback):
    """
    Log per-batch MAE for the first few epochs to monitor training dynamics.
    Helps identify if the model is learning properly from the very beginning.
    """
    def __init__(self, max_epochs_to_log=3, log_every_n_batches=100):
        super().__init__()
        self.max_epochs_to_log = max_epochs_to_log
        self.log_every_n_batches = log_every_n_batches
        self.batch_count = 0
        self.current_epoch = 0
        self._last_len = 0

    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch = epoch
        self.batch_count = 0
        self._last_len = 0
        if epoch < self.max_epochs_to_log:
            sys.stdout.write("\n")

    def on_batch_end(self, batch, logs=None):
        if self.current_epoch < self.max_epochs_to_log and (self.batch_count % self.log_every_n_batches == 0):
            age_mae = logs.get('age_output_mae', 0.0)
            age_loss = logs.get('age_output_loss', 0.0)
            total_loss = logs.get('loss', 0.0)
            bin_acc = logs.get('bin_output_accuracy', 0.0)

            line = (f" Batch {self.batch_count + 1}: "
                    f"MAE={age_mae:.4f} | AgeLoss={age_loss:.4f} | "
                    f"BinAcc={bin_acc:.4f} | Loss={total_loss:.4f}")

            # Clean line overwrite for live updates
            pad = max(0, self._last_len - len(line))
            sys.stdout.write("\r" + line + " " * pad)
            sys.stdout.flush()
            self._last_len = len(line)

        self.batch_count += 1

    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.max_epochs_to_log:
            sys.stdout.write("\n")
            sys.stdout.flush()


class PerDecileMonitorCallback(callbacks.Callback):
    """
    Monitor per-decile performance during training.

    This ensures the model performs well across ALL age ranges,
    not just the most common ages in the dataset.
    """

    def __init__(self, val_dataset, steps_per_epoch, log_frequency=5, max_eval_batches=20):
        super().__init__()
        self.val_dataset = val_dataset
        self.steps_per_epoch = steps_per_epoch
        self.log_frequency = log_frequency
        self.max_eval_batches = max_eval_batches

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.log_frequency == 0:
            print(f"\nEpoch {epoch} - Computing per-decile metrics...")

            all_preds = []
            all_labels = []

            for i, (X_batch, y_batch_dict, w_batch_dict) in enumerate(self.val_dataset):
                if i >= min(self.max_eval_batches, self.steps_per_epoch):
                    break

                model_outputs = self.model(X_batch, training=False)
                age_preds = model_outputs[0] if isinstance(model_outputs, list) else model_outputs

                all_preds.extend(age_preds.numpy().flatten())
                all_labels.extend(y_batch_dict['age_output'].numpy())

            if len(all_labels) > 0:
                y_true = np.array(all_labels)
                y_pred = np.array(all_preds)

                # Compute per-decile metrics
                deciles = np.percentile(y_true, np.arange(0, 101, 10))
                decile_results = []

                for i in range(len(deciles)-1):
                    mask = (y_true >= deciles[i]) & (y_true < deciles[i+1])
                    if np.sum(mask) > 0:
                        decile_mae = mean_absolute_error(y_true[mask], y_pred[mask])
                        decile_r2 = r2_score(y_true[mask], y_pred[mask])
                        decile_results.append(f"D{i+1}: MAE={decile_mae:.2f}, R²={decile_r2:.3f}")

                print(f"Per-decile performance: {' | '.join(decile_results[:5])}...")
