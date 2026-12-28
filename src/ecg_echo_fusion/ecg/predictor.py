"""End-to-end CODE-15 age predictor: data, model, ensemble evaluation and reports."""

import os

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server compatibility
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import pearsonr
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm

from .dataset import CODE15DatasetFinal
from .metrics import age_to_bin_index, compute_psnr


class CODE15AgePredictorFinal:
    """
    Complete CODE-15 age predictor implementing all traveling fixes.
    This is the main interface that brings together all components.
    """

    def __init__(self, data_dir, metadata_path, output_dir='./results_code15'):
        self.dataset = CODE15DatasetFinal(data_dir, metadata_path)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.cnn_lstm = None

    def collect_data_for_xgboost(self, df, max_samples=5000, saliency_mask=None):
        """Collect actual data arrays for XGBoost training"""
        print(f"Collecting up to {max_samples:,} samples for XGBoost...")

        X_data = []
        y_data = []
        collected = 0

        data_gen, _ = self.dataset.create_weighted_data_generator(
            df, batch_size=32, shuffle=False, is_train=False, saliency_mask=saliency_mask
        )

        for X_batch, y_batch_dict, w_batch_dict in data_gen():
            X_data.extend(X_batch)
            y_data.extend(y_batch_dict['age_output'])
            collected += len(X_batch)

            if collected >= max_samples:
                break

        X_data = np.array(X_data[:max_samples])
        y_data = np.array(y_data[:max_samples])

        print(f"✓ Collected {len(X_data):,} samples for XGBoost")
        return X_data, y_data

    def train(self, epochs=50, batch_size=32, xgb_samples=5000, use_saliency_guidance=True,
              saliency_update_frequency=10):
        """
        Train the CNN-BiLSTM, then fit XGBoost on its features.

        The body of this method was cut off in the original notebook
        (notebooks/ecg_cnn_bilstm_training.ipynb), so the training loop still has
        to be restored from the original script.

        Expected return value, as used by ecg/train.py:
            history, (train_df, val_df, test_df), standalone_results
        """
        raise NotImplementedError(
            "The CNN-BiLSTM training loop is missing: it was cut off in the original notebook. "
            "Use a pretrained checkpoint with ecg_echo_fusion.ecg.evaluate instead."
        )

    def evaluate_comprehensive(self, test_df, batch_size=32, n_saliency=10):
        """Comprehensive evaluation with ensemble predictions and detailed analysis"""
        print("Running comprehensive evaluation with ensemble predictions...")

        gpu_detected = len(tf.config.experimental.list_physical_devices('GPU')) > 0
        eval_batch_size = batch_size * 4 if gpu_detected else batch_size

        all_preds_ensemble = []
        all_preds_cnn = []
        all_preds_xgb = []
        all_labels = []
        all_ecgs = []

        test_gen, n_valid_test = self.dataset.create_weighted_data_generator(
            test_df, eval_batch_size, shuffle=False, is_train=False
        )
        num_batches = n_valid_test // eval_batch_size

        device_name = '/GPU:0' if gpu_detected else '/CPU:0'
        with tf.device(device_name):
            for X_batch, y_batch_dict, w_batch_dict in tqdm(test_gen(), desc="Evaluation", total=num_batches):
                X_batch_gpu = tf.cast(X_batch, tf.float32)

                # Get ensemble predictions
                pred_dict = self.cnn_lstm.predict_ensemble(X_batch_gpu)

                all_preds_ensemble.extend(pred_dict['ensemble'])
                all_preds_cnn.extend(pred_dict['cnn_lstm'])
                all_preds_xgb.extend(pred_dict['xgboost'])

                # Extract labels
                y_ages = y_batch_dict['age_output'].numpy() if hasattr(y_batch_dict['age_output'], 'numpy') else y_batch_dict['age_output']
                all_labels.extend(y_ages)
                all_ecgs.extend(X_batch_gpu.numpy() if hasattr(X_batch_gpu, 'numpy') else X_batch_gpu)

                if len(all_labels) >= n_valid_test:
                    break

        # Convert to numpy arrays
        results_data = {
            'ensemble': np.array(all_preds_ensemble),
            'cnn_lstm': np.array(all_preds_cnn),
            'xgboost': np.array(all_preds_xgb),
            'labels': np.array(all_labels),
            'ecgs': np.array(all_ecgs)
        }

        print(f"✓ Evaluation completed on {len(results_data['labels']):,} samples")

        # Calculate comprehensive metrics
        results = self._calculate_comprehensive_metrics(results_data)

        # Generate saliency maps for visualization
        saliency_maps = self._generate_saliency_maps(results_data['ecgs'], results_data['labels'], n_samples=n_saliency)

        # Save all results
        self._save_results_to_excel(results, saliency_maps)

        return results

    def _calculate_comprehensive_metrics(self, results_data):
        """Calculate detailed metrics including per-decile analysis"""
        comprehensive_results = {}
        y_true = results_data['labels']

        for model_name, predictions in [
            ('Ensemble', results_data['ensemble']),
            ('CNN-LSTM', results_data['cnn_lstm']),
            ('XGBoost', results_data['xgboost'])
        ]:
            y_pred = predictions

            # Core regression metrics
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            pearson_r, _ = pearsonr(y_true, y_pred)
            psnr = compute_psnr(y_true, y_pred)

            # F1 score using age binning
            age_bins_true = np.array([age_to_bin_index(age) for age in y_true])
            age_bins_pred = np.array([age_to_bin_index(age) for age in y_pred])
            f1 = f1_score(age_bins_true, age_bins_pred, average='weighted')

            # Per-decile analysis for detailed performance assessment
            deciles = np.percentile(y_true, np.arange(0, 101, 10))
            decile_metrics = []

            for i in range(len(deciles)-1):
                mask = (y_true >= deciles[i]) & (y_true < deciles[i+1])
                if np.sum(mask) > 0:
                    decile_mae = mean_absolute_error(y_true[mask], y_pred[mask])
                    decile_rmse = np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))
                    decile_r2 = r2_score(y_true[mask], y_pred[mask])
                    decile_psnr = compute_psnr(y_true[mask], y_pred[mask])
                    decile_bias = np.mean(y_pred[mask] - y_true[mask])

                    decile_metrics.append({
                        'decile': i+1,
                        'age_range': f"{deciles[i]:.1f}-{deciles[i+1]:.1f}",
                        'mae': decile_mae,
                        'rmse': decile_rmse,
                        'r2': decile_r2,
                        'psnr': decile_psnr,
                        'bias': decile_bias,
                        'n_samples': np.sum(mask)
                    })

            comprehensive_results[model_name] = {
                'overall_mae': mae,
                'overall_rmse': rmse,
                'overall_r2': r2,
                'overall_psnr': psnr,
                'pearson_r': pearson_r,
                'f1_score': f1,
                'n_samples': len(y_true),
                'decile_metrics': decile_metrics
            }

        return comprehensive_results

    def _generate_saliency_maps(self, X_sample, y_sample, n_samples=10):
        """Generate saliency maps for model interpretability"""
        print("Generating saliency maps for interpretability...")

        indices = np.random.choice(len(X_sample), min(n_samples, len(X_sample)), replace=False)
        saliency_results = []

        for i, idx in enumerate(indices):
            x = X_sample[idx:idx+1]
            y_true = y_sample[idx]

            x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)

            with tf.GradientTape() as tape:
                tape.watch(x_tensor)
                model_outputs = self.cnn_lstm.model(x_tensor)
                y_pred = model_outputs[0]  # Age output

            gradients = tape.gradient(y_pred, x_tensor)
            if gradients is not None:
                gradients_cpu = gradients.numpy()[0]
                x_cpu = x[0]
                y_pred_cpu = y_pred.numpy()[0][0]

                saliency = np.abs(gradients_cpu)

                saliency_results.append({
                    'ecg': x_cpu,
                    'saliency': saliency,
                    'y_true': y_true,
                    'y_pred': y_pred_cpu
                })

                # Save individual saliency plot
                self._plot_saliency_map(x_cpu, saliency, y_true, y_pred_cpu,
                                       os.path.join(self.output_dir, f'saliency_map_{i+1}.png'))

        return saliency_results

    def _plot_saliency_map(self, ecg, saliency, y_true, y_pred, filename):
        """Plot saliency map overlaid on ECG signals"""
        lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

        fig, axes = plt.subplots(6, 2, figsize=(15, 12))
        axes = axes.flatten()

        for lead in range(12):
            ax = axes[lead]
            time_points = np.arange(len(ecg[:, lead])) / 100  # 100Hz sampling

            # Plot ECG signal
            ax.plot(time_points, ecg[:, lead], 'k-', linewidth=1, alpha=0.8)

            # Overlay saliency as colored dots
            max_saliency = np.max(saliency[:, lead])
            if max_saliency > 0:
                dot_sizes = (saliency[:, lead] / max_saliency) * 50
                ax.scatter(time_points, ecg[:, lead], s=dot_sizes, c='red', alpha=0.6)

            ax.set_title(f'{lead_names[lead]}', fontsize=10)
            ax.set_xlim(0, 10)
            ax.grid(True, alpha=0.3)

            if lead >= 10:
                ax.set_xlabel('Time (s)')

        plt.suptitle(f'Saliency Map - True Age: {y_true:.1f}, Predicted: {y_pred:.1f}', fontsize=14)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

    def _save_results_to_excel(self, results, saliency_maps):
        """Save comprehensive results to Excel with fallback to CSV"""
        output_file = os.path.join(self.output_dir, 'code15_age_prediction_results_comprehensive.xlsx')

        # Prepare overall results
        overall_data = []
        for model_name, metrics in results.items():
            overall_data.append({
                'Model': model_name,
                'MAE': metrics['overall_mae'],
                'RMSE': metrics['overall_rmse'],
                'R²': metrics['overall_r2'],
                'PSNR': metrics['overall_psnr'],
                'Pearson_R': metrics['pearson_r'],
                'F1_Score': metrics['f1_score'],
                'N_Samples': metrics['n_samples']
            })

        overall_df = pd.DataFrame(overall_data)

        # Prepare saliency summary
        saliency_data = []
        for i, smap in enumerate(saliency_maps):
            saliency_data.append({
                'Sample': i+1,
                'True_Age': smap['y_true'],
                'Predicted_Age': smap['y_pred'],
                'Error': abs(smap['y_true'] - smap['y_pred']),
                'Max_Saliency': np.max(smap['saliency']),
                'Mean_Saliency': np.mean(smap['saliency'])
            })

        saliency_df = pd.DataFrame(saliency_data)

        # Try saving as Excel, fallback to CSV
        try:
            with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
                overall_df.to_excel(writer, sheet_name='Overall_Results', index=False)

                for model_name, metrics in results.items():
                    decile_df = pd.DataFrame(metrics['decile_metrics'])
                    sheet_name = f'{model_name}_Deciles'[:31]
                    decile_df.to_excel(writer, sheet_name=sheet_name, index=False)

                saliency_df.to_excel(writer, sheet_name='Saliency_Maps', index=False)

            print(f"✓ Results saved to: {output_file}")

        except Exception as e:
            print(f"Excel save failed ({e}), saving as CSV files...")

            overall_df.to_csv(os.path.join(self.output_dir, 'overall_results.csv'), index=False)
            saliency_df.to_csv(os.path.join(self.output_dir, 'saliency_maps.csv'), index=False)

            for model_name, metrics in results.items():
                decile_df = pd.DataFrame(metrics['decile_metrics'])
                filename = f'{model_name.lower()}_deciles.csv'
                decile_df.to_csv(os.path.join(self.output_dir, filename), index=False)

            print(f"✓ CSV files saved to: {self.output_dir}/")
