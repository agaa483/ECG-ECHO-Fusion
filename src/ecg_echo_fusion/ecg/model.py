"""CNN-BiLSTM architecture and the CNN-LSTM + XGBoost ensemble wrapper."""

import numpy as np
import tensorflow as tf
import xgboost as xgb
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam

from .config import NUM_BINS
from .metrics import compute_psnr
from .saliency import SaliencyGuidedLoss


def build_model(input_shape=(1000, 12), median_age=50.0):
    """
    Build CNN-BiLSTM model with multi-task head.

    Architecture philosophy:
    - CNN layers extract local ECG features (P waves, QRS complexes, T waves)
    - BiLSTM captures temporal dependencies and heart rate variability patterns
    - Global pooling summarizes the entire 10-second ECG
    - Multi-task heads provide age + bin predictions for better calibration

    Args:
        input_shape: (time_steps, leads) = (1000, 12) for 10s at 100Hz
        median_age: Used to initialize age output bias for faster convergence
    """
    inputs = layers.Input(shape=input_shape, name='ecg_input')
    x = inputs

    # Conv Block 1: Local feature extraction
    # Kernel size 7 captures typical QRS duration (~80-120ms at 100Hz)
    x = layers.Conv1D(32, 7, padding='same', name='conv1')(x)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.ReLU(name='relu1')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool1')(x)  # 1000 → 500 samples

    # Conv Block 2: Higher-level pattern recognition
    # Kernel size 5 for broader temporal patterns
    x = layers.Conv1D(64, 5, padding='same', name='conv2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.ReLU(name='relu2')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool2')(x)  # 500 → 250 samples

    # BiLSTM: Temporal sequence modeling - THE CORE OF THE ARCHITECTURE
    # Bidirectional allows the model to see both past and future context
    # This is crucial for ECG analysis where wave morphology depends on context
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, name='lstm'),
        name='bi_lstm'
    )(x)

    # Global pooling: Collapse time dimension AFTER temporal modeling
    # This preserves all temporal information through the LSTM
    shared = layers.GlobalAveragePooling1D(name='global_pool')(x)

    # Multi-task heads for improved training and calibration

    # Age regression head with smart bias initialization
    age_output = layers.Dense(
        1,
        activation='linear',
        name='age_output',
        bias_initializer=tf.keras.initializers.Constant(median_age)  # Start near median
    )(shared)

    # Bin classification head for additional supervision
    bin_output = layers.Dense(
        NUM_BINS,
        activation='softmax',
        name='bin_output'
    )(shared)

    # Ensure float32 output for mixed precision compatibility
    if tf.keras.mixed_precision.global_policy().name == 'mixed_float16':
        age_output = layers.Activation('linear', dtype='float32', name='age_float32')(age_output)
        bin_output = layers.Activation('softmax', dtype='float32', name='bin_float32')(bin_output)

    model = models.Model(inputs=inputs, outputs=[age_output, bin_output], name='ECG_Age_Predictor')
    return model


class CNNLSTMModelFinal:
    """
    Complete CNN-LSTM model with multi-task head, Huber loss, and XGBoost ensemble.

    This class orchestrates:
    - CNN-LSTM model training with multi-task outputs
    - Feature extraction for XGBoost
    - Ensemble prediction combining both models
    - Saliency mask management for attention guidance
    """

    def __init__(self, input_shape=(1000, 12), median_age=50.0):
        self.input_shape = input_shape
        self.median_age = median_age

        # Model components
        self.model = None
        self.xgb_model = None
        self.feature_extractor = None
        self.saliency_mask = None

        # Loss configuration
        self.base_huber_loss = tf.keras.losses.Huber(delta=5.0)  # Robust to outliers

    def build_model(self, use_saliency_guidance=True):
        """Build and compile the multi-task CNN-LSTM model"""
        print("Building CNN-LSTM model with multi-task head...")

        # Create the model architecture
        self.model = build_model(self.input_shape, self.median_age)

        # Create feature extractor (extract features before final dense layers)
        shared_layer = None
        for layer in self.model.layers:
            if isinstance(layer, layers.GlobalAveragePooling1D):
                shared_layer = layer
                break

        if shared_layer is not None:
            self.feature_extractor = models.Model(
                inputs=self.model.input,
                outputs=shared_layer.output
            )
            print("✓ Feature extractor created for XGBoost ensemble")

        # Configure optimizer with gradient clipping
        optimizer = Adam(
            learning_rate=0.001,
            clipnorm=1.0,  # Gradient clipping for stability
            epsilon=1e-4   # Numerical stability
        )

        # Setup loss functions
        if use_saliency_guidance:
            age_loss = SaliencyGuidedLoss(self.base_huber_loss)
            print("✓ Saliency-guided loss wrapper applied")
        else:
            age_loss = self.base_huber_loss

        # Compile with multi-task configuration
        self.model.compile(
            optimizer=optimizer,
            loss={
                'age_output': age_loss,
                'bin_output': 'sparse_categorical_crossentropy'
            },
            loss_weights={
                'age_output': 1.0,  # Primary task
                'bin_output': 0.2   # Auxiliary task for calibration
            },
            metrics={
                'age_output': ['mae'],
                'bin_output': ['accuracy']
            },
            run_eagerly=False
        )

        print("✓ Model compiled successfully")
        print(f"  Architecture: Conv1D → BiLSTM → GlobalPool → [Age + Bin] heads")
        print(f"  Loss: Huber (δ=5) for age, SparseCategoricalCE for bins")
        print(f"  Parameters: {self.model.count_params():,}")

        return self.model

    def update_saliency_mask(self, new_mask):
        """Update saliency mask for attention guidance"""
        self.saliency_mask = new_mask
        print(f"Saliency mask updated: {new_mask.shape}, {np.mean(new_mask):.2f} fraction active")

    def evaluate_standalone(self, test_dataset, steps=None):
        """Evaluate CNN-LSTM model before XGBoost ensemble"""
        print("Evaluating CNN-LSTM standalone performance...")

        all_preds_age = []
        all_preds_bin = []
        all_labels_age = []
        all_labels_bin = []

        step_count = 0
        for X_batch, y_batch_dict, w_batch_dict in test_dataset:
            if steps and step_count >= steps:
                break

            model_outputs = self.model.predict(X_batch, verbose=0)
            age_preds = model_outputs[0].flatten()
            bin_preds = np.argmax(model_outputs[1], axis=1)

            all_preds_age.extend(age_preds)
            all_preds_bin.extend(bin_preds)
            all_labels_age.extend(y_batch_dict['age_output'].numpy())
            all_labels_bin.extend(y_batch_dict['bin_output'].numpy())

            step_count += 1

        # Compute comprehensive metrics
        y_true_age = np.array(all_labels_age)
        y_pred_age = np.array(all_preds_age)
        y_true_bin = np.array(all_labels_bin)
        y_pred_bin = np.array(all_preds_bin)

        # Age regression metrics
        mae = mean_absolute_error(y_true_age, y_pred_age)
        rmse = np.sqrt(mean_squared_error(y_true_age, y_pred_age))
        r2 = r2_score(y_true_age, y_pred_age)
        pearson_r, _ = pearsonr(y_true_age, y_pred_age)
        psnr = compute_psnr(y_true_age, y_pred_age)

        # Bin classification metrics
        bin_accuracy = np.mean(y_true_bin == y_pred_bin)

        results = {
            'mae': mae, 'rmse': rmse, 'r2': r2, 'pearson_r': pearson_r,
            'psnr': psnr, 'bin_accuracy': bin_accuracy, 'n_samples': len(y_true_age)
        }

        print(f"Standalone Results:")
        print(f"  Age: MAE={mae:.3f}y, RMSE={rmse:.3f}y, R²={r2:.3f}, PSNR={psnr:.1f}dB")
        print(f"  Bin: Accuracy={bin_accuracy:.3f} ({len(y_true_age):,} samples)")

        return results

    def extract_features(self, X):
        """Extract deep features for XGBoost ensemble"""
        if self.feature_extractor is None:
            raise ValueError("Feature extractor not available. Build model first.")
        return self.feature_extractor.predict(X, verbose=0)

    def train_xgboost(self, X_train, y_train, X_val, y_val, output_dir='./results'):
        """Train XGBoost using extracted CNN-LSTM features"""
        print("Training XGBoost ensemble component...")

        # Extract features using the trained CNN-LSTM
        print("Extracting features from CNN-LSTM...")
        train_features = self.extract_features(X_train)
        val_features = self.extract_features(X_val)

        print(f"Feature shape: {train_features.shape}")

        # XGBoost hyperparameters (tuned for age regression)
        xgb_params = {
            'n_estimators': 300,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,      # L1 regularization
            'reg_lambda': 1.0,     # L2 regularization
            'objective': 'reg:squarederror',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }

        # Try GPU acceleration for XGBoost
        gpu_detected = len(tf.config.experimental.list_physical_devices('GPU')) > 0
        if gpu_detected:
            try:
                xgb_params['tree_method'] = 'gpu_hist'
                xgb_params['gpu_id'] = 0
                print("✓ XGBoost GPU acceleration enabled")
            except:
                print("XGBoost GPU not available, using CPU")

        # Train XGBoost
        self.xgb_model = xgb.XGBRegressor(**xgb_params)

        self.xgb_model.fit(
            train_features, y_train,
            eval_set=[(val_features, y_val)],
            verbose=False
        )

        # Evaluate XGBoost standalone
        val_pred = self.xgb_model.predict(val_features)
        val_mae = mean_absolute_error(y_val, val_pred)
        val_r2 = r2_score(y_val, val_pred)

        print(f"✓ XGBoost trained: MAE={val_mae:.3f}y, R²={val_r2:.3f}")

        return val_mae, val_r2

    def predict_ensemble(self, X, cnn_weight=0.6, xgb_weight=0.4):
        """Generate ensemble predictions combining CNN-LSTM and XGBoost"""
        # CNN-LSTM predictions (use age output only)
        model_outputs = self.model.predict(X, verbose=0)
        cnn_pred = model_outputs[0].flatten()

        # XGBoost predictions on extracted features
        features = self.extract_features(X)
        xgb_pred = self.xgb_model.predict(features)

        # Weighted ensemble
        ensemble_pred = cnn_weight * cnn_pred + xgb_weight * xgb_pred

        # Clip to valid age range (only for final output, not during training)
        ensemble_pred_clipped = np.clip(ensemble_pred, 16, 85)

        return {
            'ensemble': ensemble_pred_clipped,
            'cnn_lstm': cnn_pred,
            'xgboost': xgb_pred
        }
