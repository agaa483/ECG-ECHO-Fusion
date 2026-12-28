"""CODE-15 dataset: HDF5 loading, patient-level splits and bin-balanced batches."""

import os

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import BIN_EDGES, NUM_BINS
from .metrics import age_to_bin_index
from .preprocessing import preprocess_ecg_optimal
from .saliency import apply_saliency_masking


class CODE15DatasetFinal:
    """
    CODE-15 dataset loader implementing all traveling fixes and optimizations.

    Key improvements:
    - HDF5 efficient loading
    - Patient-level stratified splits (no data leakage)
    - Train-only normalization statistics
    - 5-year bin equalization weights
    - Comprehensive data validation
    """

    def __init__(self, data_dir, metadata_path, target_sampling_rate=100):
        self.data_dir = data_dir
        self.metadata_path = metadata_path
        self.original_sampling_rate = 400  # CODE-15 native rate
        self.target_sampling_rate = target_sampling_rate

        print("Initializing CODE-15 dataset loader...")
        print(f"Data directory: {data_dir}")
        print(f"Metadata file: {metadata_path}")

        # Load and validate metadata CSV
        self.metadata = pd.read_csv(metadata_path)
        print(f"Available metadata columns: {list(self.metadata.columns)}")

        # Validate required columns exist
        required_cols = ['exam_id', 'age', 'patient_id', 'trace_file']
        missing_cols = [col for col in required_cols if col not in self.metadata.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in metadata: {missing_cols}")

        # Data cleaning and filtering
        print(f"Original dataset size: {len(self.metadata):,} records")

        # Remove invalid entries
        self.metadata = self.metadata.dropna(subset=['age', 'patient_id'])

        # Filter to target age range (16-85 years)
        age_mask = (self.metadata['age'] >= 16) & (self.metadata['age'] <= 85)
        self.metadata = self.metadata[age_mask]

        print(f"After filtering (age 16-85, no NaN): {len(self.metadata):,} records")
        print(f"Age range: {self.metadata['age'].min():.1f} - {self.metadata['age'].max():.1f} years")
        print(f"Unique patients: {self.metadata['patient_id'].nunique():,}")

        # Discover available HDF5 files
        self.hdf5_files = self._discover_hdf5_files()
        print(f"Found {len(self.hdf5_files)} HDF5 data files")

        # Initialize placeholders (computed during training)
        self.train_stats = None
        self.age_weight_by_exam_id = {}
        self.train_median_age = None

    def _discover_hdf5_files(self):
        """Discover and validate HDF5 files in the data directory"""
        hdf5_files = {}

        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        for file in os.listdir(self.data_dir):
            if file.endswith('.hdf5') and file.startswith('exams_part'):
                file_path = os.path.join(self.data_dir, file)
                hdf5_files[file] = file_path
                print(f"  Found HDF5 file: {file}")

        if not hdf5_files:
            raise FileNotFoundError("No HDF5 files found matching pattern 'exams_part*.hdf5'")

        return hdf5_files

    def _load_ecg_from_hdf5(self, trace_file, exam_id):
        """
        Load ECG data from HDF5 file.

        CODE-15 stores ECG data in HDF5 format for efficiency:
        - tracings: ECG data arrays [N, 4096, 12]
        - exam_id: Corresponding exam IDs [N]
        """
        if trace_file not in self.hdf5_files:
            return None

        try:
            with h5py.File(self.hdf5_files[trace_file], 'r') as f:
                # Load exam IDs and find the target exam
                exam_ids = f['exam_id'][:]
                tracings = f['tracings']

                # Find index for this specific exam_id
                exam_idx = np.where(exam_ids == exam_id)[0]
                if len(exam_idx) == 0:
                    return None

                # Load ECG data: shape should be (4096, 12) = 10.24s at 400Hz, 12 leads
                ecg_data = tracings[exam_idx[0]]

                # Validate data shape
                if ecg_data.shape != (4096, 12):
                    print(f"Warning: Unexpected ECG shape {ecg_data.shape} for exam {exam_id}")

                return ecg_data.astype(np.float32)

        except Exception as e:
            print(f"Error loading {trace_file}, exam {exam_id}: {str(e)}")
            return None

    def compute_train_normalization_stats(self, train_df, sample_size=1000):
        """
        Compute normalization statistics from TRAIN DATA ONLY.

        This is absolutely critical - using test/val data here would be data leakage!
        We sample from training data, preprocess without normalization, then compute
        per-lead mean/std statistics.
        """
        print(f"Computing normalization stats from {sample_size} TRAIN samples...")

        all_ecg_data = []
        collected = 0

        # Randomly sample from training data
        sampled_train = train_df.sample(min(sample_size, len(train_df)), random_state=42)

        for idx, row in sampled_train.iterrows():
            try:
                trace_file = row['trace_file']
                exam_id = row['exam_id']

                if trace_file in self.hdf5_files:
                    ecg_data = self._load_ecg_from_hdf5(trace_file, exam_id)
                    if ecg_data is not None:
                        # Preprocess WITHOUT normalization to get clean signals
                        ecg_processed = preprocess_ecg_optimal(ecg_data, train_stats=None)
                        all_ecg_data.append(ecg_processed)
                        collected += 1

                if collected >= sample_size:
                    break

            except Exception as e:
                continue

        if len(all_ecg_data) == 0:
            print("WARNING: No ECG data loaded for stats computation!")
            return {'mean': np.zeros(12), 'std': np.ones(12)}

        # Compute per-lead statistics across all timepoints
        all_data = np.vstack(all_ecg_data)  # Shape: (N*1000, 12)

        lead_means = np.mean(all_data, axis=0)  # Shape: (12,)
        lead_stds = np.std(all_data, axis=0)    # Shape: (12,)
        lead_stds = np.maximum(lead_stds, 1e-8)  # Prevent division by zero

        self.train_stats = {'mean': lead_means, 'std': lead_stds}

        print(f"✓ Computed stats from {collected} TRAIN samples")
        print(f"  Mean range: [{lead_means.min():.4f}, {lead_means.max():.4f}]")
        print(f"  Std range: [{lead_stds.min():.4f}, {lead_stds.max():.4f}]")

        return self.train_stats

    def compute_age_weights_from_train(self, train_df):
        """
        Compute 5-year bin equalization weights from TRAIN DATA ONLY.

        Instead of weighting individual ages (unstable), we group ages into 5-year bins
        and compute inverse frequency weights. This gives higher weights to rare age groups.
        """
        print("Computing 5-year bin equalization weights from TRAIN data...")

        train_ages = train_df['age'].values

        # Map ages to bin indices using our global function
        train_bins = np.array([age_to_bin_index(a) for a in train_ages])
        bincounts = np.bincount(train_bins, minlength=NUM_BINS)

        print(f"Bin counts per 5-year group: {bincounts}")

        # Compute inverse frequency weights, normalized to mean=1
        counts = np.maximum(bincounts, 1)  # Avoid division by zero
        w_per_bin = counts.mean() / counts  # Higher weight for rarer bins
        raw_weights = w_per_bin[train_bins]

        # Clip weights to reasonable range to prevent extreme values
        age_weights = np.clip(raw_weights, 0.5, 3.0)
        age_weights = age_weights / age_weights.mean()  # Normalize to mean=1

        print(f"Weight statistics: min={age_weights.min():.3f}, mean={age_weights.mean():.3f}, max={age_weights.max():.3f}")

        # Build efficient lookup dictionary by exam_id
        self.age_weight_by_exam_id = {}
        for i, (_, row) in enumerate(train_df.reset_index(drop=True).iterrows()):
            exam_id = row['exam_id']
            weight = age_weights[i]
            self.age_weight_by_exam_id[exam_id] = weight

        print(f"✓ Built weight lookup for {len(self.age_weight_by_exam_id):,} train exam_ids")

        # Store median age for model bias initialization
        self.train_median_age = float(np.median(train_ages))
        print(f"Train median age: {self.train_median_age:.1f} years")

        return self.age_weight_by_exam_id

    def prepare_stratified_patient_splits(self, test_size=0.15, val_size=0.05):
        """
        Create stratified patient-level splits to prevent data leakage.

        CRITICAL: We split by PATIENT, not by ECG record. This ensures that all
        ECGs from the same patient stay in the same split, preventing the model
        from memorizing patient-specific patterns.
        """
        print("Creating stratified patient-level splits...")

        # Get unique patients with their ages
        patient_data = self.metadata.groupby('patient_id').agg({
            'age': 'first'  # All records from same patient should have same age
        }).reset_index()

        print(f"Total unique patients: {len(patient_data):,}")

        # Clean patient data
        patient_data = patient_data.dropna(subset=['age'])
        patient_data = patient_data[(patient_data['age'] >= 16) & (patient_data['age'] <= 85)]
        print(f"Valid patients for splitting: {len(patient_data):,}")

        if len(patient_data) == 0:
            raise ValueError("No valid patients found after filtering!")

        # Create age groups for stratification (coarser than our 5-year bins)
        age_min = patient_data['age'].min()
        age_max = patient_data['age'].max()
        bin_start = int(np.floor(age_min / 10) * 10)  # 10-year groups for stratification
        bin_end = int(np.ceil(age_max / 10) * 10) + 10
        bins = list(range(bin_start, bin_end + 1, 10))

        age_groups = pd.cut(patient_data['age'], bins=bins, include_lowest=True, right=False)
        patient_data['age_group'] = age_groups

        # Handle NaN age groups
        if patient_data['age_group'].isna().any():
            patient_data['age_group_str'] = patient_data['age_group'].astype(str)
            age_group_labels = patient_data['age_group_str'].values
        else:
            age_group_labels = patient_data['age_group'].values

        print("Age group distribution for stratification:")
        print(pd.Series(age_group_labels).value_counts().sort_index())

        # Ensure all groups have enough samples for splitting
        age_group_counts = pd.Series(age_group_labels).value_counts()
        valid_groups = age_group_counts[age_group_counts >= 2].index
        if len(valid_groups) < len(age_group_counts):
            mask = pd.Series(age_group_labels).isin(valid_groups)
            patient_data = patient_data[mask].reset_index(drop=True)
            age_group_labels = age_group_labels[mask]

        unique_patients = patient_data['patient_id'].values

        # Two-stage stratified splitting
        # Stage 1: train+val vs test
        train_val_patients, test_patients = train_test_split(
            unique_patients,
            test_size=test_size,
            stratify=age_group_labels,
            random_state=42
        )

        # Stage 2: train vs val
        train_val_mask = patient_data['patient_id'].isin(train_val_patients)
        train_val_age_groups = age_group_labels[train_val_mask]

        train_patients, val_patients = train_test_split(
            train_val_patients,
            test_size=val_size/(1-test_size),  # Adjust for nested splitting
            stratify=train_val_age_groups,
            random_state=42
        )

        # Map patients back to ECG records
        train_data = self.metadata[self.metadata['patient_id'].isin(train_patients)]
        val_data = self.metadata[self.metadata['patient_id'].isin(val_patients)]
        test_data = self.metadata[self.metadata['patient_id'].isin(test_patients)]

        print(f"\nFinal splits:")
        print(f"  Train: {len(train_patients):,} patients, {len(train_data):,} ECG records")
        print(f"  Val:   {len(val_patients):,} patients, {len(val_data):,} ECG records")
        print(f"  Test:  {len(test_patients):,} patients, {len(test_data):,} ECG records")

        return train_data, val_data, test_data

    def create_weighted_data_generator(self, df, batch_size=32, shuffle=True, is_train=True, saliency_mask=None):
        """
        Create bin-balanced data generator with multi-task outputs and saliency masking.

        This is the heart of the training pipeline. Instead of random sampling, we ensure
        each batch contains representative samples from every age bin. This is much more
        complex than standard data generators but essential for good age prediction.

        Args:
            df: DataFrame with ECG records
            batch_size: Target batch size
            shuffle: Whether to shuffle data each epoch
            is_train: If True, apply age weights and saliency masking
            saliency_mask: Gradient-based attention mask for training augmentation
        """
        # Pre-filter valid data to avoid runtime failures
        print(f"Pre-filtering {len(df):,} records for data generator...")
        valid_data = []

        for idx, row in df.iterrows():
            try:
                trace_file = row['trace_file']
                exam_id = row['exam_id']

                if trace_file in self.hdf5_files:
                    # Quick validation that ECG can be loaded
                    ecg_data = self._load_ecg_from_hdf5(trace_file, exam_id)
                    if ecg_data is not None:
                        # Get sample weight
                        if is_train and exam_id in self.age_weight_by_exam_id:
                            weight = self.age_weight_by_exam_id[exam_id]
                        else:
                            weight = 1.0

                        valid_data.append({
                            'exam_id': exam_id,
                            'row': row,
                            'weight': weight
                        })
            except:
                continue

        print(f"✓ Found {len(valid_data):,} valid records ({100*len(valid_data)/len(df):.1f}% success rate)")

        # Partition data into bins for balanced sampling
        buckets = [[] for _ in range(NUM_BINS)]
        for item in valid_data:
            age = item['row']['age']
            bin_idx = age_to_bin_index(age)
            if 0 <= bin_idx < NUM_BINS:
                buckets[bin_idx].append(item)

        # Print bin distribution
        bin_counts = [len(bucket) for bucket in buckets]
        print(f"Bin distribution: {bin_counts}")
        for i, count in enumerate(bin_counts):
            if count > 0:
                age_range = f"{BIN_EDGES[i]:.0f}-{BIN_EDGES[i+1]:.0f}"
                print(f"  Bin {i:2d} ({age_range} years): {count:4d} samples")

        def generator():
            """Inner generator function that yields infinite batches"""
            while True:
                # Create fresh bucket copies for each epoch
                bucket_copies = [bucket.copy() for bucket in buckets]
                if shuffle:
                    for bucket in bucket_copies:
                        np.random.shuffle(bucket)

                # Generate balanced batches until buckets are exhausted
                while any(len(bucket) > 0 for bucket in bucket_copies):
                    batch_ecgs = []
                    batch_ages = []
                    batch_bins = []
                    batch_weights = []

                    # Determine samples per bin for this batch
                    base_per_bin = max(1, batch_size // NUM_BINS)
                    remainder = batch_size - (base_per_bin * NUM_BINS)

                    # Distribute remainder among first few bins
                    for bin_idx in range(NUM_BINS):
                        samples_needed = base_per_bin + (1 if bin_idx < remainder else 0)

                        for _ in range(samples_needed):
                            # Try to get sample from current bin
                            if len(bucket_copies[bin_idx]) > 0:
                                item = bucket_copies[bin_idx].pop(0)
                            else:
                                # Sample with replacement if bin is empty
                                if len(buckets[bin_idx]) > 0:
                                    item = np.random.choice(buckets[bin_idx])
                                else:
                                    continue  # Skip if bin has no samples at all

                            try:
                                row = item['row']
                                exam_id = item['exam_id']
                                trace_file = row['trace_file']

                                # Load and preprocess ECG
                                ecg_data = self._load_ecg_from_hdf5(trace_file, exam_id)
                                if ecg_data is not None:
                                    ecg_processed = preprocess_ecg_optimal(ecg_data, self.train_stats)

                                    y_age = row['age']
                                    y_bin = age_to_bin_index(y_age)

                                    batch_ecgs.append(ecg_processed)
                                    batch_ages.append(y_age)
                                    batch_bins.append(y_bin)
                                    batch_weights.append(item['weight'])
                            except:
                                continue

                    # Yield complete batch
                    if len(batch_ecgs) == batch_size:
                        batch_ecgs_array = np.array(batch_ecgs)

                        # Apply saliency masking for training data
                        if is_train and saliency_mask is not None:
                            batch_ecgs_array = apply_saliency_masking(batch_ecgs_array, saliency_mask)

                        # Multi-task output format
                        yield (
                            tf.cast(batch_ecgs_array, tf.float32),
                            {
                                'age_output': tf.cast(np.array(batch_ages), tf.float32),
                                'bin_output': tf.cast(np.array(batch_bins), tf.int32)
                            },
                            {
                                'age_output': tf.cast(np.array(batch_weights), tf.float32),
                                'bin_output': tf.ones((len(batch_bins),), dtype=tf.float32)
                            }
                        )

        return generator, len(valid_data)
