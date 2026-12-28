"""
Train the CNN-BiLSTM ECG age model on CODE-15, then evaluate the ensemble.

NOTE: CODE15AgePredictorFinal.train() is incomplete (see predictor.py), so this
stops with NotImplementedError until the training loop is restored.

Usage:
    python -m ecg_echo_fusion.ecg.train --data-dir data/code15 --meta data/code15/exams.csv
"""

import argparse

from .config import configure_gpu, set_seeds
from .predictor import CODE15AgePredictorFinal


def main():
    parser = argparse.ArgumentParser(description="Train the CODE-15 ECG age model")
    parser.add_argument("--data-dir", required=True, help="Directory with exams_part*.hdf5")
    parser.add_argument("--meta", required=True, help="Path to exams.csv")
    parser.add_argument("--out", default="outputs/ecg")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=24, help="Keep above the number of age bins")
    parser.add_argument("--xgb-samples", type=int, default=5000)
    parser.add_argument("--saliency-update-frequency", type=int, default=10)
    args = parser.parse_args()

    set_seeds()
    configure_gpu()

    predictor = CODE15AgePredictorFinal(args.data_dir, args.meta, args.out)
    _, (_, _, test_df), standalone = predictor.train(
        epochs=args.epochs,
        batch_size=args.batch,
        xgb_samples=args.xgb_samples,
        use_saliency_guidance=True,
        saliency_update_frequency=args.saliency_update_frequency,
    )
    results = predictor.evaluate_comprehensive(test_df)

    print(f"\nStandalone CNN-LSTM: MAE={standalone['mae']:.3f}y, R²={standalone['r2']:.3f}")
    for name, m in results.items():
        print(f"{name}: MAE={m['overall_mae']:.3f}y, RMSE={m['overall_rmse']:.3f}y, R²={m['overall_r2']:.3f}")
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
