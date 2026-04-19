import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

import numpy as np
import random
import argparse
import sys
import json
from ml_model import QRMLPipeline
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix, average_precision_score,
    roc_curve, precision_recall_curve
)
import datetime

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def compute_metrics(y_true, y_pred_proba, threshold=0.5):
    y_pred = (np.array(y_pred_proba) > threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_roc = roc_auc_score(y_true, y_pred_proba)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4),
        'auc_roc': round(auc_roc, 4),
        'mcc': round(mcc, 4),
        'cohen_kappa': round(kappa, 4),
        'confusion_matrix': cm
    }

def plot_confusion_matrix(cm, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    labels = ['Valid', 'Malicious']
    cm = np.array(cm)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=labels, yticklabels=labels)
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Oranges', ax=axes[1], xticklabels=labels, yticklabels=labels)
    axes[1].set_title('Normalized Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("[Plots] confusion_matrix.png ✓")

def plot_roc_curve(y_true, y_pred_proba, auc_score, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'AUC = {auc_score:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    # Mark operating point
    idx = np.argmin(np.abs(thresholds - 0.5))
    plt.scatter(fpr[idx], tpr[idx], color='red', label='Threshold=0.5')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'roc_curve.png'), dpi=150)
    plt.close()
    print("[Plots] roc_curve.png ✓")

def plot_pr_curve(y_true, y_pred_proba, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'AP = {ap:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'pr_curve.png'), dpi=150)
    plt.close()
    print("[Plots] pr_curve.png ✓")

def plot_reconstruction_errors(autoencoder, proper_images_48, malicious_images_48, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    proper_errs = [autoencoder.reconstruction_error(img) for img in proper_images_48]
    malicious_errs = [autoencoder.reconstruction_error(img) for img in malicious_images_48]
    threshold = autoencoder.threshold
    plt.figure(figsize=(7, 5))
    plt.hist(proper_errs, bins=30, alpha=0.6, color='blue', label='Proper')
    plt.hist(malicious_errs, bins=30, alpha=0.6, color='red', label='Malicious')
    plt.axvline(threshold, color='k', linestyle='dashed', label='Threshold')
    plt.xlabel('Reconstruction Error (MSE)')
    plt.ylabel('Count')
    plt.title('Autoencoder Reconstruction Errors')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'reconstruction_errors.png'), dpi=150)
    plt.close()
    print("[Plots] reconstruction_errors.png ✓")

def print_summary_table(metrics):
    print("\n┌──────────────────────────────────────┐")
    print("│      QR CLASSIFIER — RESULTS         │")
    print("├──────────────────────┬───────────────┤")
    print(f"│ Accuracy             │  {metrics['accuracy']*100:6.2f}%      │")
    print(f"│ AUC-ROC              │  {metrics['auc_roc']:.4f}       │")
    print(f"│ F1-Score             │  {metrics['f1_score']:.4f}       │")
    print(f"│ Precision            │  {metrics['precision']:.4f}       │")
    print(f"│ Recall               │  {metrics['recall']:.4f}       │")
    print(f"│ MCC                  │  {metrics['mcc']:.4f}       │")
    print(f"│ Cohen's Kappa        │  {metrics['cohen_kappa']:.4f}       │")
    print("└──────────────────────┴───────────────┘\n")

def save_reports(metrics, output_dir):
    os.makedirs(os.path.join(output_dir, 'reports'), exist_ok=True)
    report_json = os.path.join(output_dir, 'reports', 'classification_report.json')
    report_txt = os.path.join(output_dir, 'reports', 'report.txt')
    with open(report_json, 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(report_txt, 'w') as f:
        f.write(f"QR Classifier Report\nTimestamp: {datetime.datetime.now()}\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print("[Reports] classification_report.json ✓")
    print("[Reports] report.txt ✓")

def main():
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('--model-dir', default='./models')
        parser.add_argument('--data-dir', default='./qr_image')
        parser.add_argument('--output-dir', default='./outputs')
        parser.add_argument('--seed', type=int, default=42)
        args = parser.parse_args()
        seed_everything(args.seed)
        pipeline = QRMLPipeline(args.model_dir)
        if not pipeline.trained:
            print("[Error] Models not trained. Run: python train.py")
            sys.exit(1)
        print("[Pipeline] Models loaded successfully.")
        # Load dataset
        proper_dir = os.path.join(args.data_dir, 'proper')
        malicious_dir = os.path.join(args.data_dir, 'malicious')
        X = []
        y = []
        paths = []
        for label, folder in [(0, proper_dir), (1, malicious_dir)]:
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            for fname in files:
                fpath = os.path.join(folder, fname)
                try:
                    img = Image.open(fpath).convert('RGB').resize((64, 64), Image.BILINEAR)
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    X.append(arr)
                    y.append(label)
                    paths.append(fpath)
                except Exception:
                    continue
        X = np.stack(X)
        y = np.array(y, dtype=np.int32)
        # Use only test split
        with open(os.path.join(args.model_dir, 'splits.json'), 'r') as f:
            splits = json.load(f)
        test_idx = splits['test']
        X_test = X[test_idx]
        y_test = y[test_idx]
        paths_test = [paths[i] for i in test_idx]
        print(f"[Eval] Running inference on {len(X_test)} test images...")
        from tqdm import tqdm
        y_pred_proba = []
        y_true = []
        for i in tqdm(range(len(X_test))):
            img = X_test[i]
            res = pipeline.predict(img, decoded_text=None, save_gradcam=False)
            y_pred_proba.append(res['ensemble_score'])
            y_true.append(y_test[i])
        metrics = compute_metrics(y_true, y_pred_proba, threshold=0.5)
        plot_confusion_matrix(metrics['confusion_matrix'], args.output_dir)
        plot_roc_curve(y_true, y_pred_proba, metrics['auc_roc'], args.output_dir)
        plot_pr_curve(y_true, y_pred_proba, args.output_dir)
        # Autoencoder error plot
        proper_idx = [i for i in range(len(y)) if y[i] == 0]
        malicious_idx = [i for i in range(len(y)) if y[i] == 1]
        X_proper_48 = []
        for i in proper_idx:
            img = X[i]
            img_gray = Image.fromarray((img*255).astype(np.uint8)).convert('L').resize((48,48), Image.BILINEAR)
            arr = np.asarray(img_gray, dtype=np.float32) / 255.0
            arr = arr.reshape((48,48,1))
            X_proper_48.append(arr)
        X_mal_48 = []
        for i in malicious_idx:
            img = X[i]
            img_gray = Image.fromarray((img*255).astype(np.uint8)).convert('L').resize((48,48), Image.BILINEAR)
            arr = np.asarray(img_gray, dtype=np.float32) / 255.0
            arr = arr.reshape((48,48,1))
            X_mal_48.append(arr)
        plot_reconstruction_errors(pipeline.autoencoder, X_proper_48, X_mal_48, args.output_dir)
        save_reports(metrics, args.output_dir)
        print_summary_table(metrics)
        print("Evaluation complete. Reports saved to ./outputs/reports/")
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
