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
import time
import json
from PIL import Image
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.utils import shuffle as sk_shuffle
from ml_model import QRClassifier, QRAutoencoder
import albumentations as A

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def load_dataset(data_dir, img_size=64):
    proper_dir = os.path.join(data_dir, 'proper')
    malicious_dir = os.path.join(data_dir, 'malicious')
    if not (os.path.isdir(proper_dir) and os.path.isdir(malicious_dir)):
        print(f"[Error] Dataset folders not found: {proper_dir}, {malicious_dir}")
        sys.exit(1)
    X = []
    y = []
    paths = []
    for label, folder in [(0, proper_dir), (1, malicious_dir)]:
        files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if len(files) < 5:
            print(f"[Error] Not enough images in {folder} (found {len(files)})")
            sys.exit(1)
        count = 0
        for fname in files:
            fpath = os.path.join(folder, fname)
            try:
                img = Image.open(fpath).convert('RGB').resize((img_size, img_size), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                X.append(arr)
                y.append(label)
                paths.append(fpath)
                count += 1
            except Exception as e:
                print(f"[Warning] Skipping corrupt file: {fpath} ({e})")
        print(f"[Data] {'proper' if label==0 else 'malicious'}: {count:4d} images loaded (label={label})")
    X = np.stack(X)
    y = np.array(y, dtype=np.int32)
    print(f"[Data] Total: {len(y)} images | Valid={np.sum(y==0)} | Malicious={np.sum(y==1)}")
    return X, y, paths

def get_augmentation_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=10, p=0.4),
        A.GaussNoise(var_limit=(5, 20), p=0.3),
        A.RandomBrightnessContrast(p=0.4),
        A.GaussianBlur(blur_limit=3, p=0.2),
        A.CoarseDropout(max_holes=4, max_height=6, max_width=6, p=0.3)
    ])

def augment_dataset(X, y, factor=2):
    aug = get_augmentation_pipeline()
    X_aug = []
    y_aug = []
    for i in range(len(X)):
        X_aug.append(X[i])
        y_aug.append(y[i])
        for _ in range(factor):
            img = (X[i] * 255).astype(np.uint8)
            augmented = aug(image=img)['image']
            X_aug.append(augmented.astype(np.float32) / 255.0)
            y_aug.append(y[i])
    X_aug = np.stack(X_aug)
    y_aug = np.array(y_aug, dtype=np.int32)
    X_aug, y_aug = sk_shuffle(X_aug, y_aug, random_state=42)
    print(f"[Augment] Dataset expanded: {len(X)} → {len(X_aug)} images")
    return X_aug, y_aug

def plot_and_save_history(history, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    acc = history.get('accuracy', [])
    val_acc = history.get('val_accuracy', [])
    loss = history.get('loss', [])
    val_loss = history.get('val_loss', [])
    plt.figure(figsize=(8, 6))
    plt.subplot(2, 1, 1)
    plt.plot(acc, label='Train Acc')
    plt.plot(val_acc, label='Val Acc')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(loss, label='Train Loss')
    plt.plot(val_loss, label='Val Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def self_test(model_dir, data_dir):
    print("\n==================================================")
    print("  SELF-TEST")
    print("==================================================")
    passed = 0
    try:
        pipeline = __import__('ml_model').QRMLPipeline(model_dir)
        if not pipeline.trained:
            print("  [FAIL] Test 1: Models failed to load")
        else:
            print("  [PASS] Test 1: Models loaded successfully")
            passed += 1
    except Exception as e:
        print(f"  [FAIL] Test 1: {e}")
        pipeline = None
    # Test 2: proper image → 'valid'
    try:
        proper_dir = os.path.join(data_dir, 'proper')
        files = [f for f in os.listdir(proper_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        img_path = os.path.join(proper_dir, files[0])
        res = pipeline.predict(img_path, decoded_text=None, save_gradcam=False)
        if res['final_label'] == 'valid':
            print(f"  [PASS] Test 2: proper image → 'valid' (confidence={res['ensemble_score']:.3f})")
            passed += 1
        else:
            print(f"  [FAIL] Test 2: proper image misclassified ({res['final_label']})")
    except Exception as e:
        print(f"  [FAIL] Test 2: {e}")
    # Test 3: malicious image → 'malicious'
    try:
        malicious_dir = os.path.join(data_dir, 'malicious')
        files = [f for f in os.listdir(malicious_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        img_path = os.path.join(malicious_dir, files[0])
        res = pipeline.predict(img_path, decoded_text=None, save_gradcam=False)
        if res['final_label'] == 'malicious':
            print(f"  [PASS] Test 3: malicious image → 'malicious' (confidence={res['ensemble_score']:.3f})")
            passed += 1
        else:
            print(f"  [FAIL] Test 3: malicious image misclassified ({res['final_label']})")
    except Exception as e:
        print(f"  [FAIL] Test 3: {e}")
    # Test 4: blank white image
    try:
        blank = np.ones((64, 64, 3), dtype=np.float32)
        res = pipeline.predict(blank, decoded_text=None, save_gradcam=False)
        print("  [PASS] Test 4: Blank image handled safely")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] Test 4: {e}")
    print(f"  Result: {passed}/4 tests passed")
    print("==================================================")

def main():
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('--data-dir', default='./qr_image')
        parser.add_argument('--model-dir', default='./models')
        parser.add_argument('--epochs', type=int, default=30)
        parser.add_argument('--batch-size', type=int, default=8)
        parser.add_argument('--augment-factor', type=int, default=2)
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--no-autoencoder', action='store_true')
        args = parser.parse_args()

        seed_everything(args.seed)
        os.makedirs(args.model_dir, exist_ok=True)
        os.makedirs('./outputs/plots', exist_ok=True)
        os.makedirs('./outputs/gradcam', exist_ok=True)

        print("="*50)
        print("  QR CODE ML CLASSIFIER — TRAINING")
        print("="*50)
        X, y, paths = load_dataset(args.data_dir, img_size=64)
        # Stratified 70/15/15 split
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=args.seed)
        train_idx, temp_idx = next(sss.split(X, y))
        X_train, y_train = X[train_idx], y[train_idx]
        X_temp, y_temp = X[temp_idx], y[temp_idx]
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
        val_idx, test_idx = next(sss2.split(X_temp, y_temp))
        X_val, y_val = X_temp[val_idx], y_temp[val_idx]
        X_test, y_test = X_temp[test_idx], y_temp[test_idx]
        split_indices = {
            'train': train_idx.tolist(),
            'val': (temp_idx[val_idx]).tolist(),
            'test': (temp_idx[test_idx]).tolist()
        }
        with open(os.path.join(args.model_dir, 'splits.json'), 'w') as f:
            json.dump(split_indices, f, indent=2)
        print(f"[Split] Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
        # Augment train set
        X_train_aug, y_train_aug = augment_dataset(X_train, y_train, factor=args.augment_factor)
        # Build and train classifier
        clf = QRClassifier()
        clf.build_model()
        t0 = time.time()
        print(f"\n[Phase 1] Training head only (10 epochs, base frozen)...")
        history = clf.train(X_train_aug, y_train_aug, X_val, y_val, epochs=args.epochs, batch_size=args.batch_size)
        clf.save(args.model_dir)
        plot_and_save_history(history, './outputs/plots/training_history.png')
        val_preds = clf.model.predict(X_val, verbose=0)
        val_acc = np.mean((val_preds.flatten() > clf.threshold) == y_val)
        print(f"[Classifier] Saved to {args.model_dir}/")
        print(f"[Classifier] Validation Accuracy: {val_acc*100:.2f}%")
        # Autoencoder
        if not args.no_autoencoder:
            print(f"\n[Autoencoder] Training on proper images only (48×48 grayscale)...")
            proper_idx = np.where(y == 0)[0]
            X_proper = []
            for i in proper_idx:
                img = X[i]
                img_gray = Image.fromarray((img*255).astype(np.uint8)).convert('L').resize((48,48), Image.BILINEAR)
                arr = np.asarray(img_gray, dtype=np.float32) / 255.0
                arr = arr.reshape((48,48,1))
                X_proper.append(arr)
            X_proper = np.stack(X_proper)
            ae = QRAutoencoder()
            ae.build()
            ae.train(X_proper, epochs=20, batch_size=args.batch_size)
            ae.save(args.model_dir)
        t1 = time.time()
        print(f"\n[Done] Training time: {(t1-t0)/60:.1f} minutes")
        print(f"[Done] Models → {args.model_dir}/ | Plots → ./outputs/plots/")
        self_test(args.model_dir, args.data_dir)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
