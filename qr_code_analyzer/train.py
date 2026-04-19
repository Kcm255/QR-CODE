import os
import json
import numpy as np
import tensorflow as tf
import albumentations as A
from sklearn.model_selection import StratifiedShuffleSplit
from ml_model import QRClassifier, QRAutoencoder
from data_loader import load_images
from image_processor import preprocess_image
from logger import Logger

logger = Logger()

# Paths
data_dir = os.path.join('..', 'qr_image')
proper_dir = os.path.join(data_dir, 'proper')
malicious_dir = os.path.join(data_dir, 'malicious')
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)
splits_path = 'splits.json'

# Load images and labels
logger.log('Loading images...')
proper_imgs, proper_labels = load_images(proper_dir, label=0)
mal_imgs, mal_labels = load_images(malicious_dir, label=1)
images = proper_imgs + mal_imgs
labels = proper_labels + mal_labels
labels = np.array(labels)

# Stratified split
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
for train_val_idx, test_idx in sss.split(images, labels):
    train_val_imgs = [images[i] for i in train_val_idx]
    train_val_labels = labels[train_val_idx]
    test_imgs = [images[i] for i in test_idx]
    test_labels = labels[test_idx]

sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)  # 0.1765*0.7 ≈ 0.1235, so 70/15/15
for train_idx, val_idx in sss2.split(train_val_imgs, train_val_labels):
    train_imgs = [train_val_imgs[i] for i in train_idx]
    train_labels = train_val_labels[train_idx]
    val_imgs = [train_val_imgs[i] for i in val_idx]
    val_labels = train_val_labels[val_idx]

# Save splits for reproducibility
with open(splits_path, 'w') as f:
    json.dump({
        'train_idx': train_idx.tolist(),
        'val_idx': val_idx.tolist(),
        'test_idx': test_idx.tolist()
    }, f)

# Augmentation pipeline
augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.Rotate(limit=15, p=0.5),
    A.GaussNoise(var_limit=(10, 50), p=0.4),
    A.GaussianBlur(blur_limit=3, p=0.3),
    A.RandomBrightnessContrast(p=0.4),
    A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3),
    A.CLAHE(p=0.2),
    A.ImageCompression(quality_lower=75, quality_upper=100, p=0.3),
])

def augment(img):
    return augmentation(image=img)['image']

# Preprocess and augment
logger.log('Preprocessing and augmenting images...')
def preprocess_and_augment(imgs, augment_fn=None):
    processed = []
    for img in imgs:
        img = preprocess_image(img)
        if augment_fn:
            img = augment_fn(img)
        processed.append(img)
    return np.array(processed)

x_train = preprocess_and_augment(train_imgs, augment_fn=augment)
x_val = preprocess_and_augment(val_imgs)
x_test = preprocess_and_augment(test_imgs)
y_train = np.array(train_labels)
y_val = np.array(val_labels)
y_test = np.array(test_labels)

# Build tf.data datasets
def make_dataset(x, y, batch_size=32, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(x))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(x_train, y_train)
val_ds = make_dataset(x_val, y_val, shuffle=False)
test_ds = make_dataset(x_test, y_test, shuffle=False)

# Compute class weights
def compute_class_weights(y):
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return dict(zip(classes, weights))

class_weights = compute_class_weights(y_train)

# Train classifier
logger.log('Training EfficientNet classifier...')
classifier = QRClassifier()
classifier.train(train_ds, val_ds, class_weights=class_weights)
classifier.save(os.path.join(model_dir, 'qr_classifier.h5'))

# Train autoencoder
logger.log('Training autoencoder on proper images...')
autoencoder = QRAutoencoder()
autoencoder.train([preprocess_image(img) for img in proper_imgs])
autoencoder.set_threshold([preprocess_image(img) for img in proper_imgs])

# Save autoencoder
autoencoder.model.save(os.path.join(model_dir, 'qr_autoencoder.h5'))
with open(os.path.join(model_dir, 'autoencoder_threshold.txt'), 'w') as f:
    f.write(str(autoencoder.threshold))

logger.log('Training complete. Models saved.')
