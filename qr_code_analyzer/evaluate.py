import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, cohen_kappa_score, matthews_corrcoef, classification_report, roc_curve, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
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
splits_path = 'splits.json'
outputs_dir = 'outputs'
os.makedirs(outputs_dir, exist_ok=True)

# Load splits
with open(splits_path, 'r') as f:
    splits = json.load(f)

# Load images and labels
proper_imgs, proper_labels = load_images(proper_dir, label=0)
mal_imgs, mal_labels = load_images(malicious_dir, label=1)
images = proper_imgs + mal_imgs
labels = np.array(proper_labels + mal_labels)

# Test set
x_test = [images[i] for i in splits['test_idx']]
y_test = labels[splits['test_idx']]
x_test = np.array([preprocess_image(img) for img in x_test])

# Load models
logger.log('Loading models...')
classifier = QRClassifier(os.path.join(model_dir, 'qr_classifier.h5'))
autoencoder = QRAutoencoder()
autoencoder.model.load_weights(os.path.join(model_dir, 'qr_autoencoder.h5'))
with open(os.path.join(model_dir, 'autoencoder_threshold.txt')) as f:
    autoencoder.threshold = float(f.read())

# Predict
y_pred = []
y_prob = []
anomaly_flags = []
recon_errors = []
for img in x_test:
    result = classifier.predict(img)
    y_prob.append(result['confidence'])
    y_pred.append(1 if result['confidence'] > 0.5 else 0)
    err = autoencoder.reconstruction_error(img)
    recon_errors.append(err)
    anomaly_flags.append(autoencoder.is_anomaly(img))

# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
kappa = cohen_kappa_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

logger.log(f"Accuracy: {acc:.4f}")
logger.log(f"Precision: {prec:.4f}")
logger.log(f"Recall: {rec:.4f}")
logger.log(f"F1-Score: {f1:.4f}")
logger.log(f"AUC-ROC: {auc:.4f}")
logger.log(f"Cohen's Kappa: {kappa:.4f}")
logger.log(f"MCC: {mcc:.4f}")

# Save metrics
with open(os.path.join(outputs_dir, 'classification_report.json'), 'w') as f:
    json.dump(report, f, indent=2)
with open(os.path.join(outputs_dir, 'report.txt'), 'w') as f:
    f.write(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1-Score: {f1:.4f}\nAUC-ROC: {auc:.4f}\nCohen's Kappa: {kappa:.4f}\nMCC: {mcc:.4f}\n")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig(os.path.join(outputs_dir, 'confusion_matrix.png'))
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure()
plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig(os.path.join(outputs_dir, 'roc_curve.png'))
plt.close()

# Precision-Recall curve
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
plt.figure()
plt.plot(rec_curve, prec_curve)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.savefig(os.path.join(outputs_dir, 'precision_recall_curve.png'))
plt.close()

# Reconstruction error distribution
plt.figure()
sns.histplot([recon_errors[i] for i in range(len(y_test)) if y_test[i]==0], color='g', label='Proper', kde=True)
sns.histplot([recon_errors[i] for i in range(len(y_test)) if y_test[i]==1], color='r', label='Malicious', kde=True)
plt.title('Autoencoder Reconstruction Error Distribution')
plt.xlabel('Reconstruction Error')
plt.legend()
plt.savefig(os.path.join(outputs_dir, 'reconstruction_error_dist.png'))
plt.close()

logger.log('Evaluation complete. Metrics and plots saved.')
