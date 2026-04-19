import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '4'
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

import numpy as np
import json
import cv2
from tensorflow.keras import layers, models, regularizers, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.metrics import AUC, Precision, Recall
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
import time

class QRClassifier:
    def __init__(self, input_shape=(64, 64, 3)):
        self.model = None
        self.history = None
        self.threshold = 0.5
        self.input_shape = input_shape

    def build_model(self):
        inp = layers.Input(shape=self.input_shape)
        base = MobileNetV3Small(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape,
            alpha=1.0,
            minimalistic=True
        )
        base.trainable = False
        x = base(inp)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.3)(x)
        out = layers.Dense(1, activation='sigmoid')(x)
        self.model = models.Model(inputs=inp, outputs=out)
        self.model.compile(
            optimizer=optimizers.Adam(1e-3),
            loss='binary_crossentropy',
            metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
        )
        self.base_model = base

    def train(self, X_train, y_train, X_val, y_val, epochs=30, batch_size=8):
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weight_dict = {i: w for i, w in enumerate(class_weights)}
        cb1 = [
            callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)
        ]
        # Phase 1: base frozen
        self.base_model.trainable = False
        self.model.compile(
            optimizer=optimizers.Adam(1e-3),
            loss='binary_crossentropy',
            metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
        )
        hist1 = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=10,
            batch_size=batch_size,
            class_weight=class_weight_dict,
            callbacks=cb1,
            verbose=2
        )
        # Phase 2: fine-tune last 10 layers
        self.base_model.trainable = True
        for layer in self.base_model.layers[:-10]:
            layer.trainable = False
        self.model.compile(
            optimizer=optimizers.Adam(1e-5),
            loss='binary_crossentropy',
            metrics=['accuracy', AUC(name='auc'), Precision(name='precision'), Recall(name='recall')]
        )
        cb2 = [
            callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)
        ]
        hist2 = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs-10,
            batch_size=batch_size,
            class_weight=class_weight_dict,
            callbacks=cb2,
            verbose=2
        )
        # Merge histories
        merged = {}
        for k in hist1.history:
            merged[k] = hist1.history[k] + hist2.history[k]
        self.history = merged
        return merged

    def predict(self, image_array, return_gradcam=False):
        arr = np.asarray(image_array, dtype=np.float32)
        arr = arr.reshape((1, 64, 64, 3))
        proba = float(self.model.predict(arr, verbose=0)[0, 0])
        label = 'malicious' if proba > self.threshold else 'valid'
        gradcam = None
        if return_gradcam:
            gradcam = self.compute_gradcam(image_array)
        return {'label': label, 'confidence': proba, 'gradcam': gradcam}

    def compute_gradcam(self, image_array):
        arr = np.asarray(image_array, dtype=np.float32)
        arr = arr.reshape((1, 64, 64, 3))
        last_conv = None
        for layer in reversed(self.model.layers):
            if isinstance(layer, layers.Conv2D):
                last_conv = layer.name
                break
        if last_conv is None:
            return None
        grad_model = models.Model(
            [self.model.inputs], [self.model.get_layer(last_conv).output, self.model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(arr)
            loss = predictions[:, 0]
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(1, 2))
        conv_outputs = conv_outputs[0]
        pooled_grads = pooled_grads[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap.numpy()
        if np.max(heatmap) != 0:
            heatmap /= np.max(heatmap)
        heatmap = cv2.resize(heatmap, (64, 64))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        img = np.uint8(np.clip(image_array * 255, 0, 255))
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        return overlay

    def save(self, directory='./models'):
        os.makedirs(directory, exist_ok=True)
        model_path = os.path.join(directory, 'qr_classifier.h5')
        meta_path = os.path.join(directory, 'qr_classifier_meta.json')
        self.model.save(model_path)
        meta = {
            'threshold': float(self.threshold),
            'input_shape': list(self.input_shape)
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

    def load(self, directory='./models'):
        model_path = os.path.join(directory, 'qr_classifier.h5')
        meta_path = os.path.join(directory, 'qr_classifier_meta.json')
        if not (os.path.exists(model_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("Run python train.py first.")
        self.model = models.load_model(model_path, compile=False)
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        self.threshold = float(meta.get('threshold', 0.5))
        self.input_shape = tuple(meta.get('input_shape', (64, 64, 3)))
        self.base_model = None
        for layer in self.model.layers:
            # MobileNetV3Small is not a type, so check by class name or config
            if hasattr(layer, 'name') and 'mobilenetv3' in layer.name.lower():
                self.base_model = layer
                break

class QRAutoencoder:
    def __init__(self, input_shape=(48, 48, 1)):
        self.model = None
        self.threshold = None
        self.input_shape = input_shape

    def build(self):
        inp = layers.Input(shape=self.input_shape)
        x = layers.Conv2D(8, 3, padding='same', activation='relu')(inp)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(4, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(4, 3, padding='same', activation='relu')(x)
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(8, 3, padding='same', activation='relu')(x)
        x = layers.UpSampling2D(2)(x)
        out = layers.Conv2D(1, 3, padding='same', activation='sigmoid')(x)
        self.model = models.Model(inputs=inp, outputs=out)
        self.model.compile(optimizer=optimizers.Adam(1e-3), loss='mse')

    def train(self, proper_images, epochs=20, batch_size=8):
        cb = [
            callbacks.EarlyStopping(patience=4, restore_best_weights=True)
        ]
        self.model.fit(
            proper_images, proper_images,
            validation_split=0.1,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=cb,
            verbose=2
        )
        self.set_threshold(proper_images)

    def set_threshold(self, proper_images, percentile=95):
        preds = self.model.predict(proper_images, verbose=0)
        errors = np.mean((proper_images - preds) ** 2, axis=(1, 2, 3))
        self.threshold = float(np.percentile(errors, percentile))
        print(f"[Autoencoder] Threshold set at {self.threshold:.6f} (95th percentile)")

    def reconstruction_error(self, image_array):
        arr = np.asarray(image_array, dtype=np.float32).reshape((1, 48, 48, 1))
        pred = self.model.predict(arr, verbose=0)
        err = np.mean((arr - pred) ** 2)
        return float(err)

    def is_anomaly(self, image_array):
        err = self.reconstruction_error(image_array)
        return err > self.threshold

    def save(self, directory='./models'):
        os.makedirs(directory, exist_ok=True)
        model_path = os.path.join(directory, 'qr_autoencoder.h5')
        meta_path = os.path.join(directory, 'qr_autoencoder_meta.json')
        self.model.save(model_path)
        meta = {
            'threshold': float(self.threshold),
            'input_shape': list(self.input_shape)
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

    def load(self, directory='./models'):
        model_path = os.path.join(directory, 'qr_autoencoder.h5')
        meta_path = os.path.join(directory, 'qr_autoencoder_meta.json')
        if not (os.path.exists(model_path) and os.path.exists(meta_path)):
            raise FileNotFoundError("Run python train.py first.")
        self.model = models.load_model(model_path, compile=False)
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        self.threshold = float(meta.get('threshold', 0.0))
        self.input_shape = tuple(meta.get('input_shape', (48, 48, 1)))

class QRMLPipeline:
    def __init__(self, model_dir='./models'):
        self.classifier = QRClassifier()
        self.autoencoder = QRAutoencoder()
        self.trained = False
        try:
            self.classifier.load(model_dir)
            self.autoencoder.load(model_dir)
            self.trained = True
        except Exception as e:
            print(f"[Pipeline] Model load error: {e}")
            self.trained = False

    def preprocess_for_classifier(self, image_input):
        if isinstance(image_input, str):
            img = Image.open(image_input).convert('RGB')
        else:
            img = Image.fromarray(np.asarray(image_input).astype(np.uint8)).convert('RGB')
        img = img.resize((64, 64), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr

    def preprocess_for_autoencoder(self, image_input):
        if isinstance(image_input, str):
            img = Image.open(image_input).convert('L')
        else:
            img = Image.fromarray(np.asarray(image_input).astype(np.uint8)).convert('L')
        img = img.resize((48, 48), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = arr.reshape((48, 48, 1))
        return arr

    def analyze_text_risk(self, decoded_text):
        if decoded_text is None:
            return 0.4
        if not isinstance(decoded_text, str) or decoded_text.strip() == '':
            return 0.0
        risk = 0.0
        text = decoded_text.lower()
        import re
        if re.search(r'\b\d{1,3}(\.\d{1,3}){3}\b', text):
            risk += 0.4
        shorteners = ['bit.ly', 'tinyurl', 't.co', 'ow.ly', 'goo.gl', 'rb.gy', 'cutt.ly']
        if any(dom in text for dom in shorteners):
            risk += 0.3
        tlds = ['.xyz', '.top', '.click', '.tk', '.ml', '.ga', '.cf']
        if any(text.endswith(tld) or tld in text for tld in tlds):
            risk += 0.3
        if text.count('.') > 4:
            risk += 0.2
        if 'http://' in text and 'https://' not in text:
            risk += 0.15
        if len(text) > 100:
            risk += 0.1
        return min(risk, 1.0)

    def predict(self, image_input, decoded_text=None, save_gradcam=True):
        if not self.trained:
            raise RuntimeError("Models not trained. Run: python train.py")
        t0 = time.time()
        arr_clf = self.preprocess_for_classifier(image_input)
        arr_ae = self.preprocess_for_autoencoder(image_input)
        clf_result = self.classifier.predict(arr_clf, return_gradcam=True)
        cnn_label = clf_result['label']
        cnn_confidence = float(clf_result['confidence'])
        gradcam = clf_result['gradcam']
        ae_error = self.autoencoder.reconstruction_error(arr_ae)
        ae_threshold = float(self.autoencoder.threshold)
        is_anomaly = ae_error > ae_threshold
        text_risk = self.analyze_text_risk(decoded_text)
        ae_norm = min(ae_error / (ae_threshold * 2 + 1e-8), 1.0)
        ensemble_score = 0.55 * cnn_confidence + 0.30 * ae_norm + 0.15 * text_risk
        final_label = 'malicious' if ensemble_score > 0.5 else 'valid'
        gradcam_path = None
        if save_gradcam and gradcam is not None:
            os.makedirs('./outputs/gradcam', exist_ok=True)
            if isinstance(image_input, str):
                img_name = os.path.splitext(os.path.basename(image_input))[0]
            else:
                img_name = f"array_{int(time.time()*1000)}"
            gradcam_path = f'./outputs/gradcam/{img_name}_gradcam.png'
            cv2.imwrite(gradcam_path, gradcam)
        t1 = time.time()
        return {
            'final_label': final_label,
            'ensemble_score': round(float(ensemble_score), 4),
            'cnn_label': cnn_label,
            'cnn_confidence': round(float(cnn_confidence), 4),
            'autoencoder_error': round(float(ae_error), 4),
            'autoencoder_threshold': round(float(ae_threshold), 4),
            'is_anomaly': bool(is_anomaly),
            'text_risk_score': round(float(text_risk), 4),
            'decoded_text': decoded_text,
            'gradcam_path': gradcam_path,
            'inference_time_ms': round((t1 - t0) * 1000, 4)
        }

    def batch_predict(self, image_inputs, decoded_texts=None):
        from tqdm import tqdm
        results = []
        valid_count = 0
        malicious_count = 0
        total_conf = 0.0
        total_time = 0.0
        for i, img in enumerate(tqdm(image_inputs, desc='[Batch Predict]')):
            try:
                decoded = decoded_texts[i] if decoded_texts is not None else None
                res = self.predict(img, decoded=decoded, save_gradcam=False)
                results.append(res)
                if res['final_label'] == 'valid':
                    valid_count += 1
                elif res['final_label'] == 'malicious':
                    malicious_count += 1
                total_conf += res['ensemble_score']
                total_time += res['inference_time_ms']
            except Exception as e:
                results.append({'error': str(e), 'final_label': 'error'})
        n = len(results)
        print(f"[Batch] Total: {n} | Valid: {valid_count} | Malicious: {malicious_count}")
        if n > 0:
            print(f"[Batch] Avg confidence: {total_conf/n:.4f} | Avg inference time: {total_time/n:.2f} ms")
        return results
