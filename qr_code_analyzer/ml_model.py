import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import os
from tensorflow.keras import layers, models, optimizers, callbacks
from sklearn.calibration import CalibratedClassifierCV
import cv2
import albumentations as A
from pyzbar.pyzbar import decode as qr_decode
import datetime

class QRClassifier:
    def __init__(self, model_path=None):
        self.model = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            self.load(model_path)
        else:
            self.model = self.build_model()

    def build_model(self):
        url = "https://tfhub.dev/google/efficientnet/b0/feature-vector/1"
        feature_extractor = hub.KerasLayer(url, input_shape=(224, 224, 3), trainable=False)
        x = layers.Input(shape=(224, 224, 3))
        y = feature_extractor(x)
        y = layers.GlobalAveragePooling2D()(y)
        y = layers.BatchNormalization()(y)
        y = layers.Dense(256, activation='relu')(y)
        y = layers.Dropout(0.4)(y)
        y = layers.Dense(128, activation='relu')(y)
        y = layers.Dropout(0.3)(y)
        y = layers.Dense(1, activation='sigmoid')(y)
        model = models.Model(inputs=x, outputs=y)
        return model

    def train(self, train_ds, val_ds, class_weights=None, epochs=30, phase1_epochs=10, phase2_epochs=20):
        # Phase 1: Train head only
        for layer in self.model.layers[1].layers:
            layer.trainable = False
        self.model.compile(optimizer=optimizers.Adam(),
                           loss='binary_crossentropy',
                           metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
        cb = [
            callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
            callbacks.ReduceLROnPlateau(patience=2, factor=0.2, min_lr=1e-6)
        ]
        self.model.fit(train_ds, validation_data=val_ds, epochs=phase1_epochs, class_weight=class_weights, callbacks=cb)
        # Phase 2: Fine-tune top 20 layers
        for layer in self.model.layers[1].layers[-20:]:
            layer.trainable = True
        self.model.compile(optimizer=optimizers.Adam(1e-5),
                           loss='binary_crossentropy',
                           metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
        self.model.fit(train_ds, validation_data=val_ds, epochs=phase2_epochs, class_weight=class_weights, callbacks=cb)

    def predict(self, image, return_gradcam=False):
        img = cv2.resize(image, (224, 224)) / 255.0
        img = np.expand_dims(img, axis=0)
        confidence = float(self.model.predict(img)[0][0])
        label = 'malicious' if confidence > 0.5 else 'valid'
        gradcam_path = None
        if return_gradcam:
            heatmap, gradcam_path = self.compute_gradcam(image)
        return {
            'label': label,
            'confidence': confidence,
            'gradcam_path': gradcam_path
        }

    def compute_gradcam(self, image, layer_name='top_conv'):
        # Grad-CAM implementation
        img = cv2.resize(image, (224, 224)) / 255.0
        img = np.expand_dims(img, axis=0)
        grad_model = tf.keras.models.Model([self.model.inputs], [self.model.get_layer(layer_name).output, self.model.output])
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img)
            loss = predictions[:, 0]
        grads = tape.gradient(loss, conv_outputs)[0]
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap) if np.max(heatmap) != 0 else 1
        heatmap = cv2.resize(heatmap.numpy(), (image.shape[1], image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
        out_dir = os.path.join('outputs', 'gradcam')
        os.makedirs(out_dir, exist_ok=True)
        fname = f"gradcam_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S%f')}.png"
        gradcam_path = os.path.join(out_dir, fname)
        cv2.imwrite(gradcam_path, overlay)
        return heatmap, gradcam_path

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model = tf.keras.models.load_model(path, custom_objects={'KerasLayer': hub.KerasLayer})

class QRAutoencoder:
    def __init__(self):
        self.model = self.build()
        self.threshold = None

    def build(self):
        input_img = layers.Input(shape=(224, 224, 1))
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        encoded = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
        x = layers.UpSampling2D((2, 2))(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.UpSampling2D((2, 2))(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.UpSampling2D((2, 2))(x)
        decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
        autoencoder = models.Model(input_img, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        return autoencoder

    def train(self, proper_images, epochs=20, batch_size=32):
        x_train = np.array([cv2.resize(img, (224, 224)) for img in proper_images])
        x_train = x_train.astype('float32') / 255.0
        if x_train.ndim == 4 and x_train.shape[-1] == 3:
            x_train = np.mean(x_train, axis=-1, keepdims=True)
        self.model.fit(x_train, x_train, epochs=epochs, batch_size=batch_size, shuffle=True)

    def reconstruction_error(self, image):
        img = cv2.resize(image, (224, 224)).astype('float32') / 255.0
        if img.ndim == 3:
            img = np.mean(img, axis=-1, keepdims=True)
        img = np.expand_dims(img, axis=0)
        recon = self.model.predict(img)
        return float(np.mean((img - recon) ** 2))

    def is_anomaly(self, image):
        error = self.reconstruction_error(image)
        return error > self.threshold if self.threshold is not None else False

    def set_threshold(self, proper_images, percentile=95):
        errors = [self.reconstruction_error(img) for img in proper_images]
        self.threshold = np.percentile(errors, percentile)

class QRMLPipeline:
    def __init__(self, classifier_path=None, autoencoder_path=None):
        self.classifier = QRClassifier(classifier_path)
        self.autoencoder = QRAutoencoder()

    def predict(self, image_path, decoded_text=None):
        image = cv2.imread(image_path)
        ml_result = self.classifier.predict(image, return_gradcam=True)
        recon_error = self.autoencoder.reconstruction_error(image)
        is_anomaly = self.autoencoder.is_anomaly(image)
        text_risk = self.text_risk_score(decoded_text) if decoded_text else 0.0
        cnn_conf = ml_result['confidence']
        auto_score = 1.0 - min(recon_error / (self.autoencoder.threshold or 1.0), 1.0)
        final_score = 0.5 * cnn_conf + 0.3 * auto_score + 0.2 * text_risk
        label = 'malicious' if final_score > 0.5 or is_anomaly else 'valid'
        ml_result.update({
            'reconstruction_error': recon_error,
            'is_anomaly': is_anomaly,
            'text_risk': text_risk,
            'ensemble_score': final_score,
            'label': label
        })
        return ml_result

    def batch_predict(self, image_paths):
        return [self.predict(p) for p in image_paths]

    def text_risk_score(self, text):
        if not text:
            return 0.0
        text = text.lower()
        risk = 0.0
        if any(tld in text for tld in ['.tk', '.ml', '.ga', '.cf', '.gq']):
            risk += 0.4
        if 'bit.ly' in text or 'tinyurl' in text or 'goo.gl' in text:
            risk += 0.3
        if text.count('.') > 3:
            risk += 0.2
        if any(c.isdigit() for c in text.split('/')[2].split('.')):
            risk += 0.2
        return min(risk, 1.0)
