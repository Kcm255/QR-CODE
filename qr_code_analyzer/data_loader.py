import os
import cv2
import logging

class DataLoader:
    """
    Class to load QR code images from specified directories.
    Labels images as 'proper' or 'malicious' based on folder.
    """
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)

    def load_images(self, proper_path, malicious_path):
        """
        Load images from proper and malicious folders.

        Args:
            proper_path (str): Path to proper QR code images.
            malicious_path (str): Path to malicious QR code images.

        Returns:
            list: List of dicts with 'image', 'filename', 'label'.
        """
        images = []
        try:
            # Load proper images
            if os.path.exists(proper_path):
                for file in os.listdir(proper_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        img_path = os.path.join(proper_path, file)
                        img = cv2.imread(img_path)
                        if img is not None:
                            images.append({
                                'image': img,
                                'filename': file,
                                'label': 'proper'
                            })
                            self.logger.info(f"Loaded proper image: {file}")
                        else:
                            self.logger.warning(f"Failed to load image: {img_path}")
            else:
                self.logger.error(f"Proper path does not exist: {proper_path}")

            # Load malicious images
            if os.path.exists(malicious_path):
                for file in os.listdir(malicious_path):
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        img_path = os.path.join(malicious_path, file)
                        img = cv2.imread(img_path)
                        if img is not None:
                            images.append({
                                'image': img,
                                'filename': file,
                                'label': 'malicious'
                            })
                            self.logger.info(f"Loaded malicious image: {file}")
                        else:
                            self.logger.warning(f"Failed to load image: {img_path}")
            else:
                self.logger.error(f"Malicious path does not exist: {malicious_path}")

        except Exception as e:
            self.logger.error(f"Error loading images: {str(e)}")

        self.logger.info(f"Total images loaded: {len(images)}")
        return images