import cv2
import numpy as np
import logging

class ImageProcessor:
    """
    Class for image processing operations: denoising, halftone detection, structural validation.
    """
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)

    def denoise(self, image, method='gaussian'):
        """
        Apply denoising to the image.

        Args:
            image (np.ndarray): Input image.
            method (str): Denoising method ('gaussian', 'median', 'nlm').

        Returns:
            np.ndarray: Denoised image.
        """
        try:
            if method == 'gaussian':
                # Gaussian blur for noise reduction
                return cv2.GaussianBlur(image, (5, 5), 0)
            elif method == 'median':
                # Median blur for salt-and-pepper noise
                return cv2.medianBlur(image, 5)
            elif method == 'nlm':
                # Non-local means denoising
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
            else:
                self.logger.warning(f"Unknown denoising method: {method}, using gaussian")
                return cv2.GaussianBlur(image, (5, 5), 0)
        except Exception as e:
            self.logger.error(f"Error in denoising: {str(e)}")
            return image

    def detect_halftone(self, image, threshold=5000):
        """
        Detect halftone/dot patterns using FFT analysis.

        Args:
            image (np.ndarray): Input image.
            threshold (float): Threshold for halftone detection.

        Returns:
            tuple: (result str, confidence float)
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Compute FFT
            f = np.fft.fft2(gray)
            fshift = np.fft.fftshift(f)
            magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)  # Add 1 to avoid log(0)

            # Focus on high frequency region (away from center)
            rows, cols = gray.shape
            crow, ccol = rows // 2, cols // 2
            # Define high frequency region (e.g., outer 1/4)
            r_start = crow - rows // 4
            r_end = crow + rows // 4
            c_start = ccol - cols // 4
            c_end = ccol + cols // 4
            high_freq_region = magnitude_spectrum[r_start:r_end, c_start:c_end]

            # Compute variance as confidence measure
            confidence = np.var(high_freq_region)
            result = 'halftone_detected' if confidence > threshold else 'no_halftone'
            return result, confidence
        except Exception as e:
            self.logger.error(f"Error in halftone detection: {str(e)}")
            return 'error', 0.0

    def validate_structure(self, image):
        """
        Validate QR code structure using OpenCV QR detector.

        Args:
            image (np.ndarray): Input image.

        Returns:
            tuple: (result str, issues list)
        """
        try:
            detector = cv2.QRCodeDetector()
            data, bbox, straight_qrcode = detector.detectAndDecode(image)

            issues = []
            if data:
                result = 'valid'
                # Additional checks can be added here
            else:
                result = 'invalid'
                issues.append('QR code not detected or decodable')

            # Check for symmetry or other structural features
            if bbox is not None:
                # Check if bbox has 4 corners
                if len(bbox) == 4:
                    # Compute distances between corners for symmetry check
                    # Simple check: area should be reasonable
                    area = cv2.contourArea(bbox.astype(np.int32))
                    if area < 100:  # Arbitrary threshold
                        issues.append('QR code area too small')
                else:
                    issues.append('Incomplete QR code boundary detected')
            else:
                issues.append('No QR code boundary detected')

            return result, issues
        except Exception as e:
            self.logger.error(f"Error in structural validation: {str(e)}")
            return 'error', ['Processing error']