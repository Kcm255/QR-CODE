import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import logging

class Visualizer:
    """
    Class to visualize intermediate processing steps.
    """
    def __init__(self, output_dir='visualizations', logger=None):
        self.output_dir = output_dir
        self.logger = logger or logging.getLogger(__name__)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def save_image(self, image, filename, title=''):
        """
        Save image to output directory.

        Args:
            image (np.ndarray): Image to save.
            filename (str): Filename.
            title (str): Title for the image.
        """
        try:
            path = os.path.join(self.output_dir, filename)
            cv2.imwrite(path, image)
            self.logger.info(f"Saved visualization: {path}")
        except Exception as e:
            self.logger.error(f"Error saving image {filename}: {str(e)}")

    def plot_fft(self, image, filename):
        """
        Plot and save FFT magnitude spectrum.

        Args:
            image (np.ndarray): Input image.
            filename (str): Base filename.
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            f = np.fft.fft2(gray)
            fshift = np.fft.fftshift(f)
            magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

            plt.figure(figsize=(8, 6))
            plt.imshow(magnitude_spectrum, cmap='gray')
            plt.title('FFT Magnitude Spectrum')
            plt.colorbar()
            plt.axis('off')
            fft_filename = f"fft_{filename}.png"
            plt.savefig(os.path.join(self.output_dir, fft_filename))
            plt.close()
            self.logger.info(f"Saved FFT plot: {fft_filename}")
        except Exception as e:
            self.logger.error(f"Error plotting FFT for {filename}: {str(e)}")

    def visualize_processing(self, original, denoised, filename):
        """
        Visualize original and denoised images.

        Args:
            original (np.ndarray): Original image.
            denoised (np.ndarray): Denoised image.
            filename (str): Base filename.
        """
        try:
            # Save original
            self.save_image(original, f"original_{filename}", "Original")

            # Save denoised
            self.save_image(denoised, f"denoised_{filename}", "Denoised")

            # Plot FFT of denoised
            self.plot_fft(denoised, filename)

        except Exception as e:
            self.logger.error(f"Error in visualization for {filename}: {str(e)}")