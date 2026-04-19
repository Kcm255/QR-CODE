import logging

class Analyzer:
    """
    Class to analyze QR code images using the processing pipeline.
    """
    def __init__(self, processor, visualizer=None, logger=None):
        self.processor = processor
        self.visualizer = visualizer
        self.logger = logger or logging.getLogger(__name__)

    def analyze_images(self, images):
        """
        Analyze a list of images through the pipeline.

        Args:
            images (list): List of image dicts.

        Returns:
            list: List of analysis results.
        """
        results = []
        for item in images:
            try:
                img = item['image']
                filename = item['filename']
                label = item['label']

                self.logger.info(f"Analyzing image: {filename}")

                # Step 1: Denoising
                denoised = self.processor.denoise(img, method='gaussian')
                denoising_method = 'gaussian'

                # Step 2: Halftone detection
                halftone_result, halftone_confidence = self.processor.detect_halftone(denoised)

                # Step 3: Structural validation
                structural_result, issues = self.processor.validate_structure(denoised)

                # Collect result
                result = {
                    'filename': filename,
                    'label': label,
                    'denoising_method': denoising_method,
                    'halftone_result': halftone_result,
                    'halftone_confidence': halftone_confidence,
                    'structural_result': structural_result,
                    'issues': issues
                }
                results.append(result)

                # Visualization (optional)
                if self.visualizer:
                    self.visualizer.visualize_processing(img, denoised, filename)

                self.logger.info(f"Completed analysis for {filename}")

            except Exception as e:
                self.logger.error(f"Error analyzing {item.get('filename', 'unknown')}: {str(e)}")
                results.append({
                    'filename': item.get('filename', 'unknown'),
                    'label': item.get('label', 'unknown'),
                    'error': str(e)
                })

        return results

    def generate_summary(self, results):
        """
        Generate a summary of the analysis.

        Args:
            results (list): List of results.

        Returns:
            dict: Summary statistics.
        """
        total = len(results)
        proper = sum(1 for r in results if r.get('label') == 'proper')
        malicious = sum(1 for r in results if r.get('label') == 'malicious')

        valid_structural = sum(1 for r in results if r.get('structural_result') == 'valid')
        halftone_detected = sum(1 for r in results if r.get('halftone_result') == 'halftone_detected')

        avg_confidence = sum(r.get('halftone_confidence', 0) for r in results) / total if total > 0 else 0

        summary = {
            'total_images': total,
            'proper_images': proper,
            'malicious_images': malicious,
            'valid_structural': valid_structural,
            'halftone_detected': halftone_detected,
            'average_halftone_confidence': avg_confidence
        }

        return summary