import os
import json
from data_loader import DataLoader
from image_processor import ImageProcessor
from analyzer import Analyzer
from visualizer import Visualizer
from logger import Logger

def main():
    """
    Main entry point for the QR Code Analyzer system.
    """
    # Setup paths
    base_path = os.path.dirname(os.path.abspath(__file__))
    proper_path = os.path.join(base_path, '..', 'qr_image', 'proper')
    malicious_path = os.path.join(base_path, '..', 'qr_image', 'malicious')

    # Initialize logger
    logger = Logger(log_file=os.path.join(base_path, 'qr_analyzer.log'))

    # Initialize components
    data_loader = DataLoader(logger=logger.logger)
    processor = ImageProcessor(logger=logger.logger)
    visualizer = Visualizer(output_dir=os.path.join(base_path, 'visualizations'), logger=logger.logger)
    analyzer = Analyzer(processor=processor, visualizer=visualizer, logger=logger.logger)

    logger.log("Starting QR Code Analysis System")

    # Load images
    images = data_loader.load_images(proper_path, malicious_path)
    if not images:
        logger.log("No images loaded. Exiting.", 'error')
        return

    # Analyze images
    results = analyzer.analyze_images(images)

    # Save results to JSON
    results_file = os.path.join(base_path, 'analysis_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)
    logger.log(f"Results saved to {results_file}")

    # Generate and print summary
    summary = analyzer.generate_summary(results)
    print("\n=== Analysis Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    
    # Save summary
    summary_file = os.path.join(base_path, 'analysis_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=4)
    logger.log(f"Summary saved to {summary_file}")
    
    logger.log("Analysis complete")

if __name__ == "__main__":
    main()