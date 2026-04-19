# QR Code Analyzer

A complete Image Processing & Computer Vision (IPCV) system for analyzing QR code images to differentiate between valid and malicious/tampered codes.

## Features

- **Modular Architecture**: Clean, scalable pipeline with separate modules for data loading, processing, analysis, visualization, and logging.
- **Image Processing Pipeline**:
  - Denoising (Gaussian, Median, Non-local Means)
  - Halftone/Dot Pattern Detection using FFT analysis
  - Structural Validation using OpenCV QR detector
- **Automated Analysis**: Processes all images from proper and malicious folders, labels them, and generates detailed reports.
- **Visualization**: Saves intermediate processing steps (original, denoised, FFT plots).
- **Logging**: Comprehensive logging for debugging and monitoring.
- **Error Handling**: Robust handling of invalid images and paths.
- **Summary Reports**: Final analysis comparing proper vs malicious images.

## Project Structure

```
qr_code_analyzer/
├── __init__.py
├── data_loader.py          # Loads images from folders
├── image_processor.py      # Core image processing operations
├── analyzer.py             # Runs the analysis pipeline
├── visualizer.py           # Handles visualization and saving plots
├── logger.py               # Logging setup
├── main.py                 # Main execution entry point
├── requirements.txt        # Python dependencies
└── README.md
```

## Installation

1. Ensure Python 3.7+ is installed.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Place QR code images in the following structure:
   ```
   QR CODE/
   ├── qr_image/
   │   ├── proper/     # Valid QR codes
   │   └── malicious/  # Malicious/tampered QR codes
   └── qr_code_analyzer/
   ```

2. Run the analysis:
   ```
   cd qr_code_analyzer
   python main.py
   ```

3. Check the outputs:
   - `analysis_results.json`: Detailed results for each image
   - `visualizations/`: Saved images and plots
   - `qr_analyzer.log`: Processing logs

## Output Format

Each image analysis includes:
- `filename`: Image filename
- `label`: 'proper' or 'malicious'
- `denoising_method`: Denoising technique used
- `halftone_result`: 'halftone_detected' or 'no_halftone'
- `halftone_confidence`: Confidence score for halftone detection
- `structural_result`: 'valid' or 'invalid'
- `issues`: List of detected issues

## Dependencies

- OpenCV (cv2)
- NumPy
- Matplotlib

## Notes

- The system uses Gaussian denoising by default.
- Halftone detection threshold is set to 5000 (configurable in ImageProcessor).
- FFT analysis focuses on high-frequency regions for pattern detection.
- Structural validation uses OpenCV's built-in QR code detector.