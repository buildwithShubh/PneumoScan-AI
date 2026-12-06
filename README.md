# PneumoScan AI

**PneumoScan AI** is an academic chest X-ray analysis web application
that uses a custom Convolutional Neural Network (CNN), TensorFlow/Keras,
OpenCV, Flask, and Grad-CAM to classify an uploaded X-ray image as
**Normal** or **Pneumonia**.

The application displays the model prediction and confidence, an
enhanced X-ray preview, a Grad-CAM visualization, model-generated
findings, and a downloadable patient report in PDF format.

> **Medical disclaimer:** This project is an academic/research
> prototype. Its output is not a medical diagnosis and must not be used
> to make treatment decisions. Consult a qualified medical professional
> for clinical interpretation.

------------------------------------------------------------------------

## Features

-   Upload chest X-ray images through a web interface.
-   Validate uploaded image type and file size.
-   Run inference using the trained PneumoNet model.
-   Classify an image into **Normal** or **Pneumonia**.
-   Display model prediction confidence and inference time.
-   Generate a CLAHE-enhanced X-ray preview.
-   Generate a Grad-CAM heatmap overlay to visualize image regions that
    influenced the model output.
-   Display model-generated findings and activation metrics.
-   Enter patient details and download a PDF report containing analysis
    information and image visualizations.

## Technology Stack

  Component              Technology
  ---------------------- -----------------------
  Programming language   Python
  Deep learning          TensorFlow / Keras
  Image processing       OpenCV, Pillow, NumPy
  Web backend            Flask
  Frontend               HTML, CSS, JavaScript
  Explainability         Grad-CAM
  PDF generation         ReportLab

## Model Overview

The trained model is named **PneumoNet** and is described in the project
metadata as a custom four-block CNN for binary classification.

The model accepts an image tensor with the configured input shape (the
project metadata specifies `128 × 128 × 3`) and produces a sigmoid
output representing the model's pneumonia score. The classification
threshold is read from `model_aspect/metadata.json`; the inference code
uses this metadata threshold.

Conceptual workflow:

``` text
Chest X-ray
    |
Image preprocessing
    |
CNN feature extraction
    |
Classification layers
    |
Sigmoid output
    |
Normal or Pneumonia prediction
```

Check the saved `.keras` model and training script before quoting exact
layer counts, parameter totals, or other detailed architecture figures.

## Image Processing and Inference

The current `inference.py` pipeline performs these operations:

1.  **Image decoding:** Opens the uploaded image using Pillow and
    converts it to RGB.
2.  **Aspect-ratio-preserving resize:** Resizes the image to fit the
    configured model dimensions using LANCZOS resampling.
3.  **Center padding:** Places the resized image in the centre of a
    black canvas.
4.  **Array conversion:** Converts the image to a NumPy `float32` array.
5.  **Normalization:** Scales pixel values to the `[0, 1]` range.
6.  **Prediction:** Runs the processed image through the loaded
    TensorFlow/Keras model.
7.  **Class selection:** Compares the model output with the threshold
    stored in metadata.
8.  **Grad-CAM:** Computes a class-specific activation heatmap and
    overlays it on the X-ray.
9.  **Enhanced preview:** Creates a separate CLAHE-enhanced display
    image.

**Important:** The enhanced display preview is a visualization output.
It is not the exact tensor supplied to the CNN; model input follows the
preprocessing function described above.

## Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) visualizes image
regions that influenced the model's selected prediction.

The implementation:

1.  Creates a gradient model that returns a selected convolutional
    feature map and the model prediction.
2.  Uses `tf.GradientTape` to calculate gradients for the selected
    class.
3.  Pools gradients to obtain feature-channel weights.
4.  Combines feature maps using those weights.
5.  Applies ReLU and normalizes the heatmap.
6.  Resizes the heatmap and blends it with the original X-ray.

A Grad-CAM heatmap is an explanation of model behaviour, not proof of
pneumonia or a radiological finding. Hot regions must not be interpreted
as confirmed disease.

## Project Structure

The following is the core structure relevant to running the application.
Keep any additional training, evaluation, screenshot, or dataset folders
already present in your local repository.

``` text
PneumoScan-AI/
├── app.py
├── inference.py
├── requirements.txt
├── model_aspect/
│   ├── pneumonet.keras
│   └── metadata.json
├── templates/
│   └── index.html
└── static/
    ├── uploads/
    └── results/
```

-   `app.py` --- Flask application and web routes, including the image
    analysis endpoint.
-   `inference.py` --- image preprocessing, model loading, prediction,
    Grad-CAM, and enhanced preview generation.
-   `model_aspect/pneumonet.keras` --- trained Keras model file.
-   `model_aspect/metadata.json` --- model configuration and inference
    metadata, including the classification threshold.
-   `templates/index.html` --- web interface and browser-side
    JavaScript.
-   `requirements.txt` --- Python dependencies.
-   `static/uploads/` and `static/results/` --- application folders used
    for uploaded and generated files, depending on the current
    implementation.

The saved model and metadata files are required for inference. If they
are missing, the application cannot load the trained model.

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/buildwithShubh/PneumoScan-AI.git
cd PneumoScan-AI
```

If you downloaded the project as a ZIP file, extract it and open the
extracted project folder in VS Code.

### 2. Create and activate a virtual environment (recommended)

**Windows PowerShell:**

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

``` bat
venv\Scripts\activate.bat
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements file should include the packages used by the current
project, including Flask, TensorFlow, OpenCV, NumPy, Pillow, SciPy,
Werkzeug, and ReportLab.

### 4. Verify the model files

Confirm that these files exist before starting the application:

``` text
model_aspect/pneumonet.keras
model_aspect/metadata.json
```

Do not run a training script just to start the web application. Flask
loads the already-trained model from the path above.

### 5. Start the application

``` bash
python app.py
```

Open this address in your browser:

``` text
http://127.0.0.1:5000
```

Stop the local server with `Ctrl + C` in the terminal.

## Using the Application

1.  Open the local application in a browser.
2.  Select a supported chest X-ray image.
3.  Start the analysis.
4.  Review the predicted class, confidence, enhanced preview, Grad-CAM
    heatmap, and model-generated findings.
5.  To create a patient report, enter the requested patient details in
    the report section.
6.  Select **Download PDF Report** and save the generated PDF.

Use only images you are authorized to process. Avoid entering real
patient-identifying information in an academic demo unless you have
appropriate permission and safeguards.

## API

### `POST /analyze`

Accepts an image upload and returns the inference result as JSON.

-   **Request format:** `multipart/form-data`
-   **File field:** `file`

Example:

``` bash
curl -X POST http://127.0.0.1:5000/analyze -F "file=@path/to/chest_xray.jpg"
```

A successful response includes:

-   `success` --- request status.
-   `result.label` --- predicted class (`Normal` or `Pneumonia`).
-   `result.probability` --- raw model output.
-   `result.confidence` --- confidence percentage for the selected
    class.
-   `result.threshold` --- classification threshold used.
-   `result.is_pneumonia` --- Boolean class indicator.
-   `result.activation_area_pct` --- percentage of heatmap pixels above
    the implementation's activation threshold.
-   `result.enhanced_b64` --- base64-encoded enhanced preview.
-   `result.gradcam_b64` --- base64-encoded Grad-CAM overlay.
-   `result.findings` --- model-generated explanatory text.
-   `result.inference_time_ms` --- measured inference pipeline time.
-   `result.model_name`, `result.architecture`, and
    `result.preprocessing` --- model and preprocessing metadata.

The application also exposes `GET /health` for a basic service status
response.

## Model Evaluation and Reported Metrics

The project synopsis/metadata records **87.98% test accuracy** and
**0.9454 AUC**. These are metadata-reported values; this README does not
claim to have independently reproduced them.

Before presenting these figures as verified results, evaluate the saved
model against the documented test dataset and record the test procedure,
class-wise precision, recall, F1-score, confusion matrix, and ROC-AUC.
Do not invent or estimate evaluation metrics.

## Limitations

-   Predictions depend on training data, image quality, preprocessing,
    and the selected classification threshold.
-   Confidence is a model score and should not be treated as a
    calibrated clinical probability.
-   Grad-CAM is a visualization of model response, not a medical
    explanation or diagnosis.
-   Performance on the training/test dataset does not guarantee
    performance on images from other hospitals, devices, or populations.
-   The project has not been established as a clinically validated
    diagnostic system.
-   A local development server is not suitable for public production
    deployment without additional security, privacy, and deployment
    work.

## Future Improvements

-   Reproduce and document model evaluation with a confusion matrix and
    class-wise metrics.
-   Test generalization on independent datasets.
-   Review threshold selection and probability calibration.
-   Improve upload validation, secret management, privacy controls, and
    production deployment.
-   Conduct appropriate expert review before considering any clinical
    use.

## References

-   TensorFlow documentation: https://www.tensorflow.org/learn
-   OpenCV documentation: https://docs.opencv.org/
-   Flask documentation: https://flask.palletsprojects.com/
-   Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep
    Networks via Gradient-Based Localization*, ICCV.

------------------------------------------------------------------------
**Developer:** Shubham Gupta
**Project:** PneumoScan AI\
**Repository:** https://github.com/buildwithShubh/PneumoScan-AI\
**Purpose:** Academic and research demonstration only.
