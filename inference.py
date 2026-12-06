"""
PneumoNet Inference Engine
- Image preprocessing with OpenCV
- CNN model prediction
- Grad-CAM visualization
"""
import os
import json
import time
import numpy as np
import cv2
from PIL import Image
import io
import base64

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model_aspect",
    "pneumonet.keras"
)

META_PATH = os.path.join(
    os.path.dirname(__file__),
    "model_aspect",
    "metadata.json"
) 
 
# ─── LOAD MODEL & META ────────────────────────────────────────────────────────
_model = None
_meta = None

def get_model():
    global _model, _meta

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        if not os.path.exists(META_PATH):
            raise FileNotFoundError(
                f"Metadata not found: {META_PATH}"
            )

        _model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        with open(META_PATH, "r") as f:
            _meta = json.load(f)

        print("Model loaded successfully!")
        print("Model input:", _model.input_shape)
        print("Model output:", _model.output_shape)
        print("Metadata:", _meta)

    return _model, _meta




# ─── IMAGE PREPROCESSING ──────────────────────────

def preprocess_xray(
    image_bytes: bytes,
    target_size: tuple = (128, 128)
) -> np.ndarray:
    """
    Preprocess X-ray exactly like the training pipeline.

    Pipeline:
    RGB → Aspect Ratio Preserving Resize
    → Center Padding → Normalize [0,1]
    """


    try:
        # 1. Decode image
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # 2. Preserve aspect ratio using LANCZOS
        image.thumbnail(
            (target_size[1], target_size[0]),
            Image.Resampling.LANCZOS
        )

        # 3. Create black canvas
        canvas = Image.new(
            "RGB",
            (target_size[1], target_size[0]),
            (0, 0, 0)
        )

        # 4. Center the resized image
        x_offset = (target_size[1] - image.width) // 2
        y_offset = (target_size[0] - image.height) // 2

        canvas.paste(
            image,
            (x_offset, y_offset)
        )

        # 5. Convert to NumPy float32
        image_array = np.asarray(
            canvas,
            dtype=np.float32
        )

        # 6. Normalize to [0,1]
        image_array = image_array / 255.0

        return image_array

    except Exception as e:
        raise ValueError(
            f"Invalid or unsupported image: {str(e)}"
        ) from e



def preprocess_for_display(image_bytes: bytes, target_size: tuple = (400, 400)) -> str:
    """Return base64 JPEG of the contrast-enhanced X-ray for display."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    resized = cv2.resize(enhanced, target_size)

    _, buf = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf).decode('utf-8')


# ─── GRAD-CAM ─────────────────────────────────────────────────────────────────
def compute_gradcam(
    model,
    img_array: np.ndarray,
    layer_name: str,
    target_class: int = 1
) -> np.ndarray:
    """
    Gradient-weighted Class Activation Mapping.
    Returns a normalized heatmap (H, W) float32 in [0,1].
    """
    # Build grad model: inputs → [target_conv_output, predictions]
    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(layer_name).output, model.output]
        )
    except ValueError:
        # Fallback to last conv layer
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                grad_model = tf.keras.models.Model(
                    inputs=model.inputs,
                    outputs=[layer.output, model.output]
                )
                break

    input_tensor = tf.cast(img_array[np.newaxis, ...], tf.float32)

     
     
    with tf.GradientTape() as tape:
        tape.watch(input_tensor)

        # Forward pass MUST be inside GradientTape
        conv_outputs, predictions = grad_model(
            input_tensor,
            training=False
        )

        # Select target class
        pneumonia_probability = predictions[:, 0]

        if target_class == 1:
            loss = pneumonia_probability
        else:
            loss = 1.0 - pneumonia_probability

    # Calculate gradients outside the tape context
    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        raise ValueError(
            "Grad-CAM gradients are None. "
            "Check model layer connectivity."
        )

    # Global average pooling
    pooled_grads = tf.reduce_mean(
        grads, axis=(0, 1, 2)
    )

    # Feature maps
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    # ReLU and normalization
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.cond(
        max_value > 0,
        lambda: heatmap / max_value,
        lambda: tf.zeros_like(heatmap)
    )

    return heatmap.numpy()



def overlay_gradcam(image_bytes: bytes, heatmap: np.ndarray,
                    display_size: tuple = (400, 400), alpha: float = 0.45) -> str:
    """
    Overlay Grad-CAM heatmap on original X-ray.
    Returns base64-encoded PNG.
    """
    # Decode original
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_resized = cv2.resize(gray, display_size)
    base_bgr = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2BGR)

    # Resize heatmap to display size
    heatmap_resized = cv2.resize(heatmap, display_size)

    # Apply colormap (JET: blue=normal, red=high activation)
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Weighted overlay
    overlay = cv2.addWeighted(base_bgr, 1 - alpha, colored, alpha, 0)

    # Add subtle border annotation
    cv2.rectangle(overlay, (2, 2), (display_size[0]-2, display_size[1]-2),
                  (0, 200, 200), 1)

    _, buf = cv2.imencode('.png', overlay)
    return base64.b64encode(buf).decode('utf-8')


# ─── MAIN PREDICTION PIPELINE ─────────────────────────────────────────────────
def predict(image_bytes: bytes) -> dict:
    """
    Full prediction pipeline.
    Returns dict with: label, confidence, probability, gradcam_b64,
                        enhanced_b64, preprocessing_steps, inference_time_ms
    """
    t0 = time.time()

    model, meta = get_model()
    img_size = tuple(meta["input_shape"][:2])
    threshold = meta.get("threshold", 0.3)

    # 1. Preprocess
    preprocessed = preprocess_xray(image_bytes, target_size=img_size)

    # 2. Predict
    input_batch = preprocessed[np.newaxis, ...]   # (1, H, W, 3)
    raw_prob = float(model.predict(input_batch, verbose=0)[0][0])

    # 3. Classification
    label = "Pneumonia" if raw_prob >= threshold else "Normal"
    confidence = raw_prob if label == "Pneumonia" else (1.0 - raw_prob)
    confidence_pct = round(confidence * 100, 2)

    # 4. Grad-CAM
    gradcam_layer = meta.get("grad_cam_layer", "conv4_gradcam")
    target_class = 1 if label == "Pneumonia" else 0

    heatmap = compute_gradcam(
    model,
    preprocessed,
    gradcam_layer,
    target_class=target_class)
    gradcam_b64 = overlay_gradcam(image_bytes, heatmap)

    # 5. Enhanced display image
    enhanced_b64 = preprocess_for_display(image_bytes)

    inference_ms = round((time.time() - t0) * 1000, 1)

    # 6. Auxiliary metrics
    findings = _generate_findings(label, raw_prob, heatmap)

    activation_area_pct = round(
    float(np.mean(heatmap > 0.5)) * 100, 1
)

    return {
         "label": label,
    "probability": round(raw_prob, 4),
    "confidence": confidence_pct,
    "threshold": round(float(threshold), 4),
    "is_pneumonia": label == "Pneumonia",
    "risk_level": _risk_level(label, confidence_pct),
    "activation_area_pct": activation_area_pct,
    "enhanced_b64": enhanced_b64,
    "gradcam_b64": gradcam_b64,
    "findings": findings,
    "inference_time_ms": inference_ms,
    "model_name": meta["model_name"],
    "architecture": meta["architecture"],
    "preprocessing": [
        "RGB color conversion",
        "Aspect ratio preserving resize using LANCZOS",
        "Black padding",
        "Center alignment",
        "Float32 conversion",
        "Pixel normalization [0,1]"
]
    }


def _risk_level(label: str, confidence: float) -> dict:
    if label == "Normal":
        return {
            "level": "Normal Prediction",
            "color": "#2ed573",
            "description": "Model predicts Normal"
        }

    if confidence >= 90:
        return {
            "level": "High Confidence",
            "color": "#ff4757",
            "description": "High model confidence in Pneumonia prediction"
        }

    if confidence >= 75:
        return {
            "level": "Moderate Confidence",
            "color": "#ff6b35",
            "description": "Moderate model confidence in Pneumonia prediction"
        }

    return {
        "level": "Lower Confidence",
        "color": "#ffa502",
        "description": "Lower model confidence in Pneumonia prediction"
    }



def _generate_findings(
    label: str,
    prob: float,
    heatmap: np.ndarray
) -> list:
    """
    Generate model-based findings.
    These are AI outputs, not clinical observations.
    """

    activation_mean = float(np.mean(heatmap))
    activation_max = float(np.max(heatmap))
    hot_region_pct = round(
        float(np.mean(heatmap > 0.5)) * 100, 1
    )

    findings = [
        f"Predicted class: {label}",
        f"Pneumonia probability: {prob * 100:.2f}%",
        f"Grad-CAM peak activation: {activation_max * 100:.1f}%",
        f"Mean Grad-CAM activation: {activation_mean * 100:.1f}%",
        f"High-activation image area: {hot_region_pct}%"
    ]

    if label == "Pneumonia":
        findings.append(
            "The model classified this X-ray as Pneumonia."
        )
    else:
        findings.append(
            "The model classified this X-ray as Normal."
        )

    findings.append(
        "Grad-CAM highlights image regions influencing "
        "the model prediction. It does not confirm pathology."
    )

    findings.append(
        "This AI prediction is for research purposes only "
        "and is not a medical diagnosis."
    )

    return findings
