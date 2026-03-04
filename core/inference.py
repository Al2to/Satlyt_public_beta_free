import onnxruntime as ort
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class RankerInference:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        # Start ONNX session
        self.session = ort.InferenceSession(str(self.model_path))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Run inference on the ONNX model.
        Args:
            features: [batch_size, input_dim] float32 array
        Returns:
            scores: [batch_size, 1] float32 array
        """
        # Ensure correct type
        if features.dtype != np.float32:
            features = features.astype(np.float32)

        # Ensure correct shape (add batch dimension if needed)
        if features.ndim == 1:
            features = np.expand_dims(features, axis=0)
            
        # Run Session
        scores = self.session.run([self.output_name], {self.input_name: features})[0]
        return scores
