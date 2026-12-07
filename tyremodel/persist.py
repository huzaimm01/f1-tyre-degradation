"""Save trained models after training and load them back for prediction.

The linear and mean models are pickled with scikit-learn; the neural network
is saved in Keras format (its normalisation layer is part of the model, so it
is stored with it). `model_meta.json` records everything a prediction needs
to rebuild the same feature columns: the target, the feature column order,
the races seen in training and the network's output offset.
"""
import json
import pickle
from pathlib import Path

from .models import LapTimeNet

MODEL_FILES = {
    "Mean baseline": "model_mean.pkl",
    "Linear regression": "model_linear.pkl",
    "Neural network": "model_nn.keras",
}


def save_models(out, fitted, feature_columns, races, target):
    """Write every fitted model plus model_meta.json into `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, filename in MODEL_FILES.items():
        model = fitted[name]
        if filename.endswith(".keras"):
            model.model.save(out / filename)
            files[name] = filename
        else:
            with open(out / filename, "wb") as fh:
                pickle.dump(model, fh)
            files[name] = filename
    meta = {
        "target": target,
        "feature_columns": list(feature_columns),
        "races": list(races),
        "neural_network_offset": float(fitted["Neural network"].offset),
        "model_files": files,
    }
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_models(model_dir):
    """Load a saved model directory. Returns (predictors, meta).

    Predictors map model name to an object with a `.predict(X)` method that
    takes a feature DataFrame with the recorded columns.
    """
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model_meta.json").read_text())
    predictors = {}
    for name, filename in meta["model_files"].items():
        if filename.endswith(".keras"):
            import tensorflow as tf

            net = LapTimeNet()
            net.offset = meta["neural_network_offset"]
            net.model = tf.keras.models.load_model(model_dir / filename)
            predictors[name] = net
        else:
            with open(model_dir / filename, "rb") as fh:
                predictors[name] = pickle.load(fh)
    return predictors, meta
