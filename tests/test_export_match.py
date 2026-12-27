import numpy as np
import onnxruntime as ort

from export_match import match_model


def test_match_model_finds_the_closest_patch():
    rng = np.random.default_rng(0)
    test, ref = (rng.normal(size=(n, 8)).astype(np.float32) for n in (5, 12))
    session = ort.InferenceSession(match_model().SerializeToString(), providers=["CPUExecutionProvider"])
    closest = session.run(None, {"test": test, "reference": ref})[0]
    np.testing.assert_allclose(closest, (test @ ref.T).max(axis=1), rtol=1e-6)
