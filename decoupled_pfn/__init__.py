"""Decoupled PFNs: in-context regression with separate epistemic and aleatoric uncertainty.

>>> from decoupled_pfn import DecICL
>>> model = DecICL().fit(X_train, y_train)          # no training: stores the context
>>> p = model.predict_uncertainty(X_test)
>>> p.mean, p.epistemic_std, p.aleatoric_std
"""
from .loading import available_models, load_dec_icl, load_model, load_tuned_icl
from .regressor import DecICL, Prediction, TunedICL

__version__ = "0.1.0"

__all__ = [
    "DecICL",
    "TunedICL",
    "Prediction",
    "load_model",
    "load_dec_icl",
    "load_tuned_icl",
    "available_models",
    "__version__",
]
