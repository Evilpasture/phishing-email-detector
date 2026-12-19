"""phishing_detector — portable, Colab-free phishing email detection pipeline.

Repository layout mirrors the original notebook but runs anywhere:
    phishing-detector prepare | embed | train | serve | predict
"""

from . import config

__version__ = "1.0.0"

__all__ = ["config", "__version__"]
