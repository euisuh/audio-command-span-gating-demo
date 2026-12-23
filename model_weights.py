"""Compatibility import for source checkout callers."""
import sys
from span_gate import model_weights

sys.modules[__name__] = model_weights
