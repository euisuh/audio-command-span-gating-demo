"""Compatibility import for source checkout callers."""
import sys
from span_gate import runtime

sys.modules[__name__] = runtime
