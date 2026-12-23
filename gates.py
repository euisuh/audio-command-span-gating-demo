"""Source checkout entry point for span_gate.gates."""
import sys
from span_gate import gates

if __name__ == "__main__":
    gates.selfcheck()
else:
    sys.modules[__name__] = gates
