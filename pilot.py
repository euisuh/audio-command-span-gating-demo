"""Source checkout entry point for span_gate.pilot."""
import sys
from span_gate import pilot

if __name__ == "__main__":
    pilot.main()
else:
    sys.modules[__name__] = pilot
