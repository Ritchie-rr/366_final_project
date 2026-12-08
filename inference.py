import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(ROOT) == "backend":
    ROOT = os.path.dirname(ROOT)
for folder in ("data_src", "model_src"):
    sys.path.insert(0, os.path.join(ROOT, folder))

