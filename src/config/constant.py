import os

import psutil

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

# Physical cores of the machine running the code, the default number of
# parallel fits: hyperthreads share a core's floating-point units, so 8 workers on 4
# cores made each fit ~1.8x slower. os.cpu_count() counts
# logical threads; psutil returns None where it cannot tell, then fall back to that.
PHYSICAL_CORES = psutil.cpu_count(logical=False) or os.cpu_count() or 1

# OpenDengue admin1-level (iso, admin1) locations used by the least-squares M3
# progressive-prefix baseline (data/opendengue/trajectories.npz).
OPENDENGUE_LOCATIONS = [
    ("COL", "ANTIOQUIA"),
    ("BRA", "SAO PAULO"),
    ("PER", "LIMA"),
    ("BRA", "RIO DE JANEIRO"),
    ("BRA", "MINAS GERAIS"),
]
