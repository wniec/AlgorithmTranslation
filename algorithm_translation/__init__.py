"""Algorithm Translation.

Learned translation of internal state between metaheuristic optimizers.
"""

import os

# Before numpy is imported. The result of a multi-threaded OpenBLAS call depends on the
# number of threads, and an optimizer run amplifies the last digit into a different
# trajectory, so the same seed would score differently on another machine or in a worker
# process. The matrices here are too small to gain from threads anyway.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
