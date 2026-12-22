"""Make every lower-precision level from the one FP16 file with llama-quantize.

No importance matrix is used, so each level is the plain K-quant or Q8_0 recipe applied to the
same source weights.
"""

from __future__ import annotations

import json
import subprocess
import time

from . import config as C


def quantize_all() -> None:
    src = C.model_path("F16")
    log = []
    for level in C.LEVELS:
        if level == C.REFERENCE:
            continue
        dst = C.model_path(level)
        if dst.exists():
            print(f"{level}: exists")
            continue
        t0 = time.perf_counter()
        subprocess.run(["llama-quantize", str(src), str(dst), level], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log.append({"level": level, "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{level}: {dst.stat().st_size / 1e9:.2f} GB in {log[-1]['seconds']} s")
    sizes = {lvl: C.model_path(lvl).stat().st_size for lvl in C.LEVELS}
    C.RAW_RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RAW_RESULTS / "model_sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")
