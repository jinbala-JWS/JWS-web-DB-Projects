"""실거래 프로세스 보호: Idle 우선순위 + BLAS 1스레드로 대상 스크립트를 실행."""
import os, sys, runpy
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from forecast_monthly import lower_priority
if __name__ == "__main__":
    lower_priority()
    for s in sys.argv[1:]:
        print(f"===== {s}", flush=True)
        runpy.run_path(s, run_name="__main__")
