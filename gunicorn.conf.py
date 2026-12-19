"""Production Gunicorn configuration for GlobalFlag AI on low-memory CPU hosts (e.g., Render)."""

import os

# Enforce single-threaded BLAS/OpenCV/TensorFlow pools before any worker imports TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
# Defer TensorFlow model load until inside the forked worker PID so C++ threadpools never deadlock across fork()
os.environ.setdefault("GLOBALFLAG_DEFER_LOAD", "1")

bind = f"0.0.0.0:{os.environ.get('PORT', '5000')}"
workers = 1
worker_class = "gthread"
threads = 4
preload_app = False
accesslog = "-"
errorlog = "-"
loglevel = "info"


def post_fork(server, worker):
    """Initialize TensorFlow model loader inside the live worker process after fork."""
    os.environ["GLOBALFLAG_DEFER_LOAD"] = "0"
    try:
        wsgi_app = server.app.wsgi()
        starter = wsgi_app.extensions.get("start_model_loader")
        if callable(starter):
            starter()
    except Exception as exc:  # pragma: no cover - defensive worker startup guard
        worker.log.exception("Failed to trigger worker post_fork model loader: %s", exc)
