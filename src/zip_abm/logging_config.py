import logging
from pathlib import Path
from datetime import datetime

def get_logger(name: str, logs_dir: Path, level=logging.INFO) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    # console
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # file
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(logs_dir / f"{name}_{ts}.log", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger

def setup_logging(log_dir, log_name="run.log", level="INFO"):
    """
    Backwards-compatible wrapper.
    If you already have get_logger/configure_logging in this module, adapt here.
    """
    # If your file already has get_logger(log_dir, log_name, level), call it.
    if "get_logger" in globals():
        return get_logger(log_dir=log_dir, log_name=log_name, level=level)

    # Otherwise provide a simple default logger:
    import logging
    from pathlib import Path

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = log_dir / log_name

    logger = logging.getLogger("zip_abm")
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger