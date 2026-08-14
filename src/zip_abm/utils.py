import numpy as np
import random
from pathlib import Path
import requests
from tqdm.auto import tqdm

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)

def download_to_file(url: str, out_path: Path, chunk_bytes: int = 1 << 20, timeout: int = 180):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    r = requests.get(url, stream=True, timeout=timeout)
    r.raise_for_status()

    total = int(r.headers.get("Content-Length", "0")) or None
    with open(out_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=out_path.name) as pbar:
        for chunk in r.iter_content(chunk_size=chunk_bytes):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    return out_path

def mph_to_mps(mph: float) -> float:
    return float(mph) * 0.44704

def mps_to_mph(mps: float) -> float:
    return float(mps) / 0.44704

def meters_to_miles(m: float) -> float:
    return float(m) / 1609.34

def haversine_m(lon1, lat1, lon2, lat2) -> float:
    # good enough for small areas
    R = 6371000.0
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return float(R*c)
