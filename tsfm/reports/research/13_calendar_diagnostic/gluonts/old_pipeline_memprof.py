"""Stage-by-stage RSS of the old preds-multi path on one config (diagnostic only)."""
import gc, os, sys, resource, time, threading
sys.argv = [sys.argv[0]] + sys.argv[1:]
cfgname, npz = sys.argv[1], sys.argv[2]
os.chdir("/mnt/c/Users/arnov/Desktop/tsfm/tsfm")
sys.path.insert(0, "scripts")
def rss():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"): return int(l.split()[1]) / 1e6
peak = [0.0]
def watch():
    while True:
        r = rss(); peak[0] = max(peak[0], r)
        if r > 9.0:
            print(f"WATCHDOG: RSS {r:.2f} GB > 9 GB, abort", flush=True); os._exit(3)
        time.sleep(0.2)
threading.Thread(target=watch, daemon=True).start()
def st(msg): print(f"{msg:55s} RSS {rss():6.2f} GB  peak {peak[0]:6.2f} GB", flush=True)
import validate_gluonts as V
import numpy as np
st("imports")
cfg = [c for c in V.ours.all_configs() if c.config_name == cfgname][0]
ds, test, m = V.official_task(cfg); st("Dataset + test_data")
keys = [f"{i['item_id']}@{len(i['target'])}" for i in test.input]; st(f"keys pass ({len(keys)} instances)")
inp = list(test.input); st("list(test.input)  [old _gluonts_snaive]")
tot = sum(len(i["target"]) for i in inp); bases = len({id(np.asarray(i['target']).base) for i in inp})
print(f"   history values {tot:,} ({tot*4/1e9:.2f} GB as f32, {tot*8/1e9:.2f} GB f64), distinct bases {bases}, dtype {inp[0]['target'].dtype}, view={inp[0]['target'].base is not None}")
del inp; gc.collect(); st("after del")
sn = V._gluonts_snaive(test, m); st("old _gluonts_snaive (list + qs + evaluate)")
z = np.load(npz); idx = {k: j for j, k in enumerate(z["ids"].tolist())}; st("npz ids")
q = z["quantiles"].astype(np.float64); st("quantiles astype f64")
qs = [q[idx[k]] for k in keys]; st("per-instance list")
g = V.gluonts_scores(test, qs, m); st("gluonts_scores (QuantileForecast list + evaluate)")
print("result", sn, g, "maxrss(kB)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
