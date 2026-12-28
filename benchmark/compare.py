#!/usr/bin/env python3
"""Compare C++ CPPML timings and RMSE against Python / NumPy / pandas / scikit-learn.

Run from repo root:
  python3 benchmark/compare.py

Optional: install pandas to include pandas.read_csv automatically:
  pip install pandas
"""
import csv
import datetime
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "datasets" / "housing.csv"
RUNS = 5
SPLIT_RATIO = 0.2
EPOCHS = 10000
LR = 0.01

def median_ms(fn, runs=RUNS):
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)

def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))

def lapack_flags():
    if sys.platform == "darwin":
        return ["-DUSE_BLAS", "-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
    return ["-DUSE_BLAS", "-llapacke", "-llapack", "-lblas"]

def run_cpp(dump_dir):
    with tempfile.TemporaryDirectory(prefix="cppml_bench_") as td:
        bin_path = pathlib.Path(td) / "bench_cpp"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", str(ROOT / "benchmark" / "bench_cpp.cpp"),
             *lapack_flags(), "-o", str(bin_path)],
            check=True,
        )
        out = subprocess.check_output(
            [str(bin_path), str(EPOCHS), str(SPLIT_RATIO), str(dump_dir)],
            cwd=ROOT, text=True,
        )
    res = {}
    for line in out.strip().splitlines():
        k, v = line.split("=", 1)
        res[k] = float(v)
    return res

def load_csv_stdlib(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        drop_idx = header.index("ocean_proximity")
        rows = []
        for row in reader:
            if not row:
                continue
            vals = []
            blank = False
            for i, c in enumerate(row):
                if i == drop_idx:
                    continue
                if c.strip() == "":
                    blank = True
                    break
                vals.append(float(c))
            if not blank:
                rows.append(vals)
    return np.asarray(rows, dtype=np.float64)

def split_and_scale_numpy(data, seed=255, ratio=SPLIT_RATIO):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))
    cut = int(len(data) * ratio)
    te, tr = data[idx[:cut]], data[idx[cut:]]
    X_tr, y_tr = tr[:, :-1], tr[:, -1]
    X_te, y_te = te[:, :-1], te[:, -1]
    mean = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0.0] = 1.0
    return (X_tr - mean) / sd, y_tr, (X_te - mean) / sd, y_te

def scale_pair(tr_arr, te_arr):
    X_tr, y_tr = tr_arr[:, :-1], tr_arr[:, -1]
    X_te, y_te = te_arr[:, :-1], te_arr[:, -1]
    mean = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd[sd == 0.0] = 1.0
    return (X_tr - mean) / sd, y_tr, (X_te - mean) / sd, y_te

def numpy_batch_gd(X, y, epochs=EPOCHS, lr=LR):
    m, n = X.shape
    w = np.zeros(n + 1, dtype=np.float64)
    inv_m = 1.0 / m
    for _ in range(epochs):
        err = X @ w[1:] + w[0] - y
        w[0] -= lr * (err.sum() * inv_m)
        w[1:] -= lr * ((X.T @ err) * inv_m)
    return w

def try_optional_pandas_sklearn():
    res = {}
    try:
        import pandas as pd
        df_box = [None]
        res["pd_read_ms"] = median_ms(
            lambda: df_box.__setitem__(0, pd.read_csv(CSV_PATH).drop(columns=["ocean_proximity"]).dropna())
        )
        res["pd_df"] = df_box[0]
    except ImportError:
        pass

    try:
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        res["has_sklearn"] = True
        res["sk_classes"] = (LinearRegression, train_test_split, StandardScaler)
    except ImportError:
        res["has_sklearn"] = False
    return res

def format_ratio(ms, cpp_ms):
    if cpp_ms <= 0:
        return "   n/a"
    r = ms / cpp_ms
    return f"{r:6.3f}x" if r < 0.1 else f"{r:6.2f}x"

def print_row(stage, impl, ms, cpp_ms, extra=""):
    print(f"{stage:<16} {impl:<26} {ms:9.2f} ms  {format_ratio(ms, cpp_ms):>8}  {extra}")

def cpu_model():
    system = platform.system()
    if system == "Darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    elif system == "Linux":
        try:
            for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"

def run_env_summary():
    now = datetime.datetime.now().astimezone().strftime("%a %Y-%m-%d %H:%M:%S %Z")
    plat = f"{platform.system()} {platform.release()} ({platform.machine()})"
    cores = os.cpu_count() or "?"
    env = f"{plat} | {cpu_model()} ({cores} cores)"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        image = os.environ.get("ImageOS") or os.environ.get("RUNNER_OS") or "unknown"
        ver = os.environ.get("ImageVersion", "")
        env += f" | GitHub Actions: {image}" + (f" ({ver})" if ver else "")
    else:
        env += " | local"
    return now, env

def main():
    when, env = run_env_summary()
    print(f"Date:     {when}")
    print(f"Platform: {env}")
    print(f"Benchmarking housing.csv (median of {RUNS} runs, "
          f"{round((1 - SPLIT_RATIO) * 100)}/{round(SPLIT_RATIO * 100)} split, "
          f"{EPOCHS} epochs, lr={LR})\n")

    with tempfile.TemporaryDirectory(prefix="cppml_split_") as split_dir:
        cpp = run_cpp(split_dir)
        # Shared exact train/test splits dumped by C++ so all metrics are apples-to-apples.
        shared_tr = np.loadtxt(pathlib.Path(split_dir) / "train.csv", delimiter=",")
        shared_te = np.loadtxt(pathlib.Path(split_dir) / "test.csv", delimiter=",")
        bank_tr = np.loadtxt(pathlib.Path(split_dir) / "bank_train.csv", delimiter=",")
        bank_te = np.loadtxt(pathlib.Path(split_dir) / "bank_test.csv", delimiter=",")

    data_box = [None]
    py_read_ms = median_ms(lambda: data_box.__setitem__(0, load_csv_stdlib(CSV_PATH)))
    raw_arr = data_box[0]
    py_ss_ms = median_ms(lambda: split_and_scale_numpy(raw_arr, ratio=SPLIT_RATIO))
    opt = try_optional_pandas_sklearn()

    X_tr, y_tr, X_te, y_te = scale_pair(shared_tr, shared_te)

    # Train (all timed on the exact same shared split, RMSE computed outside timers).
    w_gd = [None]
    gd_ms = median_ms(lambda: w_gd.__setitem__(0, numpy_batch_gd(X_tr, y_tr)))
    gd_pred_ms = median_ms(lambda: X_te @ w_gd[0][1:] + w_gd[0][0])
    gd_tr_rmse = rmse(X_tr @ w_gd[0][1:] + w_gd[0][0], y_tr)
    gd_te_rmse = rmse(X_te @ w_gd[0][1:] + w_gd[0][0], y_te)

    X_tr_b = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_te_b = np.column_stack([np.ones(len(X_te)), X_te])
    w_ols = [None]
    ols_ms = median_ms(lambda: w_ols.__setitem__(0, np.linalg.lstsq(X_tr_b, y_tr, rcond=None)[0]))
    ols_tr_rmse = rmse(X_tr_b @ w_ols[0], y_tr)
    ols_te_rmse = rmse(X_te_b @ w_ols[0], y_te)

    gd_label = f"batch GD ({EPOCHS})"
    print(f"{'Stage':<16} {'Implementation':<26} {'Time':>12}  {'vs C++':>8}  Notes")
    print("-" * 92)

    print_row("read_csv", "C++ CSVReader (-O3)", cpp["read_ms"], cpp["read_ms"])
    print_row("read_csv", "Python csv + numpy", py_read_ms, cpp["read_ms"])
    if "pd_read_ms" in opt:
        print_row("read_csv", "pandas.read_csv", opt["pd_read_ms"], cpp["read_ms"])

    print()
    print_row("split+scale", "C++ Table (-O3)", cpp["split_scale_ms"], cpp["split_scale_ms"])
    print_row("split+scale", "NumPy permutation+zscore", py_ss_ms, cpp["split_scale_ms"])
    if opt["has_sklearn"]:
        LinearRegression, train_test_split, StandardScaler = opt["sk_classes"]
        arr = opt["pd_df"].to_numpy(dtype=np.float64) if "pd_df" in opt else raw_arr
        X_all, y_all = arr[:, :-1], arr[:, -1]
        def sk_ss():
            a_tr, a_te, b_tr, b_te = train_test_split(X_all, y_all, test_size=SPLIT_RATIO, random_state=255)
            sc = StandardScaler()
            return sc.fit_transform(a_tr), b_tr, sc.transform(a_te), b_te
        print_row("split+scale", "sklearn split+Scaler", median_ms(sk_ss), cpp["split_scale_ms"])

    print()
    rmse_rows = [
        (f"C++ {gd_label}", cpp["train_rmse"], cpp["test_rmse"]),
        ("C++ LAPACKE (OLS)", cpp["lapack_train_rmse"], cpp["lapack_test_rmse"]),
        (f"NumPy {gd_label}", gd_tr_rmse, gd_te_rmse),
        ("NumPy lstsq (OLS)", ols_tr_rmse, ols_te_rmse),
    ]
    print_row("train", f"C++ {gd_label}", cpp["train_ms"], cpp["train_ms"],
              f"epochs={EPOCHS}")
    print_row("train", "C++ LAPACKE (OLS)", cpp["lapack_train_ms"], cpp["train_ms"],
              "closed-form")
    print_row("train", f"NumPy {gd_label}", gd_ms, cpp["train_ms"],
              f"epochs={EPOCHS}")
    print_row("train", "NumPy lstsq (OLS)", ols_ms, cpp["train_ms"], "closed-form")

    sk_model = None
    if opt["has_sklearn"]:
        LinearRegression = opt["sk_classes"][0]
        box = [None]
        sk_tr_ms = median_ms(lambda: box.__setitem__(0, LinearRegression().fit(X_tr, y_tr)))
        sk_model = box[0]
        tr_r = rmse(sk_model.predict(X_tr), y_tr)
        te_r = rmse(sk_model.predict(X_te), y_te)
        rmse_rows.append(("sklearn LinearRegression", tr_r, te_r))
        print_row("train", "sklearn LinearRegression", sk_tr_ms, cpp["train_ms"], "closed-form")

    print()
    print_row("predict (test)", "C++ Linear::predict", cpp["predict_ms"], cpp["predict_ms"])
    print_row("predict (test)", "NumPy matvec (GD)", gd_pred_ms, cpp["predict_ms"])
    if sk_model is not None:
        print_row("predict (test)", "sklearn predict", median_ms(lambda: sk_model.predict(X_te)), cpp["predict_ms"])

    print(f"\nShared-split RMSE comparison ({round((1 - SPLIT_RATIO) * 100)}/{round(SPLIT_RATIO * 100)} split, identical rows):")
    print(f"{'Model':<26} {'Train RMSE':>12}  {'Test RMSE':>12}  {'Test vs C++':>12}")
    print("-" * 68)
    base_te = cpp["test_rmse"]
    for name, tr_r, te_r in rmse_rows:
        print(f"{name:<26} {tr_r:12.2f}  {te_r:12.2f}  {te_r - base_te:+12.2f}")

    # Logistic Regression benchmark (datasets/bank.csv, shared split, C=1.0 / lambda=1.0).
    bX_tr, by_tr, bX_te, by_te = scale_pair(bank_tr, bank_te)
    print(f"\nLogistic Regression — bank.csv ({bX_tr.shape[0]} train / {bX_te.shape[0]} test, "
          f"{bX_tr.shape[1]} features, C=1.0, lbfgs, tol=1e-4):")
    print(f"{'Stage':<16} {'Implementation':<26} {'Time':>12}  {'vs C++':>8}  Notes")
    print("-" * 92)
    print_row("train", "C++ Logistic (L-BFGS)", cpp["log_train_ms"], cpp["log_train_ms"], "max_iter=100")
    sk_log_metrics = None
    if opt["has_sklearn"]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
        lbox = [None]
        sk_ltr_ms = median_ms(lambda: lbox.__setitem__(
            0, LogisticRegression(C=1.0, solver="lbfgs", tol=1e-4, max_iter=100).fit(bX_tr, by_tr)))
        sk_log = lbox[0]
        print_row("train", "sklearn LogisticReg", sk_ltr_ms, cpp["log_train_ms"], "max_iter=100")
        print()
        print_row("predict (test)", "C++ Logistic::predict", cpp["log_pred_ms"], cpp["log_pred_ms"])
        print_row("predict (test)", "sklearn predict", median_ms(lambda: sk_log.predict(bX_te)), cpp["log_pred_ms"])
        sk_pred = sk_log.predict(bX_te)
        sk_proba = sk_log.predict_proba(bX_te)
        sk_log_metrics = (
            accuracy_score(by_te, sk_pred),
            precision_score(by_te, sk_pred, zero_division=0),
            recall_score(by_te, sk_pred, zero_division=0),
            f1_score(by_te, sk_pred, zero_division=0),
            log_loss(by_te, sk_proba),
        )
    else:
        print()
        print_row("predict (test)", "C++ Logistic::predict", cpp["log_pred_ms"], cpp["log_pred_ms"])

    print(f"\n{'Model':<26} {'Accuracy':>9}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}  {'LogLoss':>9}")
    print("-" * 78)
    print(f"{'C++ Logistic (L-BFGS)':<26} {cpp['log_acc']:9.4f}  {cpp['log_prec']:9.4f}  "
          f"{cpp['log_rec']:9.4f}  {cpp['log_f1']:9.4f}  {cpp['log_loss']:9.4f}")
    if sk_log_metrics is not None:
        acc, prec, rec, f1, ll = sk_log_metrics
        print(f"{'sklearn LogisticReg':<26} {acc:9.4f}  {prec:9.4f}  {rec:9.4f}  {f1:9.4f}  {ll:9.4f}")

    missing = []
    if "pd_read_ms" not in opt:
        missing.append("pandas")
    if not opt["has_sklearn"]:
        missing.append("scikit-learn")
    if missing:
        print(f"\nNote: {', '.join(missing)} not installed—install with: pip install {' '.join(missing)}")

if __name__ == "__main__":
    sys.exit(main())
