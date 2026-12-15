"""
Fine-tune PaddleOCR's official English-only PP-OCRv4 Recognition model
(en_PP-OCRv4_mobile_rec) on your local container_number crops.

- Automatically downloads en_PP-OCRv4_mobile_rec_pretrained.pdparams
- Keeps official English-only dictionary (ppocr/utils/en_dict.txt) so 100% of
  pretrained weights load cleanly with ZERO Chinese characters
- Generates a clean YAML config (zero CLI -o parsing bugs, Windows num_workers=0)
- Stubs albumentations.pytorch so torch never clashes with Paddle cuDNN on Windows
- Automatically exports best_accuracy to backend/models/ppocr_container_rec_infer

Usage:
    .\.venv\Scripts\python.exe scripts\train_ppocr_rec.py --epochs 80 --batch 32
"""

from __future__ import annotations

import argparse
import os
import pathlib
import site
import subprocess
import sys
import urllib.request
import yaml

BACKEND_DIR = pathlib.Path(__file__).resolve().parent.parent
PADDLEOCR_REPO = pathlib.Path(r"D:\PaddleOCR")
PRETRAINED_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "en_PP-OCRv4_mobile_rec_pretrained.pdparams"
)


def _prepare_cuda_env() -> dict[str, str]:
    env = os.environ.copy()
    extra_paths = []
    for package_dir in site.getsitepackages():
        nvidia_dir = os.path.join(package_dir, "nvidia")
        if os.path.isdir(nvidia_dir):
            for sub in os.listdir(nvidia_dir):
                bin_dir = os.path.join(nvidia_dir, sub, "bin")
                if os.path.isdir(bin_dir):
                    extra_paths.append(bin_dir)
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    env["FLAGS_use_mkldnn"] = "0"
    env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    return env


def _ensure_pretrained(dst_path: pathlib.Path) -> pathlib.Path:
    if dst_path.is_file() and dst_path.stat().st_size > 1_000_000:
        print(f"[INFO] Using cached pretrained weights: {dst_path}")
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    print("[INFO] Downloading official en_PP-OCRv4_mobile_rec pretrained weights...")
    urllib.request.urlretrieve(PRETRAINED_URL, str(dst_path))
    print(f"[INFO] Downloaded ({dst_path.stat().st_size / (1024 * 1024):.1f} MB) -> {dst_path}")
    return dst_path


def main():
    parser = argparse.ArgumentParser(description="Fine-tune en_PP-OCRv4_mobile_rec on container crops.")
    parser.add_argument("--repo", type=str, default=str(PADDLEOCR_REPO))
    parser.add_argument("--config", type=str, default="configs/rec/PP-OCRv4/en_PP-OCRv4_mobile_rec.yml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0002, help="Fine-tuning learning rate")
    parser.add_argument("--device", type=str, default="gpu", choices=("cpu", "gpu"), help="Training device ('gpu' or 'cpu')")
    parser.add_argument("--dataset-dir", type=str, default=str(BACKEND_DIR / "datasets" / "ppocr_rec"))
    parser.add_argument("--save-dir", type=str, default=str(BACKEND_DIR / "models" / "ppocr_container_rec"))
    parser.add_argument("--export-dir", type=str, default=str(BACKEND_DIR / "models" / "ppocr_container_rec_infer"))
    args = parser.parse_args()

    repo = pathlib.Path(args.repo)
    base_cfg_path = repo / args.config
    if not (repo / "tools" / "train.py").is_file() or not base_cfg_path.is_file():
        print(f"[ERROR] PaddleOCR repo or config not found at {base_cfg_path}")
        sys.exit(1)

    ds_dir = pathlib.Path(args.dataset_dir)
    train_txt = ds_dir / "train.txt"
    val_txt = ds_dir / "val.txt"
    for p in (train_txt, val_txt):
        if not p.is_file():
            print(f"[ERROR] Missing dataset file: {p}")
            print(r"Run first: .\.venv\Scripts\python.exe scripts\prepare_ppocr_rec_dataset.py")
            sys.exit(1)

    pretrained_file = _ensure_pretrained(
        BACKEND_DIR / "models" / "pretrained" / "en_PP-OCRv4_mobile_rec_pretrained.pdparams"
    )
    pretrained_prefix = pretrained_file.with_suffix("").as_posix()

    # Build a clean, self-contained training YAML config
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    cfg["Global"]["use_gpu"] = (args.device == "gpu")
    cfg["Global"]["distributed"] = False
    cfg["Global"]["epoch_num"] = int(args.epochs)
    cfg["Global"]["pretrained_model"] = pretrained_prefix
    cfg["Global"]["save_model_dir"] = pathlib.Path(args.save_dir).as_posix()
    cfg["Global"]["save_epoch_step"] = max(1, min(10, int(args.epochs)))
    cfg["Global"]["eval_batch_step"] = [0, 25]
    cfg["Global"]["print_batch_step"] = 10

    cfg["Optimizer"]["lr"]["learning_rate"] = float(args.lr)
    cfg["Optimizer"]["lr"]["warmup_epoch"] = min(5, max(1, int(args.epochs) // 10))

    cfg["Train"]["dataset"]["data_dir"] = ds_dir.as_posix()
    cfg["Train"]["dataset"]["label_file_list"] = [train_txt.as_posix()]
    cfg["Train"]["loader"]["batch_size_per_card"] = int(args.batch)
    cfg["Train"]["loader"]["num_workers"] = 0
    if "sampler" in cfg["Train"] and isinstance(cfg["Train"]["sampler"], dict):
        cfg["Train"]["sampler"]["first_bs"] = int(args.batch)

    cfg["Eval"]["dataset"]["data_dir"] = ds_dir.as_posix()
    cfg["Eval"]["dataset"]["label_file_list"] = [val_txt.as_posix()]
    cfg["Eval"]["loader"]["batch_size_per_card"] = int(args.batch)
    cfg["Eval"]["loader"]["num_workers"] = 0

    custom_cfg_path = ds_dir / "en_PP-OCRv4_container_rec.yml"
    custom_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"[INFO] Generated training config: {custom_cfg_path}")

    env = _prepare_cuda_env()
    py = sys.executable

    bootstrap = (
        "import os, sys, site, ctypes, types, runpy\n"
        "sys.modules['albumentations.pytorch'] = types.ModuleType('albumentations.pytorch')\n"
        "sys.modules['modelscope'] = types.ModuleType('modelscope')\n"
        "for p in site.getsitepackages():\n"
        "    nd = os.path.join(p, 'nvidia')\n"
        "    if os.path.isdir(nd):\n"
        "        for s in os.listdir(nd):\n"
        "            bd = os.path.join(nd, s, 'bin')\n"
        "            if os.path.isdir(bd):\n"
        "                os.add_dll_directory(bd)\n"
        "    for sub, dll in [('cuda_runtime','cudart64_12.dll'),('cublas','cublasLt64_12.dll'),('cublas','cublas64_12.dll'),('cudnn','cudnn_ops64_9.dll'),('cudnn','cudnn_cnn64_9.dll'),('cudnn','cudnn64_9.dll')]:\n"
        "        f = os.path.join(p, 'nvidia', sub, 'bin', dll)\n"
        "        if os.path.isfile(f):\n"
        "            ctypes.CDLL(f)\n"
        "import numpy as _np, paddle as _pd\n"
        "def _safe_tn(self, var, block=None):\n"
        "    m = getattr(self, '_mean', getattr(self, '_loc', 0.0))\n"
        "    s = getattr(self, '_std_dev', getattr(self, '_std', getattr(self, '_scale', 0.02)))\n"
        "    arr = _np.clip(_np.random.normal(m, s, list(var.shape)), m - 2*s, m + 2*s).astype('float32')\n"
        "    _pd.assign(_pd.to_tensor(arr), var)\n"
        "    return var\n"
        "_pd.nn.initializer.TruncatedNormal.__call__ = _safe_tn\n"
        "def _safe_dropout(x, p=0.5, axis=None, training=True, mode='upscale_in_train', name=None, **kwargs):\n"
        "    if (not training) or p <= 0.0 or (0 in x.shape):\n"
        "        return x\n"
        "    if p >= 1.0:\n"
        "        return x * 0.0\n"
        "    keep = 1.0 - float(p)\n"
        "    mask = _pd.to_tensor((_np.random.rand(*x.shape) < keep).astype('float32'), dtype=x.dtype)\n"
        "    return (x * mask) / keep if mode == 'upscale_in_train' else (x * mask)\n"
        "_pd.nn.functional.dropout = _safe_dropout\n"
        "_pd.nn.functional.common.dropout = _safe_dropout\n"
        "script = sys.argv.pop(1)\n"
        "sys.argv[0] = script\n"
        "runpy.run_path(script, run_name='__main__')\n"
    )

    train_cmd = [py, "-c", bootstrap, "tools/train.py", "-c", custom_cfg_path.as_posix()]
    print("[INFO] Launching en_PP-OCRv4_mobile_rec fine-tuning on GPU...")
    res = subprocess.run(train_cmd, cwd=str(repo), env=env)
    if res.returncode != 0:
        print(f"[ERROR] Training exited with code {res.returncode}")
        sys.exit(res.returncode)

    best_ckpt = pathlib.Path(args.save_dir) / "best_accuracy"
    if not (pathlib.Path(str(best_ckpt) + ".pdparams")).is_file():
        best_ckpt = pathlib.Path(args.save_dir) / "latest"

    export_cfg = yaml.safe_load(custom_cfg_path.read_text(encoding="utf-8"))
    export_cfg["Global"]["pretrained_model"] = best_ckpt.as_posix()
    export_cfg["Global"]["save_inference_dir"] = pathlib.Path(args.export_dir).as_posix()
    export_cfg_path = ds_dir / "en_PP-OCRv4_container_rec_export.yml"
    export_cfg_path.write_text(yaml.safe_dump(export_cfg, sort_keys=False), encoding="utf-8")

    export_cmd = [py, "-c", bootstrap, "tools/export_model.py", "-c", export_cfg_path.as_posix()]
    print("\n[INFO] Exporting best checkpoint to inference model...")
    res2 = subprocess.run(export_cmd, cwd=str(repo), env=env)
    if res2.returncode != 0:
        print(f"[WARN] Export exited with code {res2.returncode}")
        sys.exit(res2.returncode)

    print("\n" + "=" * 72)
    print("[SUCCESS] Fine-tuned en_PP-OCRv4_mobile_rec inference model ready at:")
    print(f"  {args.export_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
