"""打 GitHub Release 用的 Windows 免安装包：解压后双击 明眸青光眼筛查智能体.exe 即可运行。

用法：python tools/build_release.py <portable Python 目录> <输出目录>
  输出目录下生成 Mingmou-Glaucoma-win64/（暂存，用于验收）和 Mingmou-Glaucoma-win64.zip。

包内：app/ samples/ models/（两个权重）config/（不含 Key）+ 精简 portable Python + 启动器 exe + 启动.bat（备用）。
不含任何 API Key：config/llm.local.json 不打包，打完逐文件扫描 sk- 前缀确认。
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Mingmou-Glaucoma-win64"
EXE = "明眸青光眼筛查智能体.exe"
KEY_RE = re.compile(rb"sk-[A-Za-z0-9]{16,}")

SITE_DROP = {"PyQt5", "paddleslim", "visualdl", "cv2", "onnx", "onnxruntime", "matplotlib", "matplotlib.libs",
             "mpl_toolkits", "pandas", "pycocotools", "motmetrics", "lap", "segmentation_models_pytorch",
             "pretrainedmodels", "efficientnet_pytorch", "timm", "huggingface_hub", "shapely", "shapely.libs",
             "reportlab", "openpyxl", "docx", "lxml", "fontTools", "baidubce", "Crypto", "zmq", "pymysql"}
PY_TOP_DROP = {"Doc", "Tools", "include", "libs", "paddlex_restful", "share"}
MEDIA = re.compile(r"\.(mp4|mp3|wav|avi|mov|mkv|flac|m4a|aac|ogg|oga|opus|wmv|webm|wma|aif|aiff|aifc|au|snd|mid|midi)$",
                   re.I)


def py_ignore_for(py_src):
    def py_ignore(d, names):
        d = Path(d)
        out = {n for n in names if n == "__pycache__" or n.endswith((".whl", ".pyc"))}
        if d == py_src:
            out |= PY_TOP_DROP & set(names)
        if d == py_src / "Lib" / "site-packages":
            for n in names:
                base = n.split("-")[0] if n.endswith((".dist-info", ".egg-info", "-nspkg.pth")) else n
                if base in SITE_DROP or base.replace("_", "-") in SITE_DROP:
                    out.add(n)
        if d.name == "lib" and d.parent.name == "torch":
            out |= {n for n in names if n.endswith(".lib")}
        if d.name == "torch" and d.parent.name == "site-packages":
            out |= {"include", "test"} & set(names)
        return out
    return py_ignore


def main(py_src, out_dir):
    py_src, out_dir = Path(py_src).resolve(), Path(out_dir)
    assert (py_src / "python.exe").exists(), f"{py_src} 下没有 python.exe"
    stage = out_dir / NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    no_cache = shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*")
    shutil.copytree(ROOT / "app", stage / "app", ignore=no_cache)
    shutil.copytree(ROOT / "samples", stage / "samples")
    (stage / "config").mkdir()
    for f in ("llm.json", "llm.local.json.example"):
        shutil.copy2(ROOT / "config" / f, stage / "config" / f)
    (stage / "models").mkdir()
    for f in ("pstf_w4_refuge.pth", "locator_vmunet.pth"):
        shutil.copy2(ROOT / "models" / f, stage / "models" / f)
    shutil.copy2(ROOT / "launcher" / "Mingmou.exe", stage / EXE)
    shutil.copy2(ROOT / "启动.bat", stage / "启动.bat")
    shutil.copy2(ROOT / "launcher" / "使用说明.txt", stage / "使用说明.txt")
    print("copying python ...", flush=True)
    shutil.copytree(py_src, stage / "python", ignore=py_ignore_for(py_src))
    media = [p for p in stage.rglob("*") if p.is_file() and MEDIA.search(p.name)]
    for p in media:
        p.unlink()

    leaks = [p for p in stage.rglob("*") if p.is_file() and p.stat().st_size < 50 * 2**20
             and "python" not in p.relative_to(stage).parts[:1] and KEY_RE.search(p.read_bytes())]
    assert not leaks, f"发现疑似 API Key：{leaks}"
    assert not (stage / "config" / "llm.local.json").exists()

    zpath = out_dir / (NAME + ".zip")
    print("zipping ...", flush=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, (Path(NAME) / p.relative_to(stage)).as_posix())
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        assert z.testzip() is None
    assert f"{NAME}/{EXE}" in names and f"{NAME}/app/server.py" in names
    assert not [n for n in names if n.endswith("llm.local.json")]
    size = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
    print(f"{len(names)} files, stage {size / 2**20:.0f} MB -> zip {zpath.stat().st_size / 2**20:.0f} MB: {zpath}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
