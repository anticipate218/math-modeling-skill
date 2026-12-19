"""从同一套资源构建可独立安装的 modeling-figures ZIP，避免维护两份脚本。"""
import argparse
import re
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = """
LICENSE
scripts/make_figures.py
scripts/check_palette.py
scripts/plot_missing.py
scripts/compose_figures.py
examples/modality_diagnostics.py
references/figure-workflow.md
references/modality-diagnostics.md
references/missing-modalities.md
assets/gallery/README.md
assets/missing-modalities/robustness.csv
assets/missing-modalities/comparison.csv
assets/missing-modalities/missing-modalities.png
assets/missing-modalities/test-gallery.png
assets/missing-modalities/diagnostics.png
""".split()


def version(doc):
    return re.search(r'(?m)^  version: "([^"]+)"', doc).group(1)


def build(dest):
    entry = ROOT / "packaging/modeling-figures.md"
    ver = version(entry.read_text(encoding="utf-8"))
    if ver != version((ROOT / "SKILL.md").read_text(encoding="utf-8")):
        raise ValueError("绘图包与主技能版本不一致")
    src = {"SKILL.md": entry, **{name: ROOT / name for name in FILES}}
    gallery = (ROOT / "assets/gallery/README.md").read_text(encoding="utf-8")
    names = sorted(set(re.findall(r"\x60([a-z0-9_]+\.png)\x60", gallery)))
    if len(names) != 16:
        raise ValueError(f"请核对通用图库索引，识别到 {len(names)} 张图")
    for name in names:
        src[f"assets/gallery/{name}"] = ROOT / "assets/gallery" / name
    if not dest:
        dest = ROOT / f"build/modeling-figures-v{ver}.zip"
    if dest.suffix.lower() != ".zip":
        raise ValueError("输出应为 .zip")
    for file in src.values():
        if not file.is_file():
            raise FileNotFoundError(file)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(dest, "w") as z:
        for name, path in sorted(src.items()):
            item = ZipInfo("modeling-figures/" + name)
            item.compress_type = ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            z.writestr(item, path.read_bytes())
    print(dest, len(src), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    build(parser.parse_args().out)
