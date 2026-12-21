"""Export a clean 600-DPI Panel (a) whole-Yangtze disagreement map for Figure 1(b),
with the Figure 5 dashed lower-basin inset box and '(b)' label removed.

Outputs are written under WAN_FIG_OUTPUT_DIR (default ./outputs/figures/crops/).
"""
from __future__ import annotations

import gc
import os
import pathlib
import sys
import types

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FIG_OUT = pathlib.Path(os.environ.get("WAN_FIG_OUTPUT_DIR", str(REPO_ROOT / "outputs" / "figures")))
CROP_DIR = FIG_OUT / "crops"
F5_SCRIPT = HERE / "fig_f5_yangtze_map.py"
REF_F5_PNG = FIG_OUT / "png" / "F5_yangtze_map.png"


def main() -> int:
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))

    src = F5_SCRIPT.read_text(encoding="utf-8")

    # Strip ONLY the dashed inset box & '(b)' text inside Panel (a)
    old_block = """            ax.plot(
                [zx0, zx1, zx1, zx0, zx0],
                [zy0, zy0, zy1, zy1, zy0],
                color=C_FRAME,
                lw=0.90,
                ls=(0, (3.0, 2.0)),
                zorder=6.0,
            )
            ax.text(
                zx0 + 0.045 * (zx1 - zx0),
                zy1 - 0.045 * (zy1 - zy0),
                "(b)",
                ha="left",
                va="top",
                fontsize=FS_MIN,
                fontweight="bold",
                color=C_FRAME,
                bbox=text_halo(alpha=0.88, pad=0.7),
                zorder=6.5,
            )"""
    assert src.count(old_block) == 1, f"Expected exact 1 inset-box block in {F5_SCRIPT.name}, got {src.count(old_block)}"
    clean_src = src.replace(old_block, "            pass  # Clean F5(a) for Figure 1(b): no dashed inset box or '(b)'", 1)

    mod = types.ModuleType("fig_f5_clean_dyn")
    mod.__file__ = str(HERE / "fig_f1_export_clean_f5a.py")
    exec(compile(clean_src, str(F5_SCRIPT), "exec"), mod.__dict__)

    fig = mod.build_figure()
    full_tmp = CROP_DIR / "f5_full_clean_600dpi.png"
    fig.savefig(full_tmp, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    mod.plt.close(fig)
    gc.collect()

    im_clean = Image.open(full_tmp).convert("RGB")
    if REF_F5_PNG.is_file():
        im_ref = Image.open(REF_F5_PNG)
        print(f"[CLEAN F5a] Ref F5 size={im_ref.size}, Clean full size={im_clean.size}")
        assert abs(im_clean.width - im_ref.width) <= 4 and abs(im_clean.height - im_ref.height) <= 4, (
            f"Unexpected size drift: clean={im_clean.size} vs ref={im_ref.size}"
        )

    # Exact interior crop of Panel (a) (zero lat/lon ticks, zero outer border, zero downsampling)
    crop_box = (228, 139, 2827, 1375)
    f5a_clean = im_clean.crop(crop_box)
    out_crop = CROP_DIR / "f5a_clean_600dpi.png"
    f5a_clean.save(out_crop, format="PNG", dpi=(600, 600))
    print(f"[OK] Saved clean full-res F5(a) crop -> {out_crop} ({f5a_clean.size[0]}x{f5a_clean.size[1]} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
