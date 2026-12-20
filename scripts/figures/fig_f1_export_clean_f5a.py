# -*- coding: utf-8 -*-
"""Export a clean 600-DPI Panel (a) whole-Yangtze disagreement map for v8 Figure 1(b),
with the Figure 5 dashed lower-basin inset box and '(b)' label removed.

Strictly read-only on v5/v6/v7 directories; writes exclusively inside:
  5_画图/20261220_v8八轮技术路线图更新/2_过程/f1_crops/
"""
from __future__ import annotations

import gc
import pathlib
import re
import shutil
import sys
import types

from PIL import Image

SUB_ROOT = pathlib.Path(__file__).resolve().parent.parent
CODE_DIR = SUB_ROOT / "3_代码与记录"
CROP_DIR = SUB_ROOT / "2_过程" / "f1_crops"
V5_CODE = SUB_ROOT.parent / "20261217_v5五轮视觉升级与轴标精修" / "3_代码与记录"
V7_PNG = SUB_ROOT.parent / "20261220_v7七轮全套视觉升级与图注同步" / "5_结果" / "图" / "F5_yangtze_map.png"


def main() -> int:
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    # Ensure fig_style_v4.py is present locally so no external write occurs
    if not (CODE_DIR / "fig_style_v4.py").exists():
        shutil.copy2(
            SUB_ROOT.parent / "20261220_v7七轮全套视觉升级与图注同步" / "3_代码与记录" / "fig_style_v4.py",
            CODE_DIR / "fig_style_v4.py",
        )
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))

    src = (V5_CODE / "fig_f5_yangtze_map_v5.py").read_text(encoding="utf-8")

    # Strip ONLY the dashed inset box & '(b)' text inside Panel (a) (lines 305-324)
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
    assert src.count(old_block) == 1, f"Expected exact 1 inset-box block in fig_f5_yangtze_map_v5.py, got {src.count(old_block)}"
    clean_src = src.replace(old_block, "            pass  # Clean F5(a) for Figure 1(b): no dashed inset box or '(b)'", 1)

    mod = types.ModuleType("fig_f5_clean_dyn")
    mod.__file__ = str(CODE_DIR / "export_clean_f5a_for_f1.py")
    exec(compile(clean_src, str(V5_CODE / "fig_f5_yangtze_map_v5.py"), "exec"), mod.__dict__)

    fig = mod.build_figure()
    full_tmp = CROP_DIR / "f5_full_clean_600dpi.png"
    fig.savefig(full_tmp, dpi=600, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    mod.plt.close(fig)
    gc.collect()

    im_ref = Image.open(V7_PNG)
    im_clean = Image.open(full_tmp).convert("RGB")
    print(f"[CLEAN F5a] Ref v7 F5 size={im_ref.size}, Clean full size={im_clean.size}")
    assert abs(im_clean.width - im_ref.width) <= 4 and abs(im_clean.height - im_ref.height) <= 4, (
        f"Unexpected size drift: clean={im_clean.size} vs ref={im_ref.size}"
    )

    # Exact interior crop of Panel (a) matching v3.1.3 (zero lat/lon ticks, zero outer border, zero downsampling)
    crop_box = (228, 139, 2827, 1375)
    f5a_clean = im_clean.crop(crop_box)
    out_crop = CROP_DIR / "f5a_clean_600dpi.png"
    f5a_clean.save(out_crop, format="PNG", dpi=(600, 600))
    print(f"[OK] Saved clean full-res F5(a) crop -> {out_crop} ({f5a_clean.size[0]}x{f5a_clean.size[1]} px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
