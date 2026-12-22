"""Clone Live2D 'Mao' into 'Luna' and apply a custom gothic moonlit reskin.

Palette:
- Hair: luminous moonlit silver-white with cool lavender shadows + amethyst ombre tips
- Eyes: glowing amethyst-violet irises (sclera & white highlights untouched)
- Hat: midnight obsidian-indigo crown/brim, royal plum underside, amethyst/silver feathers
- Cloak & Sleeves: midnight gothic violet-black with moonlit silver-lavender embroidery (paint splatters removed)
- Hoodie / Tunic: sleek gothic plum-charcoal bodice with silver shading & drawstrings (paint splatters removed)
- Legs: smooth porcelain skin (orange & cyan paint blotches inpainted cleanly)
- Pouch, Strap, Vials & Staff: deep plum leather, amethyst/lavender/moon-cyan potions, ebony & silver staff
- Shoes: midnight obsidian-violet & silver

Original models/live2d/Mao/ is left completely untouched.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAO_DIR = Path("models/live2d/Mao")
LUNA_DIR = Path("models/live2d/Luna")


def _luminance(rgb_f: np.ndarray) -> np.ndarray:
    """Perceptual luminance in [0, 1] from float32 RGB in [0, 1]."""
    return 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]


def _ramp(lum: np.ndarray, dark: tuple, mid: tuple, light: tuple) -> np.ndarray:
    """Map luminance [0, 1] smoothly through a 3-stop RGB color ramp (0..255)."""
    d = np.array(dark, dtype=np.float32) / 255.0
    m = np.array(mid, dtype=np.float32) / 255.0
    l = np.array(light, dtype=np.float32) / 255.0
    t = np.clip(lum, 0.0, 1.0)[..., None]
    low = d + (m - d) * np.clip(t / 0.55, 0.0, 1.0)
    high = m + (l - m) * np.clip((t - 0.55) / 0.45, 0.0, 1.0)
    return np.where(t < 0.55, low, high)


def _match_region(labels: np.ndarray, stats: np.ndarray, x0: int, y0: int, x1: int, y1: int, min_area: int = 200) -> np.ndarray:
    """Return boolean mask of all connected components whose bounding box center falls inside (x0,y0,x1,y1)."""
    mask = np.zeros(labels.shape, dtype=bool)
    for i in range(1, stats.shape[0]):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        cx, cy = x + w * 0.5, y + h * 0.5
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            mask |= (labels == i)
    return mask


def clone_mao_to_luna() -> Path:
    if not MAO_DIR.exists():
        raise FileNotFoundError(f"Starter model not found at {MAO_DIR}")
    if LUNA_DIR.exists():
        shutil.rmtree(LUNA_DIR)
    shutil.copytree(MAO_DIR, LUNA_DIR)
    old_json = LUNA_DIR / "Mao.model3.json"
    new_json = LUNA_DIR / "Luna.model3.json"
    if old_json.exists():
        old_json.rename(new_json)
    return LUNA_DIR / "Mao.2048" / "texture_00.png"


def reskin_texture(src_path: Path, dst_path: Path) -> None:
    rgba = np.array(Image.open(src_path).convert("RGBA"))
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    out = rgb.astype(np.float32) / 255.0

    # Connected-component map on visible alpha pixels for surgical island masking
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 15).astype(np.uint8))

    def hsv_of(arr_rgb_u8: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(arr_rgb_u8, cv2.COLOR_RGB2HSV)

    hsv = hsv_of(rgb)
    H = hsv[:, :, 0].astype(np.float32)  # 0..179
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    V = hsv[:, :, 2].astype(np.float32) / 255.0

    # ---------------- 1. Hair -> Silver-Lavender + Amethyst Ombre ----------------
    hair_mask = (
        _match_region(labels, stats, 780, 0, 1130, 300, 1000)      # front bangs
        | _match_region(labels, stats, 380, 0, 790, 220, 1000)     # inner bangs + cyan streak
        | _match_region(labels, stats, 650, 290, 1130, 840, 5000)  # back hair
        | _match_region(labels, stats, 1130, 0, 1430, 540, 2000)   # side hair top strands
        | _match_region(labels, stats, 1150, 530, 1420, 1070, 2000) # side hair bottom strands
    ) & (alpha > 0)

    # Separate cyan/blue inner streaks & lower back-hair ombre from orange base hair
    is_blue_hair = hair_mask & (H >= 85) & (H <= 125) & (S > 0.16)
    is_silver_hair = hair_mask & ~is_blue_hair

    lum_all = _luminance(out)
    silver_ramp = _ramp(lum_all, (88, 78, 126), (186, 178, 218), (246, 244, 255))
    # Preserve very dark lineart inside hair softly
    out[is_silver_hair] = silver_ramp[is_silver_hair]

    amethyst_ramp = _ramp(lum_all, (72, 48, 128), (154, 122, 224), (218, 202, 255))
    out[is_blue_hair] = amethyst_ramp[is_blue_hair]

    # Blend the inner hair bangs slightly softer silver-rose -> pale lavender
    inner_bangs = _match_region(labels, stats, 380, 0, 735, 215, 5000) & (alpha > 0)
    out[inner_bangs] = _ramp(lum_all, (120, 96, 160), (204, 192, 236), (246, 242, 255))[inner_bangs]

    # ---------------- 2. Eyes / Irises -> Glowing Amethyst ----------------
    eye_mask = (
        _match_region(labels, stats, 585, 570, 645, 650, 800)
        | _match_region(labels, stats, 585, 650, 648, 730, 800)
    ) & (alpha > 0)
    # Shift hue of iris pixels (skip pure white sparkles and very dark pupil)
    iris_tint = eye_mask & (S > 0.22) & (V > 0.12)
    eh = hsv.copy()
    # Map blue/cyan (90..128) -> luminous amethyst/violet (132..148)
    eh_h = eh[:, :, 0].astype(np.float32)
    eh_h[iris_tint] = np.clip(eh_h[iris_tint] + 34.0, 128.0, 152.0)
    eh[:, :, 0] = eh_h.astype(np.uint8)
    eh_s = eh[:, :, 1].astype(np.float32)
    eh_s[iris_tint] = np.clip(eh_s[iris_tint] * 1.15, 0, 255)
    eh[:, :, 1] = eh_s.astype(np.uint8)
    eye_rgb = cv2.cvtColor(eh, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    out[iris_tint] = eye_rgb[iris_tint]

    # ---------------- 3. Hat -> Midnight Obsidian-Indigo & Royal Plum ----------------
    hat_crown_brim = (
        _match_region(labels, stats, 20, 785, 560, 1100, 5000)      # crown
        | _match_region(labels, stats, 130, 965, 1310, 1170, 5000)  # brim
    ) & (alpha > 0)
    hat_dark = _ramp(lum_all, (12, 10, 26), (34, 24, 62), (76, 56, 122))
    out[hat_crown_brim] = hat_dark[hat_crown_brim]

    hat_under = _match_region(labels, stats, 10, 1125, 1090, 1370, 5000) & (alpha > 0)
    under_ramp = _ramp(lum_all, (24, 12, 42), (68, 34, 108), (132, 82, 186))
    out[hat_under] = under_ramp[hat_under]

    # Hat feathers -> amethyst & moon-silver
    feather_red = _match_region(labels, stats, 460, 740, 585, 970, 2000) & (alpha > 0)
    out[feather_red] = _ramp(lum_all, (52, 24, 98), (144, 90, 224), (222, 198, 255))[feather_red]
    feather_org = _match_region(labels, stats, 540, 755, 665, 865, 1500) & (alpha > 0)
    out[feather_org] = _ramp(lum_all, (88, 76, 124), (178, 166, 220), (242, 238, 255))[feather_org]

    # ---------------- 4. Cloak, Collar & Sleeves ----------------
    cloak_panels = (
        _match_region(labels, stats, 135, 1420, 348, 2040, 10000)
        | _match_region(labels, stats, 405, 1420, 615, 2040, 10000)
    ) & (alpha > 0)
    upper_sleeves = (
        _match_region(labels, stats, 1440, 670, 1580, 915, 5000)
        | _match_region(labels, stats, 1560, 720, 1705, 970, 5000)
        | _match_region(labels, stats, 1360, 935, 1560, 1165, 5000)
        | _match_region(labels, stats, 1565, 1030, 1810, 1190, 5000)
    ) & (alpha > 0)
    cuffs = (
        _match_region(labels, stats, 1690, 680, 1935, 1000, 5000)
        | _match_region(labels, stats, 1795, 840, 2042, 1165, 5000)
        | _match_region(labels, stats, 1230, 1480, 1435, 1805, 5000)
        | _match_region(labels, stats, 1400, 1435, 1610, 1755, 5000)
    ) & (alpha > 0)

    # Detect gold embroidery / trim on cloak panels & cuffs (warm yellow-orange hue 10..34, high sat)
    is_gold_trim = (cloak_panels | cuffs) & (H >= 8) & (H <= 36) & (S > 0.35) & (V > 0.25)
    # Detect white cuff trim (low sat, bright)
    is_white_cuff = cuffs & (S < 0.20) & (V > 0.72)
    # Everything else on cloak/sleeves/cuffs (including neon paint splatters) -> deep midnight gothic fabric
    is_fabric = (cloak_panels | upper_sleeves | cuffs) & ~is_gold_trim & ~is_white_cuff

    fabric_ramp = _ramp(lum_all, (12, 10, 28), (36, 26, 72), (82, 62, 138))
    out[is_fabric] = fabric_ramp[is_fabric]

    # Gold trim -> gleaming moonlit silver-lavender
    trim_ramp = _ramp(lum_all, (112, 100, 156), (196, 186, 240), (246, 244, 255))
    out[is_gold_trim] = trim_ramp[is_gold_trim]
    # White cuff border -> soft moonlight silver
    out[is_white_cuff] = _ramp(lum_all, (140, 132, 178), (206, 200, 236), (242, 240, 255))[is_white_cuff]

    # Orange cloak collars + tiny shoulder flap -> moonlit lavender-silver lining
    collars = (
        _match_region(labels, stats, 575, 1885, 990, 2042, 5000)
        | _match_region(labels, stats, 315, 1368, 508, 1620, 5000)
        | _match_region(labels, stats, 350, 1545, 438, 1605, 1000)
    ) & (alpha > 0)
    out[collars] = _ramp(lum_all, (72, 56, 128), (156, 138, 224), (228, 220, 255))[collars]

    # ---------------- 5. Hoodie / Tunic -> Dark Gothic Plum-Charcoal (no paint splashes!) ----------------
    hoodie = _match_region(labels, stats, 620, 1335, 1005, 1880, 20000) & (alpha > 0)
    # Remove neon paint splashes by using pure luminance mapped into sleek gothic plum-charcoal fabric
    hoodie_ramp = _ramp(lum_all, (24, 18, 44), (58, 46, 94), (108, 94, 154))
    out[hoodie] = hoodie_ramp[hoodie]

    # Back/inner hoodie collar piece + drawstrings -> moonlit silver-lavender
    collar_white = _match_region(labels, stats, 985, 1605, 1270, 1710, 3000) & (alpha > 0)
    out[collar_white] = _ramp(lum_all, (46, 38, 78), (94, 80, 140), (168, 156, 214))[collar_white]

    drawstrings = (
        _match_region(labels, stats, 610, 1478, 634, 1635, 500)
        | _match_region(labels, stats, 630, 1478, 652, 1635, 500)
    ) & (alpha > 0)
    out[drawstrings] = _ramp(lum_all, (108, 98, 152), (188, 178, 232), (242, 238, 255))[drawstrings]

    # Tiny white shoulder sleeve caps on hoodie
    hoodie_caps = _match_region(labels, stats, 588, 1338, 685, 1478, 3000) & (alpha > 0)
    out[hoodie_caps] = _ramp(lum_all, (42, 34, 72), (96, 82, 144), (176, 164, 222))[hoodie_caps]

    # ---------------- 6. Legs -> Remove Orange & Cyan Paint Blotches cleanly ----------------
    legs_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    inpaint_mask = np.zeros(alpha.shape, dtype=np.uint8)
    for (lx0, ly0, lx1, ly1) in ((1710, 1215, 1865, 1710), (1880, 1170, 2040, 1665)):
        sub_h = H[ly0:ly1, lx0:lx1]
        sub_s = S[ly0:ly1, lx0:lx1]
        sub_a = alpha[ly0:ly1, lx0:lx1]
        # Cyan/blue blotch OR vivid orange blotch (skip pale warm skin tones where S < 0.36)
        is_cyan = (sub_h >= 78) & (sub_h <= 130) & (sub_s > 0.28)
        is_orange = (sub_h >= 11) & (sub_h <= 32) & (sub_s > 0.42)
        blotch = ((sub_a > 20) & (is_cyan | is_orange)).astype(np.uint8) * 255
        if blotch.sum() > 0:
            # Dilate slightly so anti-aliased paint fringes are removed cleanly
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            blotch = cv2.dilate(blotch, kernel, iterations=1)
            inpaint_mask[ly0:ly1, lx0:lx1] = blotch
    if inpaint_mask.any():
        inpainted = cv2.inpaint(legs_u8, inpaint_mask, inpaintRadius=12, flags=cv2.INPAINT_TELEA)
        out[inpaint_mask > 0] = inpainted[inpaint_mask > 0].astype(np.float32) / 255.0

    # ---------------- 7. Staff, Pouch, Strap, Potion Vials & Shoes ----------------
    # Staff first so potion vials applied below are never overwritten by the staff bbox!
    staff = (
        _match_region(labels, stats, 1585, 1405, 1752, 2044, 5000)
        | _match_region(labels, stats, 1065, 1720, 1645, 2032, 5000)
    ) & (alpha > 0)
    is_staff_metal = staff & (S > 0.25) & (V > 0.45)
    out[staff & ~is_staff_metal] = _ramp(lum_all, (18, 14, 34), (48, 38, 76), (110, 96, 150))[staff & ~is_staff_metal]
    out[is_staff_metal] = _ramp(lum_all, (108, 100, 152), (192, 184, 236), (248, 246, 255))[is_staff_metal]

    # Staff glowing gem orbs -> deep luminous amethyst
    staff_gems = (
        _match_region(labels, stats, 1428, 1978, 1492, 2042, 1000)
        | _match_region(labels, stats, 1620, 1984, 1685, 2048, 1000)
    ) & (alpha > 0)
    out[staff_gems] = _ramp(lum_all, (62, 22, 128), (168, 92, 248), (242, 220, 255))[staff_gems]

    pouch = _match_region(labels, stats, 1125, 1698, 1268, 1835, 3000) & (alpha > 0)
    out[pouch] = _ramp(lum_all, (34, 16, 56), (82, 42, 122), (146, 98, 192))[pouch]

    strap = (
        _match_region(labels, stats, 1158, 1758, 1480, 1930, 3000)
        | _match_region(labels, stats, 1235, 1808, 1278, 1860, 400)
        | _match_region(labels, stats, 1268, 1800, 1312, 1848, 400)
        | _match_region(labels, stats, 1304, 1790, 1352, 1838, 400)
    ) & (alpha > 0)
    out[strap] = _ramp(lum_all, (28, 14, 48), (68, 36, 108), (126, 86, 172))[strap]

    # Potion vials (applied after staff) -> glowing amethyst, moonlight cyan, starlight lavender
    vial_green = _match_region(labels, stats, 1060, 1700, 1158, 1885, 1500) & (alpha > 0)
    vial_blue = _match_region(labels, stats, 1045, 1765, 1142, 1950, 1500) & (alpha > 0)
    vial_red = _match_region(labels, stats, 1012, 1795, 1110, 1980, 1500) & (alpha > 0)
    out[vial_green & (S > 0.25)] = _ramp(lum_all, (72, 34, 138), (168, 108, 248), (234, 214, 255))[vial_green & (S > 0.25)]
    out[vial_blue & (S > 0.25)] = _ramp(lum_all, (38, 72, 148), (108, 186, 252), (218, 244, 255))[vial_blue & (S > 0.25)]
    out[vial_red & (S > 0.25)] = _ramp(lum_all, (88, 32, 124), (192, 112, 232), (244, 218, 255))[vial_red & (S > 0.25)]

    # Shoes -> midnight obsidian-violet & silver
    shoes = (
        _match_region(labels, stats, 1750, 1915, 1940, 2042, 5000)
        | _match_region(labels, stats, 1945, 1875, 2044, 2046, 5000)
    ) & (alpha > 0)
    shoe_white = shoes & (S < 0.16) & (V > 0.72)
    out[shoes & ~shoe_white] = _ramp(lum_all, (14, 10, 28), (38, 26, 72), (96, 78, 148))[shoes & ~shoe_white]
    out[shoe_white] = _ramp(lum_all, (148, 140, 188), (208, 202, 238), (244, 242, 255))[shoe_white]

    # Re-pack RGBA preserving original alpha untouched
    result = np.empty_like(rgba)
    result[:, :, :3] = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    result[:, :, 3] = alpha
    Image.fromarray(result, mode="RGBA").save(dst_path)
    print(f"Saved custom Luna texture -> {dst_path}")


if __name__ == "__main__":
    dst_tex = clone_mao_to_luna()
    src_tex = MAO_DIR / "Mao.2048" / "texture_00.png"
    reskin_texture(src_tex, dst_tex)
    print("Luna Live2D model ready:", LUNA_DIR / "Luna.model3.json")
