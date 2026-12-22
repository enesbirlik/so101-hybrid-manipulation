#!/usr/bin/env python3
"""Printable tags for the table (ids 90..93, 50 mm): the scene camera finds its own pose from them
(so101_perception/scripts/table_tags.py).

    python3 tools/make_table_tags.py [-o ~/so101_data/stickers/masa_etiketleri.pdf]

One A4 page, 600 dpi. Print at 100 % ("actual size"); the 100 mm bar checks the scale. Cut along the
grey lines, tape the four flat on the table inside the camera's view, away from where cubes are put.
Does not touch the servo bus.
"""
import argparse
import os

from PIL import Image, ImageDraw

from make_cube_stickers import A4, DPI, dashed_rect, font, marker, px


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=os.path.expanduser("~/so101_data/stickers/masa_etiketleri.pdf"))
    a = ap.parse_args()
    page = Image.new("L", A4, 255)
    d = ImageDraw.Draw(page)
    side, quiet, cell = px(50), px(10), px(70)
    import cv2
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    for n, k in enumerate((90, 91, 92, 93)):
        x, y = px(25) + (n % 2) * px(85), px(30) + (n // 2) * px(90)
        dashed_rect(d, x, y, x + cell, y + cell, px(2), 3)
        page.paste(marker(dic, k, side), (x + quiet, y + quiet))
        d.text((x + quiet, y + cell + px(1)), f"id {k}", fill=0, font=font(px(4)))
    y = px(225)
    d.line([(px(25), y), (px(125), y)], fill=0, width=px(0.5))
    d.text((px(25), y + px(3)), "100 mm - print at 100 % / %100 ölçekte yazdır", fill=0, font=font(px(4)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    page.save(a.out, resolution=DPI)
    print(a.out)


if __name__ == "__main__":
    main()
