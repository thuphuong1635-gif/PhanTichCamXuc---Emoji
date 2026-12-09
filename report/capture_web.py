"""Chụp ảnh giao diện web thực nghiệm (cần web đang chạy ở http://127.0.0.1:5000)."""

from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "screenshots"
OUT.mkdir(exist_ok=True)
URL = "http://127.0.0.1:5000"

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1180, "height": 800}, device_scale_factor=2)
    pg.goto(URL)
    pg.wait_for_load_state("networkidle")
    pg.screenshot(path=OUT / "web1_giao_dien.png", full_page=True)

    pg.select_option("#model", "LR")
    pg.select_option("#variant", "sent")
    pg.fill("#text", "@united we landed 😊")
    pg.screenshot(path=OUT / "web2_nhap_binh_luan.png", full_page=True)
    pg.click(".go")
    pg.wait_for_selector(".verdict")
    pg.screenshot(path=OUT / "web3_ket_qua_tich_cuc.png", full_page=True)

    pg.select_option("#model", "SVM")
    pg.fill("#text", "@united you lost my bag again :( 😡")
    pg.click(".go")
    pg.wait_for_selector(".verdict.v0")
    pg.screenshot(path=OUT / "web4_ket_qua_tieu_cuc.png", full_page=True)

    pg.click("[data-tab=metrics]")
    pg.wait_for_selector("#mt tbody tr")
    pg.screenshot(path=OUT / "web5_ket_qua_mo_hinh.png", full_page=True)
    b.close()
print("ok")
