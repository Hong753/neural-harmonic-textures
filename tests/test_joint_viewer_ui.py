"""Optional Playwright exercise of the plane legend across checkpoint refreshes."""
import io
import os
from pathlib import Path

from PIL import Image
import pytest


HTML = Path(__file__).resolve().parents[1] / "scripts/live_preview.html"


def test_overlay_legend_and_following():
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        binary = os.getenv("NHT_TEST_CHROMIUM", pw.chromium.executable_path)
        if not Path(binary).is_file():
            pytest.skip("Install Playwright Chromium or set NHT_TEST_CHROMIUM")
        browser = pw.chromium.launch(executable_path=binary)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        catalog = dict(scene="orange4f", gpu="6", count=9, models=[], stride=.01,
                       capacity=2, notices=[], appearance=False)

        def endpoint(route):
            if route.request.url.endswith("/catalog"):
                route.fulfill(json=catalog)
            elif route.request.url.endswith("/frame"):
                width = 128 * len(route.request.post_data_json["ids"])
                frame = io.BytesIO()
                Image.new("RGB", (width, 96), "#303741").save(frame, "PNG")
                route.fulfill(body=frame.getvalue(), content_type="image/png")
            else:
                route.fulfill(path=HTML)

        def publish(step, spawn=None, refinement=None):
            modes = [("texture", "NHT RGB")]
            if spawn:
                modes.extend([("plane_activity", "Plane activity"), ("plane_gaps", "Undercovered planes"),
                              ("plane_births", "Spawn locations")])
            catalog["models"] = [
                dict(id=f"{kind}{step}", name=f"Latest · {name}", kind=f"latest/{kind}",
                     step=step, **({"spawn": dict(earliest=18000, **spawn)} if kind != "texture" else {}))
                for kind, name in modes]
            if refinement:
                catalog["models"].append(dict(id=f"lidar{step}", name="Latest · LiDAR refinement",
                                               kind="latest/lidar_refinement", step=step,
                                               refinement=refinement))
            page.evaluate("refresh()")

        page.route("http://localhost:8106/**", endpoint)
        page.goto("http://localhost:8106/#key=test")
        page.wait_for_selector("#app")
        button, legend = page.locator("#planes"), page.locator("#planeLegend")
        assert not button.is_visible()
        publish(1)
        assert not button.is_visible()
        publish(1000, dict(total=0, recent=None, step=None))
        button.click()
        assert "First spawn check at 18,000" in legend.inner_text()
        assert "Estimated gaps" in legend.inner_text()
        page.click("#next")
        assert "Undercovered now" in legend.inner_text()
        publish(18000, dict(total=70, recent=70, step=18000))
        assert page.locator("#a").input_value() == "plane_activity18000"
        assert "70 added at 18,000" in legend.inner_text()
        assert "Earlier spawns" not in legend.inner_text()
        publish(24000, dict(total=151, recent=81, step=24000))
        assert "151 spawned across scene" in legend.inner_text()
        assert legend.locator(".planeKey").all_text_contents() == [
            "Undercovered now", "Earlier spawns", "Latest spawns"]
        page.click("#rotate")
        assert legend.is_visible()
        page.keyboard.press("p")
        assert not legend.is_visible()
        page.click("#compare")
        page.select_option("#b", "plane_births24000")
        assert legend.locator(".badge").inner_text() == "B"
        assert "Undercovered now" not in legend.inner_text()
        page.select_option("#a", "plane_gaps24000")
        assert legend.locator(".badge").all_text_contents() == ["A", "B"]
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
        assert page.locator("#stage").bounding_box()["height"] > 240
        publish(30000, dict(total=151, recent=0, step=30000))
        assert "0 added at 30,000" in legend.inner_text()
        assert "Latest spawns" not in legend.inner_text()
        publish(36000, dict(total=151, recent=None, step=36000))
        assert "All spawns" in legend.inner_text()
        assert "Latest count unavailable" in legend.inner_text()
        spawn = dict(total=151, recent=0, step=42000)
        publish(57000, spawn, dict(total=1840, recent=95))
        page.select_option("#a", "lidar57000")
        assert legend.locator(".badge").all_text_contents() == ["A", "B"]
        assert "Earlier pairs" in legend.inner_text() and "Latest pairs" in legend.inner_text()
        assert "1,840 LiDAR pairs · 3,680 mesh sites across scene · 95 added last pass" in legend.inner_text()
        assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
        publish(69000, spawn, dict(total=1840, recent=0))
        assert page.locator("#a").input_value() == "lidar69000"
        assert "Latest pairs" not in legend.inner_text()
        assert "0 added last pass" in legend.inner_text()
        assert not errors
        browser.close()
