"""Optional end-to-end checks for the generated offline HTML, using Playwright."""
import gzip
from pathlib import Path
import shutil
import sys
from playwright.sync_api import sync_playwright


def exercise(page, path, width):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: requests.append(req.url) if req.url.startswith("http") else None)
    page.goto(path.as_uri())
    page.set_default_timeout(5000)

    def txt(name):
        return page.locator("#"+name).text_content()

    def fits():
        return page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    def click(name):
        page.locator("#"+name).click()

    assert not errors, errors
    assert txt("stepName")=="Шаг 402" and txt("difference")=="+0,19756" and fits()
    click("prev")
    assert txt("stepName")=="Шаг 401" and txt("updated")=="0,00000"
    click("before")
    click("next")
    assert "target" not in txt("json") and not page.locator("#response").is_visible()
    assert txt("target")=="" and not page.locator("#download").is_visible()
    click("reveal")
    assert txt("target")=="0,08986"
    click("next")
    assert "100%" in txt("weights") and txt("trust")=="0,19756"
    page.keyboard.press("ArrowLeft")
    assert txt("stepName")=="Шаг 402"
    page.locator("#rawTitle").click()
    assert fits()
    if width==1320:
        with page.expect_download() as info:
            click("download")
        expected = Path(__file__).resolve().parents[2]/"results/exp015w1/detail/compact.jsonl.gz"
        assert info.value.path().read_bytes()==gzip.decompress(expected.read_bytes())
    for n in ("100","1199","800","400"):
        page.locator("#jump").fill(n)
        page.locator("#jump").press("Enter")
        assert txt("stepName")=="Шаг "+n and fits()
    click("all")
    assert "62,24%" in txt("context") and fits()
    for choice in ("p20 quiet","p20 repeat_loss","p20 full","stable quiet","stable full"):
        page.locator("#cases").select_option(value=choice)
        assert page.locator("#counts tr").count()==4 and txt("context") and fits()
    assert "62,37%" in txt("context")
    click("solo")
    assert not errors and not requests, (errors,requests)
    print("PASS offline viewer",width,"px, navigation, hidden answer, six windows")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        for width,height in [(1320,900),(390,844),(320,760)]:
            p = browser.new_page(viewport={"width":width,"height":height},accept_downloads=True)
            exercise(p,Path(sys.argv[1]).resolve(),width)
            p.close()
        browser.close()
