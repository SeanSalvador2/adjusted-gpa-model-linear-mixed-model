"""Playwright smoke + interaction test against the BUILT app (vite preview).

Verifies the three required flows:
  1. league table: search filters, and sorting flips order + aria-sort;
  2. calculator: adding a course updates raw vs adjusted GPA;
  3. the identification / honesty caveat is visible.

Run via the webapp-testing helper (server managed for us):
  python scripts/with_server.py --server "npm run preview -- --port 4173" \
      --port 4173 -- python tests-e2e/playwright_smoke.py
"""
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

URL = "http://localhost:4199/"
CHROME = "/opt/pw-browsers/chromium-1194/chrome-linux/chrome"
SHOTS = Path(__file__).resolve().parents[1] / "screenshots"
SHOTS.mkdir(exist_ok=True)

checks = 0


def ok(msg: str) -> None:
    global checks
    checks += 1
    print(f"  PASS  {msg}")


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path=CHROME if os.path.exists(CHROME) else None,
        )
        page = browser.new_page(viewport={"width": 1280, "height": 1600})
        page.goto(URL)
        page.wait_for_load_state("networkidle")

        # ---- hero + honesty caveat present ---------------------------------
        expect(page.get_by_role("heading", level=1)).to_contain_text("hard")
        ok("hero thesis renders")
        expect(page.get_by_text("withholds adjusted GPAs", exact=True)).to_be_visible()
        ok("honesty caveat (withheld adjusted GPAs) visible up front")

        # ---- LEAGUE TABLE ---------------------------------------------------
        table = page.locator("table.league")
        expect(table).to_be_visible()
        first_before = table.locator("tbody tr").first.inner_text()

        # sort by difficulty ascending (default is descending): click its header
        diff_header = page.locator('th:has-text("Difficulty")')
        diff_btn = diff_header.get_by_role("button")
        diff_btn.click()
        page.wait_for_timeout(150)
        assert diff_header.get_attribute("aria-sort") == "ascending", "aria-sort should flip to ascending"
        ok("difficulty header sort sets aria-sort=ascending")
        first_after = table.locator("tbody tr").first.inner_text()
        assert first_before != first_after, "sorting should change the top row"
        ok("sorting reorders the table (top row changed)")

        # search filters down to a single known course
        search = page.get_by_label("Search course or department")
        search.fill("CHEM 232")
        page.wait_for_timeout(200)
        rows = table.locator("tbody tr")
        expect(rows).to_have_count(1)
        expect(rows.first).to_contain_text("CHEM 232")
        ok("search filters league table to CHEM 232")
        page.screenshot(path=str(SHOTS / "01-league-table.png"), full_page=True)
        ok("screenshot 01-league-table.png written")
        search.fill("")

        # ---- CALCULATOR -----------------------------------------------------
        page.get_by_role("tab", name="Adjusted-GPA calculator").click()
        page.wait_for_timeout(150)

        adjusted_box = page.locator(".gpa-box.adjusted .gpa-value")
        raw_box = page.locator(".gpa-box:not(.adjusted) .gpa-value")
        expect(adjusted_box).to_be_visible()
        raw_before = raw_box.inner_text()
        adj_before = adjusted_box.inner_text()
        ok(f"calculator shows raw {raw_before} vs adjusted {adj_before}")

        # add the hardest course with a top grade -> both GPAs must change
        page.get_by_label("Course", exact=True).select_option(label="CHEM 104 · CHEM")
        page.get_by_label("Grade", exact=True).select_option("A")
        page.get_by_role("button", name="Add").click()
        page.wait_for_timeout(200)
        raw_after = raw_box.inner_text()
        adj_after = adjusted_box.inner_text()
        assert raw_after != raw_before, "raw GPA should update after adding a course"
        assert adj_after != adj_before, "adjusted GPA should update after adding a course"
        ok(f"adding CHEM 104 (A) updates raw {raw_before}->{raw_after}, adjusted {adj_before}->{adj_after}")

        # the calculator's withheld note is present
        expect(page.get_by_text("adjusted GPAs were withheld")).to_be_visible()
        ok("calculator surfaces the withheld-on-real-data note")
        page.screenshot(path=str(SHOTS / "02-calculator.png"), full_page=True)
        ok("screenshot 02-calculator.png written")

        # ---- IDENTIFICATION / refusal section ------------------------------
        page.get_by_role("heading", name="When the model refuses").scroll_into_view_if_needed()
        expect(page.get_by_text("insufficient overlap to separate difficulty from cohort")).to_be_visible()
        ok("refusal message visible in identification section")
        expect(page.get_by_text("MATH 447").first).to_be_visible()
        ok("failing anchor MATH 447 shown in honesty panel")

        browser.close()

    print(f"\nALL PLAYWRIGHT CHECKS PASSED: {checks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
