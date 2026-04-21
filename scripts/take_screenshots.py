"""Take screenshots of the Research Library web UI using Playwright.

Usage:
    python scripts/take_screenshots.py

Requires:
    - Streamlit app running on http://localhost:8501
    - Playwright installed: pip install playwright && playwright install chromium
"""

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

# Output directory
SCREENSHOTS_DIR = Path("docs/screenshots")
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

# Base URL
BASE_URL = "http://localhost:8501"


def take_screenshots():
    """Take screenshots of all main pages."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        
        try:
            # Wait for app to be ready
            print("Connecting to Streamlit app...")
            page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
            time.sleep(3)  # Wait for initial render
            
            # Screenshot 1: Dashboard
            print("Taking dashboard screenshot...")
            page.screenshot(path=str(SCREENSHOTS_DIR / "dashboard.png"), full_page=True)
            
            # Navigate to Search
            print("Taking search screenshot...")
            page.click("text=🔍 Search")
            time.sleep(2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "search.png"), full_page=True)
            
            # Navigate to Chat
            print("Taking chat screenshot...")
            page.click("text=💬 Chat")
            time.sleep(2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "chat.png"), full_page=True)
            
            # Navigate to Documents
            print("Taking documents screenshot...")
            page.click("text=📄 Documents")
            time.sleep(2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "documents.png"), full_page=True)
            
            # Navigate to Concept Graph
            print("Taking concept graph screenshot...")
            page.click("text=🕸️ Concept Graph")
            time.sleep(2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "concept_graph.png"), full_page=True)
            
            print(f"Screenshots saved to {SCREENSHOTS_DIR}")
            
        except Exception as e:
            print(f"Error taking screenshots: {e}")
            # Take error screenshot
            page.screenshot(path=str(SCREENSHOTS_DIR / "error.png"))
        finally:
            browser.close()


if __name__ == "__main__":
    take_screenshots()
