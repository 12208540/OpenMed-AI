import asyncio
from playwright.async_api import async_playwright

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        # use file URI to avoid cache entirely
        await page.goto("file:///Users/rohan/Desktop/ChatbotProject/frontend/index.html")
        await page.wait_for_timeout(2000)
        await page.screenshot(path="raw_layout.png", full_page=True)
        await browser.close()

asyncio.run(main())
