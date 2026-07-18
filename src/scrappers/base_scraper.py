from playwright.sync_api import sync_playwright
from playwright.sync_api import Browser
from playwright.sync_api import Page
from src.config.settings import settings
from src.logging_system.logger import get_logger
from src.exceptions import BrowserInitializationException,BrowserClosedException,PageLoadException
from src.utils import retry_on_failure


class BaseScraper:
    """
    Shared functionality for all scrapers.

    Handles browser lifecycle,
    page loading,
    logging,
    and retry behavior.
    """

    def __init__(self) -> None:

        self.logger = get_logger(self.__class__.__name__)

        self.playwright = None

        self.browser: Browser | None = None

        self.page: Page | None = None

    def start_browser(self) -> None:
        """
        Start Playwright and launch Chromium.
        """

        if self.browser:
            return

        try:

            self.playwright = (sync_playwright().start())

            self.browser = (self.playwright.chromium.launch(headless=settings.HEADLESS_MODE))

            context = self.browser.new_context(
                user_agent=settings.SCRAPER_USER_AGENT,
                viewport={"width": 1366, "height": 768},
                locale="en-US",
                timezone_id="Asia/Kolkata",
                extra_http_headers={
                    "Accept-Language": "en-US,en;q=0.9",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Upgrade-Insecure-Requests": "1",
                },
            )

            # Default Playwright Chromium reports navigator.webdriver=true,
            # which is one of the first things basic bot-detection checks
            # for. Real browsers report it as undefined.
            context.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', { get: () => undefined });"
            )

            self.page = (context.new_page())

            self.logger.info("Browser started.")

        except Exception as exc:

            self.logger.exception("Failed to start browser.")

            raise BrowserInitializationException("Browser initialization failed.") from exc

    @retry_on_failure
    def fetch_page(self, url: str, wait_for_selector: str | None = None) -> str:
        """
        Open a page and return its fully-rendered HTML.

        wait_for_selector is optional. When supplied, Playwright waits
        for that CSS selector to appear in the DOM after the initial
        load before capturing the HTML. Use this for JS-rendered detail
        pages where the content you need isn't in the initial HTML
        skeleton (e.g. React-rendered job description pages).
        """

        if not self.page:
            raise BrowserClosedException("Browser page is not available.")

        try:
            self.logger.info(f"Loading page: {url}")

            self.page.goto(
                url,
                timeout=settings.SCRAPER_TIMEOUT * 1000,
                wait_until="domcontentloaded",
            )

            if wait_for_selector:
                try:
                    self.page.wait_for_selector(
                        wait_for_selector,
                        timeout=8000,
                    )
                except Exception:
                    # Selector didn't appear within the timeout, the page
                    # might be blocked or structured differently. Return
                    # whatever content we have rather than crashing.
                    pass

            return self.page.content()

        except Exception as exc:
            self.logger.exception(f"Failed to load page: {url}")
            raise PageLoadException(f"Unable to load page: {url}") from exc

    def close_browser(self) -> None:
        """
        Close browser resources cleanly.
        """

        try:

            if self.page:
                self.page.close()

            if self.browser:
                self.browser.close()

            if self.playwright:
                self.playwright.stop()

            self.logger.info("Browser closed.")

        except Exception:

            self.logger.exception("Error while closing browser.")
            
        finally:

            self.page = None
            self.browser = None
            self.playwright = None

    def __enter__(self):

        self.start_browser()

        return self

    def __exit__(self,exc_type,exc_value,traceback):

        self.close_browser()