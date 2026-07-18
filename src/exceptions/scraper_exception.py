# Purpose Everything related to scraping failures

class ScraperException(Exception):
    """
    Base exception for all scraper-related errors.
    """
    pass

class PageLoadException(ScraperException):
    """
    Raised when a page fails to load.
    """
    pass

class RequestTimeoutException(ScraperException):
    """
    Raised when a request exceeds timeout limit.
    """
    pass

class BlockedByWebsiteException(ScraperException):
    """
    Raised when anti-bot protection is detected.
    """
    pass

class ParsingException(ScraperException):
    """
    Raised when HTML parsing fails.
    """
    pass

class BrowserInitializationException(ScraperException):
    """
    Browser failed to initialize.
    """
    pass

class BrowserClosedException(ScraperException):
    """
    Raised when an operation is attempted on a closed browser.
    """
    pass