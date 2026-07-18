#Purpose Automatic retries,Temporary network failures,Rate limits,Timeouts
# src/utils/retry_handler.py

from tenacity import retry
from tenacity import stop_after_attempt
from tenacity import wait_exponential
from tenacity import retry_if_exception_type

from src.exceptions import (
    PageLoadException
)


retry_on_failure = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1,min=2,max=10),
    retry=retry_if_exception_type(PageLoadException),
    reraise=True
)