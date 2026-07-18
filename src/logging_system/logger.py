import logging


def get_logger(
    name: str
) -> logging.Logger:
    """
    Returns a logger instance
    for the requested module.
    """

    return logging.getLogger(name)