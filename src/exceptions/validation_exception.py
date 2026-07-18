# Purpose Everything related to data quality

class ValidationException(Exception):
    """
    Base exception for validation errors.
    """
    pass

class MissingFieldException(ValidationException):
    """
    Required field is missing.
    """
    pass

class InvalidFieldException(ValidationException):
    """
    Field contains invalid data.
    """
    pass

class InvalidURLException(ValidationException):
    """
    URL format is invalid.
    """
    pass