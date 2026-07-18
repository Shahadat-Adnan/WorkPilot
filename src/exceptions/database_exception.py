# Purpose Database and storage failures

class DatabaseException(Exception):
    """
    Base exception for database errors.
    """
    pass

class DatabaseConnectionException(DatabaseException):
    """
    Raised when database connection fails.
    """
    pass

class DataInsertException(DatabaseException):
    """
    Raised when record insertion fails.
    """
    pass

class DataFetchException(DatabaseException):
    """
    Raised when fetching records fails.
    """
    pass