from pydantic import ValidationError
from src.validators.job_schema import JobSchema
from src.exceptions import ValidationException


class JobValidator:

    @staticmethod
    def validate(job_data: dict) -> JobSchema:

        try:

            return JobSchema(**job_data)

        except ValidationError as exc:

            raise ValidationException(f"Invalid job data: {exc}") from exc