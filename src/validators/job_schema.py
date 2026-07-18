from pydantic import BaseModel, HttpUrl, Field
from datetime import datetime
from typing import Optional


class JobSchema(BaseModel):

    title: str = Field(min_length=2)

    company: str = Field(min_length=2)

    location: Optional[str] = None

    description: str = Field(min_length=10)

    source: str

    url: HttpUrl

    scraped_at: datetime

    posted_at: Optional[str] = None

    # Extracted by skills_extractor from the job description text.
    skills: Optional[list[str]] = None

    # Extracted by salary_extractor from the job description text.
    # Stored as raw matched string e.g. "10-15 LPA", "₹12L - ₹18L PA".
    # None when not found (very common — many postings say "Not Disclosed").
    salary: Optional[str] = None
