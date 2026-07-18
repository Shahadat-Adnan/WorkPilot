from src.config.sites.base import SiteConfig, SiteSelectors
from src.config.sites.linkedin import LINKEDIN_CONFIG

SITE_REGISTRY: dict[str, SiteConfig] = {
    "linkedin": LINKEDIN_CONFIG,
}
