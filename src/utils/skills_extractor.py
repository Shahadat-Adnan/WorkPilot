"""
Skills extractor — pulls known tech skills from any job description text.

Strategy: maintain a curated set of skills covering all 15 target roles,
then do case-insensitive substring search against the full description.
Short skill names (C, R, Go) use word-boundary matching via regex to avoid
false positives (e.g. "cache" matching "C").

Called from job_site_scraper._finalize_job() after the description is
fully fetched, so on sites that visit detail pages, skills come from
the rich full description, not just the card snippet.
"""

import re
from functools import lru_cache

# ── Skill registry ─────────────────────────────────────────────────────────────
# Grouped by category for maintainability. Add new skills here only.

_SKILLS: set[str] = {
    # Languages
    "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust",
    "C++", "C#", "Scala", "Kotlin", "Swift", "PHP", "Ruby", "R",

    # Web frontend
    "React", "Angular", "Vue", "Next.js", "Nuxt.js", "Svelte",
    "HTML", "CSS", "Tailwind", "Webpack", "Vite", "Redux",

    # Web backend
    "Node.js", "Django", "Flask", "FastAPI", "Spring Boot",
    "Express", "Laravel", "Rails", "gRPC", "REST API", "GraphQL",
    "Microservices", "WebSockets",

    # Databases
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Cassandra",
    "Elasticsearch", "DynamoDB", "Snowflake", "BigQuery",
    "SQLite", "Oracle", "SQL Server", "ClickHouse", "Pinecone",

    # Cloud & DevOps
    "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Terraform",
    "Ansible", "Jenkins", "GitHub Actions", "GitLab CI", "CircleCI",
    "Linux", "Bash", "Nginx", "Apache", "Helm", "ArgoCD",
    "Prometheus", "Grafana", "Datadog", "New Relic",

    # Data & ML
    "Apache Spark", "Kafka", "Airflow", "dbt", "Hadoop",
    "Databricks", "AWS Glue", "Pandas", "NumPy", "Scikit-learn",
    "TensorFlow", "PyTorch", "Keras", "XGBoost", "LightGBM",
    "Hugging Face", "Transformers", "LangChain", "LangGraph",
    "OpenAI", "MLflow", "Kubeflow", "Feature Store",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "LLM", "RAG", "Embeddings", "Vector Database", "Fine-tuning",
    "Reinforcement Learning", "A/B Testing", "Statistics",
    "Data Warehouse", "ETL", "ELT", "Data Pipeline",

    # BI & Analytics
    "Power BI", "Tableau", "Looker", "Metabase", "Excel",
    "Google Analytics", "Mixpanel", "Amplitude",

    # Blockchain
    "Solidity", "Web3.js", "Ethereum", "Smart Contracts",
    "DeFi", "NFT", "Hyperledger", "Truffle", "Hardhat",
    "Polygon", "Blockchain",

    # Security
    "Penetration Testing", "SIEM", "SOC", "Ethical Hacking",
    "Network Security", "OWASP", "Kali Linux", "Burp Suite",
    "Nmap", "Vulnerability Assessment", "Zero Trust",
    "IAM", "VAPT",

    # Design & Product
    "Figma", "Sketch", "Adobe XD", "Prototyping", "Wireframing",
    "User Research", "Agile", "Scrum", "JIRA", "Confluence",
    "Product Roadmap", "OKR", "Stakeholder Management",

    # General
    "Git", "System Design", "Algorithms", "Data Structures",
    "CI/CD", "API Development", "Unit Testing", "TDD",
    "SQL", "NoSQL",
}

# Skills that are short enough to false-positive on substring search.
# These require a word boundary on both sides.
_WORD_BOUNDARY_SKILLS: set[str] = {
    "R", "C", "Go", "SQL", "API", "CI", "CD", "NLP",
    "AWS", "GCP", "AI", "ML", "LLM", "RAG", "ETL", "ELT",
    "SOC", "IAM", "TDD",
}

# Pre-compile word-boundary patterns for the short skills.
@lru_cache(maxsize=None)
def _build_patterns() -> dict[str, re.Pattern]:
    return {
        skill: re.compile(rf"\b{re.escape(skill)}\b", re.IGNORECASE)
        for skill in _WORD_BOUNDARY_SKILLS
    }


def extract_skills(text: str) -> list[str]:
    """
    Returns a sorted, deduplicated list of recognised tech skills
    found in the given job description text.

    Called after the full description is available, so results are
    meaningfully richer for sites that fetch the full detail page than
    for sites that only expose a short card snippet.
    """

    if not text:
        return []

    found: set[str] = set()
    text_lower = text.lower()
    patterns   = _build_patterns()

    for skill in _SKILLS:
        if skill in _WORD_BOUNDARY_SKILLS:
            if patterns[skill].search(text):
                found.add(skill)
        else:
            if skill.lower() in text_lower:
                found.add(skill)

    return sorted(found)
