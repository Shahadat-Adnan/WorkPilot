"""
Skill extractor for job descriptions.

Uses a curated list of tech skills common in the Indian job market.
Pattern matching with word boundaries avoids false positives
(e.g. "C" matching inside "Cybersecurity").

Called during ingestion so skills are stored in Chroma metadata and
available for retrieval filtering and LLM context — no runtime cost.
"""

import re

# ── Master skill list — covers the Indian tech job market breadth ─────────────
_SKILLS = [
    # Languages
    "Python", "JavaScript", "TypeScript", "Java", "Go", "Golang", "Rust",
    "C\\+\\+", "C#", "Ruby", "Kotlin", "Swift", "Scala", "PHP", "Bash",
    "Shell", "R", "MATLAB", "Dart", "Perl",

    # Frontend
    "React", "Angular", "Vue", "Next\\.js", "Nuxt", "Svelte",
    "HTML", "CSS", "Tailwind", "Bootstrap", "jQuery", "Redux",
    "GraphQL", "REST API", "WebSocket",

    # Backend
    "Node\\.js", "Django", "Flask", "FastAPI", "Spring Boot", "Spring",
    "Express", "Laravel", "NestJS", "Gin", "gRPC",

    # Cloud & DevOps
    "AWS", "Azure", "GCP", "Google Cloud", "Terraform", "Ansible",
    "Docker", "Kubernetes", "Helm", "Jenkins", "GitHub Actions",
    "GitLab CI", "CircleCI", "ArgoCD", "Prometheus", "Grafana",
    "Datadog", "Nginx", "Linux", "CI/CD", "CloudFormation",

    # Data Engineering
    "Apache Spark", "Spark", "Kafka", "Apache Kafka", "Airflow",
    "Apache Airflow", "dbt", "DBT", "Hadoop", "Hive", "Flink",
    "Databricks", "Snowflake", "Redshift", "BigQuery", "Fivetran",
    "Airbyte", "Talend", "Informatica", "SSIS",

    # Databases
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Elasticsearch",
    "Cassandra", "DynamoDB", "Oracle", "SQL Server", "SQLite",
    "Neo4j", "InfluxDB", "CockroachDB",

    # ML / AI
    "TensorFlow", "PyTorch", "Keras", "scikit-learn", "XGBoost",
    "LightGBM", "Hugging Face", "Transformers", "LangChain", "LlamaIndex",
    "OpenAI", "Machine Learning", "Deep Learning", "NLP",
    "Computer Vision", "MLOps", "LLM", "RAG", "Reinforcement Learning",
    "Generative AI", "GenAI", "BERT", "GPT", "Stable Diffusion",
    "Pandas", "NumPy", "Matplotlib", "Seaborn", "SciPy",

    # BI & Analytics
    "Tableau", "Power BI", "Looker", "Metabase", "Superset",
    "Excel", "SQL",

    # Security
    "Penetration Testing", "Pen Testing", "SIEM", "SOC", "CEH",
    "CISSP", "OWASP", "Burp Suite", "Splunk", "Cybersecurity",

    # Tools & Practices
    "Git", "Agile", "Scrum", "JIRA", "Confluence", "Microservices",
    "System Design", "Design Patterns", "CI/CD", "TDD", "DevSecOps",
    "Blockchain", "Solidity", "Web3", "Ethereum",

    # Mobile
    "Flutter", "React Native", "Android", "iOS", "SwiftUI", "Jetpack Compose",
]

# Pre-compile patterns once at import time — regex compilation is expensive.
_PATTERNS = [
    (skill_raw.replace("\\+\\+", "++").replace("\\.", "."),
     re.compile(r"\b" + skill_raw + r"\b", re.IGNORECASE))
    for skill_raw in _SKILLS
]


def extract_skills(description: str) -> list[str]:
    """
    Returns a deduplicated list of recognised tech skills found in the
    description. Preserves the canonical casing from _SKILLS (e.g. always
    'Python', never 'python' or 'PYTHON').
    """

    if not description:
        return []

    found = []
    seen  = set()

    for canonical_name, pattern in _PATTERNS:
        if pattern.search(description) and canonical_name.lower() not in seen:
            found.append(canonical_name)
            seen.add(canonical_name.lower())

    return found
