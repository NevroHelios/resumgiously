"""Skill extraction adapter.

Prefers the shared C1 matcher (`ml/core/skill_matcher.py`, backed by the skills_dict table). If that module or the
dictionary parquet is missing, falls back to a small hand-written keyword list (FALLBACK) so the slice still runs.
Both expose: match(text) -> [(skill_id, surface, char_pos)], name(skill_id) -> display name, source -> str.
"""
import importlib
import os
import re

from ml.core import contracts

# (skill_id, display name, aliases). Aliases are matched case-insensitively on word boundaries, longest first.
FALLBACK = [
    # languages
    ("fb:python", "Python", ["python"]), ("fb:sql", "SQL", ["sql"]), ("fb:typescript", "TypeScript", ["typescript"]),
    ("fb:javascript", "JavaScript", ["javascript"]), ("fb:java", "Java", ["java"]), ("fb:cpp", "C++", ["c++"]),
    ("fb:rust", "Rust", ["rust"]), ("fb:golang", "Go", ["golang"]), ("fb:scala", "Scala", ["scala"]),
    ("fb:kotlin", "Kotlin", ["kotlin"]), ("fb:swift", "Swift", ["swift"]),
    # LLM / ML
    ("fb:rag", "RAG", ["rag", "retrieval-augmented generation", "retrieval augmented generation", "hierarchical rag"]),
    ("fb:llm_eval", "LLM evaluation", ["llm evaluation", "llm evals", "llm eval", "ragas", "model evaluation", "evals"]),
    ("fb:red_teaming", "Red teaming", ["red-teaming", "red teaming", "adversarial prompting", "jailbreak"]),
    ("fb:ai_safety", "AI safety", ["ai safety", "alignment research"]),
    ("fb:mcp", "MCP", ["mcp", "mcp server", "mcp servers", "model context protocol"]),
    ("fb:tool_calling", "Tool calling", ["tool calling", "tool calls", "tool-call", "tool call", "function calling", "tool-driven"]),
    ("fb:agents", "LLM agents", ["agentic", "llm agents", "ai agents", "agent", "agents", "multi-agent"]),
    ("fb:reranking", "Reranking", ["reranking", "rerank", "reranked", "reranker"]),
    ("fb:hybrid_search", "Hybrid search", ["hybrid search", "hybrid vector search", "bm25", "rrf", "dense retrieval"]),
    ("fb:vector_db", "Vector databases", ["vector database", "vector search", "pinecone", "qdrant", "weaviate", "faiss"]),
    ("fb:semantic_cache", "Semantic caching", ["semantic caching", "semantic cache"]),
    ("fb:structured_outputs", "Structured outputs", ["structured outputs", "structured output", "pydantic"]),
    ("fb:prompt_eng", "Prompt engineering", ["prompt engineering", "prompting"]),
    ("fb:llm", "LLMs", ["llm", "llms", "large language model", "large language models", "openai", "gemini", "ollama"]),
    ("fb:nlp", "NLP", ["nlp", "natural language processing"]),
    ("fb:ml", "Machine learning", ["machine learning", "ml"]), ("fb:dl", "Deep learning", ["deep learning"]),
    ("fb:pytorch", "PyTorch", ["pytorch"]), ("fb:tensorflow", "TensorFlow", ["tensorflow"]),
    ("fb:sklearn", "scikit-learn", ["scikit-learn", "sklearn"]), ("fb:cv", "Computer vision", ["computer vision"]),
    ("fb:anomaly", "Anomaly detection", ["anomaly detection"]),
    ("fb:text2sql", "Text-to-SQL", ["natural-language-to-sql", "text-to-sql", "nl2sql", "nl-to-sql"]),
    ("fb:kaggle", "Kaggle", ["kaggle"]), ("fb:statistics", "Statistics", ["statistics", "statistical"]),
    ("fb:data_analysis", "Data analysis", ["data analysis", "data analytics"]),
    # backend / data / devops
    ("fb:fastapi", "FastAPI", ["fastapi"]), ("fb:nodejs", "Node.js", ["node.js", "nodejs"]),
    ("fb:express", "Express", ["express"]), ("fb:nextjs", "Next.js", ["next.js", "nextjs"]),
    ("fb:react", "React", ["react"]), ("fb:django", "Django", ["django"]), ("fb:flask", "Flask", ["flask"]),
    ("fb:postgres", "PostgreSQL", ["postgresql", "postgres"]), ("fb:redis", "Redis", ["redis"]),
    ("fb:mongodb", "MongoDB", ["mongodb"]), ("fb:mysql", "MySQL", ["mysql"]), ("fb:sqlite", "SQLite", ["sqlite"]),
    ("fb:databricks", "Databricks", ["databricks"]), ("fb:spark", "Spark", ["spark", "pyspark"]),
    ("fb:kafka", "Kafka", ["kafka"]), ("fb:airflow", "Airflow", ["airflow"]),
    ("fb:docker", "Docker", ["docker", "docker compose"]), ("fb:kubernetes", "Kubernetes", ["kubernetes", "k8s"]),
    ("fb:terraform", "Terraform", ["terraform"]), ("fb:aws", "AWS", ["aws", "ec2", "lambda", "s3"]),
    ("fb:gcp", "GCP", ["gcp", "google cloud"]), ("fb:azure", "Azure", ["azure"]),
    ("fb:traefik", "Traefik", ["traefik"]), ("fb:cicd", "CI/CD", ["ci/cd", "gitlab ci", "github actions", "jenkins"]),
    ("fb:linux", "Linux", ["linux"]), ("fb:git", "Git", ["git"]), ("fb:rest", "REST APIs", ["rest api", "rest apis"]),
    ("fb:rate_limit", "Rate limiting", ["rate limits", "rate limiting", "rate limit"]),
    ("fb:caching", "Caching", ["caching", "cache", "caches"]), ("fb:sap", "SAP", ["sap", "sap pm"]),
    ("fb:excel", "Excel", ["excel"]), ("fb:tableau", "Tableau", ["tableau"]), ("fb:powerbi", "Power BI", ["power bi"]),
    # non-engineering, so the fallback is not tech-only
    ("fb:pm", "Project management", ["project management"]), ("fb:product", "Product management", ["product management"]),
    ("fb:marketing", "Marketing", ["marketing", "digital marketing"]), ("fb:seo", "SEO", ["seo"]),
    ("fb:sales", "Sales", ["sales", "business development"]), ("fb:accounting", "Accounting", ["accounting", "bookkeeping"]),
    ("fb:fin_model", "Financial modeling", ["financial modeling", "financial modelling"]),
    ("fb:recruiting", "Recruiting", ["recruiting", "recruitment", "talent acquisition"]),
    ("fb:customer_service", "Customer service", ["customer service", "customer support"]),
    ("fb:consulting", "Consulting", ["consulting"]), ("fb:leadership", "Leadership", ["leadership", "team lead"]),
]


class FallbackMatcher:
    source = "fallback (local keyword list, ~85 skills)"

    def __init__(self):
        self._names = {sid: name for sid, name, _ in FALLBACK}
        alias = {}
        for sid, _, al in FALLBACK:
            for a in al:
                alias[a.lower()] = sid
        self._alias = alias
        alts = sorted(alias, key=len, reverse=True)
        self._re = re.compile(r"(?<![\w+#.-])(" + "|".join(re.escape(a) for a in alts) + r")(?![\w+#-]|\.\w)", re.I)

    def match(self, text):
        return [(self._alias[m.group(1).lower()], m.group(1), m.start()) for m in self._re.finditer(text)]

    def name(self, sid):
        return self._names.get(sid, sid)


class CoreMatcher:
    """Wraps ml.core.skill_matcher; tolerates load() returning an object or configuring module state."""

    def __init__(self, mod, dev):
        if hasattr(mod, "SkillMatcher"):           # current core API: SkillMatcher.load(dev).extract(text)
            obj = mod.SkillMatcher.load(dev=dev)
            self._match = obj.extract
        else:
            obj = mod.load(dev)
            self._match = obj.match if hasattr(obj, "match") else mod.match
        self.source = f"ml.core.skill_matcher (skills_dict, dev={dev})"
        try:
            d = contracts.read("skills_dict", dev=dev, lazy=False).select("skill_id", "name")
            self._names = dict(zip(d["skill_id"].to_list(), d["name"].to_list()))
        except Exception:
            self._names = {}

    def match(self, text):
        return [(str(s), str(sf), int(p)) for s, sf, p in self._match(text)]

    def name(self, sid):
        return self._names.get(sid) or sid


def get_matcher(dev=True, prefer_core=True):
    if prefer_core and os.path.exists(contracts.path("skills_dict", dev=dev)):
        try:
            return CoreMatcher(importlib.import_module("ml.core.skill_matcher"), dev)
        except Exception as e:  # missing module or a broken load: degrade, but say so
            print(f"[onboard_user] core skill matcher unavailable ({type(e).__name__}: {e}); using fallback")
    return FallbackMatcher()
