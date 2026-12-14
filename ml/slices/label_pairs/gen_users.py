"""Synthetic TECHNICAL resumes written by the local LLM from a persona grid (stage x archetype x country).

Every resume is a fictional person: the prompt gives only a persona spec (stage, archetype, anchor skills, a twist), never
real resume text. Output files follow eval/users/real_demo.txt: header lines user_id/stage/country/target/source, a blank
line, then plain-text sections, so onboard_user's parser reads them unchanged.
"""
import os
import random
import re

from ml.core.contracts import PERSONA_STAGES as STAGES   # personas keep the 7 pre-merge stages

OUT_DIR = "eval/users/synthetic_tech"

# archetype -> (label, weight, skill pool, typical target titles)
ARCHETYPES = {
    "ml_ai": ("ML / AI engineer", 0.13, ["PyTorch", "LLMs", "RAG", "fine-tuning (LoRA)", "MLOps", "computer vision", "NLP",
              "Hugging Face Transformers", "vector databases", "model evaluation", "CUDA", "recommender systems",
              "LangChain / LangGraph", "MLflow", "ONNX", "TensorFlow", "agents and tool calling"],
              ["machine learning engineer", "AI engineer", "applied scientist", "LLM engineer", "computer vision engineer"]),
    "backend": ("backend engineer", 0.14, ["Java", "Spring Boot", "Go", "Python", "Django", "FastAPI", "Node.js", "PostgreSQL",
                "Kafka", "Redis", "microservices", "gRPC", "REST API design", "AWS", "Kubernetes", "C#/.NET", "Rust"],
                ["backend engineer", "software engineer (backend)", "platform engineer", "Java developer", "Go engineer"]),
    "frontend": ("frontend engineer", 0.09, ["React", "TypeScript", "Next.js", "Vue.js", "Angular", "CSS / Tailwind",
                 "accessibility", "web performance", "Redux", "GraphQL", "Storybook", "Jest / Playwright", "design systems"],
                 ["frontend engineer", "React developer", "UI engineer", "web developer"]),
    "fullstack": ("full-stack engineer", 0.10, ["React", "Node.js", "TypeScript", "Python", "PostgreSQL", "MongoDB",
                  "Next.js", "Docker", "AWS", "Ruby on Rails", "PHP / Laravel", "GraphQL", "CI/CD"],
                  ["full-stack developer", "software engineer", "product engineer"]),
    "data_eng": ("data engineer", 0.09, ["Apache Spark", "Airflow", "dbt", "SQL", "Snowflake", "BigQuery", "Kafka",
                 "Databricks", "Python", "data modeling", "AWS Glue", "Delta Lake", "Flink", "ETL pipelines"],
                 ["data engineer", "analytics engineer", "big data engineer"]),
    "devops_sre": ("DevOps / SRE", 0.08, ["Kubernetes", "Terraform", "AWS", "GCP", "Azure", "Prometheus / Grafana",
                   "CI/CD (GitHub Actions, GitLab CI, Jenkins)", "Linux", "Ansible", "Helm", "observability", "incident response",
                   "Bash", "Go"], ["DevOps engineer", "site reliability engineer", "cloud engineer", "platform engineer"]),
    "data_sci": ("data scientist", 0.07, ["Python", "pandas", "scikit-learn", "statistics", "A/B testing", "SQL",
                 "XGBoost", "forecasting", "causal inference", "PyTorch", "experiment design", "R"],
                 ["data scientist", "machine learning scientist", "quantitative analyst"]),
    "data_analyst": ("data analyst", 0.07, ["SQL", "Excel", "Power BI", "Tableau", "Python", "pandas", "Looker",
                     "dashboarding", "stakeholder reporting", "Google Analytics", "statistics"],
                     ["data analyst", "business intelligence analyst", "product analyst"]),
    "mobile": ("mobile engineer", 0.06, ["Kotlin", "Swift", "SwiftUI", "Jetpack Compose", "Flutter", "React Native",
               "iOS", "Android", "Firebase", "mobile CI", "offline sync"],
               ["Android developer", "iOS engineer", "mobile developer", "Flutter developer"]),
    "qa": ("QA / test automation engineer", 0.05, ["Selenium", "Cypress", "Playwright", "Java", "Python", "pytest",
           "API testing (Postman)", "JMeter", "test planning", "CI integration", "Appium"],
           ["QA automation engineer", "SDET", "test engineer"]),
    "security": ("security engineer", 0.05, ["penetration testing", "SIEM (Splunk)", "cloud security", "OWASP",
                 "threat modeling", "Burp Suite", "incident response", "IAM", "Python", "network security", "SOC operations"],
                 ["security engineer", "SOC analyst", "application security engineer", "penetration tester"]),
    "embedded": ("embedded / firmware engineer", 0.04, ["C", "C++", "RTOS", "ARM Cortex-M", "embedded Linux", "CAN bus",
                 "device drivers", "FPGA / Verilog", "MATLAB / Simulink", "AUTOSAR", "I2C/SPI/UART"],
                 ["embedded software engineer", "firmware engineer", "embedded systems engineer"]),
    "cloud_platform": ("cloud / infrastructure engineer", 0.03, ["AWS", "Azure", "GCP", "networking", "Terraform",
                       "Kubernetes", "serverless", "cost optimisation", "Python"], ["cloud engineer", "solutions architect", "infrastructure engineer"]),
}

# share of technical (non-restricted) jobs whose location mentions the country, measured on the 2026-12-07 tech set
COUNTRY_W = {"US": 50.9, "IN": 10.8, "UK": 8.0, "DE": 8.2, "NL": 3.0, "FR": 3.7, "ES": 3.8, "PL": 3.9, "remote": 16.4}
CITIES = {
    "US": ["San Francisco", "New York", "Seattle", "Austin", "Boston", "Chicago", "Atlanta", "Denver", "Raleigh"],
    "IN": ["Bengaluru", "Hyderabad", "Pune", "Chennai", "Gurugram", "Mumbai", "Noida", "Kolkata", "Ahmedabad"],
    "UK": ["London", "Manchester", "Edinburgh", "Bristol", "Cambridge", "Leeds"],
    "DE": ["Berlin", "Munich", "Hamburg", "Frankfurt", "Stuttgart", "Cologne"],
    "NL": ["Amsterdam", "Rotterdam", "Utrecht", "Eindhoven", "The Hague"],
    "FR": ["Paris", "Lyon", "Toulouse", "Nantes", "Grenoble"],
    "ES": ["Madrid", "Barcelona", "Valencia", "Malaga", "Seville"],
    "PL": ["Warsaw", "Krakow", "Wroclaw", "Gdansk", "Poznan"],
}
REMOTE_HOME = {"BR": "Sao Paulo", "PT": "Lisbon", "RO": "Bucharest", "UA": "Kyiv", "PK": "Lahore", "NG": "Lagos",
               "AR": "Buenos Aires", "MX": "Guadalajara", "CA": "Toronto", "ZA": "Cape Town", "PH": "Manila",
               "EG": "Cairo", "TR": "Istanbul", "VN": "Ho Chi Minh City", "KE": "Nairobi", "GR": "Athens"}
# core group (3rd year .. 2-5 years) heavier, per ML_COMPONENTS "Users at three scales"
STAGE_W = {"year_1": 0.08, "year_3_4": 0.18, "new_grad": 0.16, "exp_0_2": 0.18, "exp_2_5": 0.18, "exp_5_10": 0.13,
           "exp_10_plus": 0.09}
STAGE_SPEC = {
    "year_1": ("a 1st or 2nd year undergraduate (graduating 2029 or 2030)", "coursework, 1-3 small projects, clubs or "
               "hackathons; at most one short informal internship or none", "0"),
    "year_3_4": ("a final or pre-final year student graduating in 2027", "1-2 internships plus projects", "0-1"),
    "new_grad": ("a fresh graduate (graduated mid 2026) looking for a first full-time role", "1-3 internships, a thesis or "
                 "capstone, projects", "0-1"),
    "exp_0_2": ("an early-career engineer with about 1-2 years of full-time work", "1 full-time job (maybe 2), earlier "
                "internships", "1-2"),
    "exp_2_5": ("an engineer with 3-5 years of full-time work", "2-3 jobs", "3-5"),
    "exp_5_10": ("a senior engineer with 6-9 years of experience", "3-4 jobs, recent ones senior titles", "6-9"),
    "exp_10_plus": ("a very experienced engineer with 11-18 years of experience", "4-6 jobs, recent ones staff/lead/"
                    "principal or manager titles; older jobs can be summarised", "11-18"),
}
TWISTS = ["switched into tech from mechanical / civil / electrical engineering", "bootcamp graduate after a non-CS degree",
          "did a master's degree abroad", "left a PhD program after 2 years", "self-taught with open-source contributions",
          "had a 1-year career gap (family / health) that is explained briefly", "worked as a freelancer for a while",
          "started at a large IT services company before moving to a product company", "worked at an early-stage startup that shut down",
          "strong competitive programming record", "moved countries once for work"]
PIVOTS = {"backend": "ml_ai", "fullstack": "ml_ai", "data_analyst": "data_sci", "data_sci": "ml_ai", "qa": "backend",
          "frontend": "fullstack", "devops_sre": "security", "data_eng": "ml_ai", "embedded": "ml_ai", "mobile": "fullstack",
          "security": "devops_sre", "ml_ai": "data_sci", "cloud_platform": "devops_sre"}

SYSTEM = "You write realistic, specific, plain-text resumes for fictional people. You never copy real people."

FORMAT = """Output format (plain text only, no markdown, no asterisks, no '#'):
target: <one line: the roles they are looking for now, in their own words>

Education
<Institution, City>  <Mon YYYY> – <Mon YYYY or Expected Mon YYYY>, <degree>, <grade if relevant>

Technical Skills
<Category>: <item>, <item>, ...
(3-5 category lines)

Experience
<Company>, <Job title>, <City or Remote>, <Mon YYYY> – <Mon YYYY or Present>
- <bullet with concrete outcome and numbers>
(2-4 bullets per job, most recent job first; omit this whole section if they have no experience)

Projects
<Project name> | <tech stack>
- <bullet>

Achievements
<one line each; optional>

Rules: no name, email, phone or links. Today is December 2026, so dates must be consistent with that. Use plausible local universities and a mix of real well-known and invented small companies for that country. Keep it to about 350-550 words."""


def sample_specs(n, seed=7):
    rng = random.Random(seed)
    arch_keys = list(ARCHETYPES)
    arch_w = [ARCHETYPES[a][1] for a in arch_keys]
    # countries: proportional to the corpus, with a floor of 3% so each market has users
    cw = {k: max(v / sum(COUNTRY_W.values()), 0.03) for k, v in COUNTRY_W.items()}
    specs = []
    for i in range(n):
        stage = rng.choices(list(STAGE_W), weights=list(STAGE_W.values()))[0]
        arch = rng.choices(arch_keys, weights=arch_w)[0]
        market = rng.choices(list(cw), weights=list(cw.values()))[0]
        if market == "remote":
            country = rng.choice(list(REMOTE_HOME))
            city = REMOTE_HOME[country]
        else:
            country, city = market, rng.choice(CITIES[market])
        label, _, pool, titles = ARCHETYPES[arch]
        anchors = rng.sample(pool, k=min(len(pool), rng.randint(4, 6)))
        r = rng.random()
        if r < 0.65:
            target_hint = f"wants {rng.choice(titles)} roles"
        elif r < 0.85:
            p = PIVOTS[arch]
            target_hint = (f"wants to move toward {ARCHETYPES[p][0]} roles (has some side projects in it) while staying "
                           f"open to {rng.choice(titles)} roles")
        else:
            target_hint = "is open to most software / data roles that fit their skills"
        if market == "remote":
            target_hint += "; only remote roles (lives outside the big hiring hubs)"
        elif rng.random() < 0.15:
            target_hint += "; prefers remote or hybrid"
        twist = rng.choice(TWISTS) if rng.random() < 0.3 else None
        specs.append(dict(user_id=f"rsyn:{i + 1:04d}", stage=stage, arch=arch, market=market, country=country, city=city,
                          anchors=anchors, target_hint=target_hint, twist=twist, seed=seed * 100000 + i))
    return specs


def persona_prompt(s):
    who, shape, yrs = STAGE_SPEC[s["stage"]]
    lines = [f"Write the resume of a fictional {ARCHETYPES[s['arch']][0]}: {who}.",
             f"Based in {s['city']}, {s['country']}. Career shape: {shape} (total professional years: {yrs}).",
             f"Their core skills include: {', '.join(s['anchors'])} (add other skills that naturally go with these).",
             f"Job search: {s['target_hint']}."]
    if s["twist"]:
        lines.append(f"Background detail: {s['twist']}.")
    lines.append("Make the bullets specific (systems built, scale, metrics), varied and believable for this level; "
                 "do not inflate a student into a senior engineer.")
    return "\n".join(lines) + "\n\n" + FORMAT


_MD = re.compile(r"(\*\*|__|^#+\s*|`)", re.M)


def clean(text: str):
    """-> (target, body) or None if the output is unusable."""
    t = _MD.sub("", text).replace("\r\n", "\n").strip()
    t = re.sub(r"^\s*[•●▪]\s*", "- ", t, flags=re.M)
    t = "\n".join(l.rstrip() for l in t.split("\n"))
    t = re.sub(r"\n\s*(Note|Notes|Disclaimer)\s*:.*\Z", "", t, flags=re.S | re.I)
    m = re.search(r"^\s*target\s*:\s*(.+)$", t, re.M | re.I)
    if not m:
        return None
    target = m.group(1).strip()
    body = t[m.end():].strip()
    heads = [h for h in ("Education", "Technical Skills", "Experience", "Projects") if re.search(rf"^{h}\s*:?\s*$", body, re.M)]
    if "Education" not in heads or "Technical Skills" not in heads or len(body) < 600:
        return None
    if re.search(r"@\w+\.\w+|\+\d[\d\s-]{8,}|linkedin\.com|github\.com/", body):
        body = re.sub(r"\S+@\S+|\+\d[\d\s-]{8,}|\S*linkedin\.com\S*|\S*github\.com/\S*", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return target, body


def render(s, target, body, model_name):
    note = {"year_1": "1st-2nd year student", "year_3_4": "final year, graduating 2027", "new_grad": "graduated 2026",
            "exp_0_2": "0-2 years of work", "exp_2_5": "2-5 years of work", "exp_5_10": "5-10 years of work",
            "exp_10_plus": "10+ years of work"}[s["stage"]]
    assert s["stage"] in STAGES
    loc = f"   (based in {s['city']}{'; remote-only market' if s['market'] == 'remote' else ''})"
    return (f"user_id: {s['user_id']}\nstage: {s['stage']}   ({note})\ncountry: {s['country']}{loc}\ntarget: {target}\n"
            f"source: synthetic, {model_name}, persona {s['arch']}/{s['stage']}/{s['market']}, seed {s['seed']}\n\n{body}\n")


def file_path(user_id, out_dir=OUT_DIR):
    return os.path.join(out_dir, user_id.replace(":", "_") + ".txt")
