"""Coarse job domain from the title (C16 `domain`), until C6 archetypes -> domains exist.

COPIED verbatim from code/tech_share.py (IT_RE, TECH_RE) and code/gen_synthetic_users.py (DOMAINS) so this slice stays
self-contained; tests/test_domains.py fails if the originals drift. Order matters: first match wins.
"""
import polars as pl

IT_RE = (r"(?i)software|develop(er|ment engineer)|programm(er|ierer|eur|ista|atore)|\bcoder\b|devops|\bsre\b|site reliability|"
         r"data (scien\w*|engineer\w*|analy\w*)|machine learning|\bml\b|\bai\b|\bllm|deep learning|computer vision|"
         r"full[- ]?stack|front[- ]?end|back[- ]?end|web (developer|designer)|\bios\b|android|mobile developer|"
         r"\bit\b|i\.t\.|information technology|it[- ](support|specialist|administrator|consultant|engineer|manager)|"
         r"system(s)? (administrator|engineer|analyst)|sysadmin|network (engineer|administrator)|database|\bdba\b|"
         r"cyber|security engineer|cloud|platform engineer|\bqa\b|test (engineer|automation)|tester|scrum master|"
         r"salesforce|\bsap\b|erp (consultant|developer)|solutions? architect|tech lead|\bcto\b|"
         # German, French, Spanish/Portuguese, Italian, Dutch, Polish
         r"entwickler|informatik\w*|fachinformatiker|systemadministrator|anwendungsbetreuer|"
         r"d[ée]veloppeur|informaticien|ing[ée]nieur (logiciel|syst[eè]mes|r[ée]seau|devops|donn[ée]es)|"
         r"desarroll?ador|desenvolvedor|programador|analista (de sistemas|programador)|inform[áa]tic[oa]|engenheiro de (software|dados)|"
         r"sviluppatore|sistemista|ontwikkelaar|informaticus|programista|informatyk|administrator (system|sieci)|"
         # Russian
         r"программист|разработчик|системный администратор|сисадмин|тестировщик|1с|аналитик данных|"
         r"инженер-программист|специалист по информационн|информационн\w* технолог|web-|веб-|"
         # Japanese
         r"エンジニア|プログラマ|開発|インフラ|データサイエン|情報システム")
TECH_RE = (r"(?i)engineer|ingenieur|ing[ée]nieur|ingeniero|engenheiro|ingegnere|inżynier|инженер|"
           r"technician|techniker|technicien|t[ée]cnico|tecnico|technik|техник|"
           r"mechanic|mechaniker|m[ée]canicien|mec[áa]nico|механик|electrician|elektri(ker|k)|[ée]lectricien|electricista|электрик|"
           r"electronic|elektronik|электрон|machinist|cnc|welder|schwei[sß]er|soudeur|soldador|сварщик|"
           r"draftsman|konstrukt|constructeur|проектировщик|technolog|технолог|lab(oratory)? (technician|analyst)|chemist|chemiker|химик")

DOMAINS = [
    ("data_ml", True, r"(?i)data scien|machine learning|\bml\b|\bai\b|\bllm|deep learning|data engineer|analytics engineer|data analy|statistic|аналитик данных"),
    ("software_it", True, IT_RE),
    ("research_science", True, r"(?i)research|scientist|chemist|biolog|physicist|laborator|forsch|chercheur|investigador|научн|лаборант"),
    ("engineering_other", True, TECH_RE),
    ("product_design", True, r"(?i)product (manager|owner)|designer|\bux\b|\bui\b|дизайнер"),
    ("healthcare", False, r"(?i)nurse|doctor|physician|medical|clinical|pharmac|pflege|krankenschwester|infirmi|enfermer|врач|медсест|фельдшер|therap|dental|caregiver|care (assistant|worker)|санитар"),
    ("education", False, r"(?i)teacher|tutor|lecturer|professor|lehrer|erzieher|enseignant|profesor|docente|учител|педагог|воспитател|преподават"),
    ("sales", False, r"(?i)sales|account executive|account manager|business development|vendedor|verkäufer|vertrieb|commercial|продаж|торгов"),
    ("marketing_growth", False, r"(?i)marketing|growth|\bseo\b|content|brand|social media|маркетолог|smm"),
    ("finance", False, r"(?i)financ|accountant|accounting|auditor|controller|treasury|invest|banking|buchhalt|comptab|contador|contabil|бухгалтер|экономист|финанс"),
    ("consulting_strategy", False, r"(?i)consult|strategy|berater|conseil|консультант"),
    ("hr_people", False, r"(?i)\bhr\b|human resources|recruit|talent|people (partner|ops)|personal(referent|sachbearbeiter)|\brh\b|кадр|подбор"),
    ("legal", False, r"(?i)legal|lawyer|attorney|paralegal|jurist|avocat|abogad|юрист"),
    ("operations_logistics", False, r"(?i)operations|logistic|warehouse|supply chain|driver|fahrer|chauffeur|conductor|motorista|водител|lager|courier|кладовщик|экспедитор"),
    ("hospitality_retail", False, r"(?i)retail|store|cashier|kassierer|waiter|kellner|hotel|barista|cook|chef|koch|cuisinier|cocinero|повар|официант|продавец|кассир"),
    ("trades_manufacturing", False, r"(?i)operator|bediener|op[ée]rat|operario|оператор|рабоч|monteur|installer|plumber|carpenter|maler|construction|\bbau|строител|cleaner|reinigung|уборщ|слесар|сборщик"),
    ("admin_support", False, r"(?i)assistant|administrat|office|reception|customer (service|support)|call cent|secretar|sachbearbeiter|секретар|администратор"),
]
OTHER = "other"


def domain_expr(title: str = "title", fallback: str | None = "department") -> pl.Expr:
    """Polars expression: first DOMAINS regex hitting the title; if none, try the fallback column; else 'other'."""
    def chain(col):
        e = pl.lit(None, pl.String)
        for name, _, pat in reversed(DOMAINS):
            e = pl.when(pl.col(col).fill_null("").str.contains(pat)).then(pl.lit(name)).otherwise(e)
        return e
    e = chain(title)
    if fallback:
        e = pl.coalesce(e, chain(fallback))
    return pl.coalesce(e, pl.lit(OTHER))
