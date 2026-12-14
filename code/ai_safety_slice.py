"""Count (and extract) the AI-safety part of the corpus. Polars (Rust) over the Parquet corpus: seconds, not minutes.
Usage:  uv run code/ai_safety_slice.py [corpus/jobs_corpus_<date>.parquet]
Writes  corpus/ai_safety_jobs_<date>.parquet  (each row gets `ai_safety_tier`) and prints counts.

Tiers (a job gets the first that applies):
  A  tagged "AI safety & policy" on the 80,000 Hours board or Probably Good
  B  any job at a dedicated AI-safety / AI-governance organisation (ORGS below, seeded from the employers behind
     tier-A listings), wherever it was posted (its own ATS board, a feed, a career page)
  C  a safety / alignment / policy / security / evals role at a frontier AI lab (Anthropic, OpenAI, Google DeepMind...)
  D  an AI-safety-type role at any other employer, judged from the title
  E  the description talks about AI safety, alignment research or AI x-risk (broad, noisier)
Frontier-lab jobs that are not safety roles are counted as `lab_other` and left out of the slice file.
"""
import re, sys, time
import polars as pl

def norm(s): return re.sub(r"[\W_]+", "", str(s or "").casefold())

ORGS = """Apollo Research|FAR AI|FAR.AI|LawZero|Safe AI Netherlands|BlueDot Impact|BlueDot|Pivotal Research|Center for AI Safety|
Center for AI Safety (CAIS)|PauseAI|Pause AI|Kairos Project|Epoch AI|Intelligence Security Laboratories|Transluce|SL5 Task Force|Goodfire|
Goodfire AI|Gray Swan|Gray Swan AI|CivAI|AI Policy Network|The AI Policy Network|Andon Labs|Trajectory Labs|Trajectory Labs, PBC|AI Digest|
UK Government, AI Security Institute|AI Security Institute|AI Security Institute (AISI)|Artificial Intelligence Underwriting Company|
Future of Life Foundation|Future of Life Institute|The Future of Life Institute|Palisade Research|METR|Model Evaluation and Threat Research|
Tarbell Center for AI Journalism|MATS Research|ML Alignment & Theory Scholars (MATS)|The Midas Project|Meridian Labs|Stop the AI Race|
AI Verification and Evaluation Research Institute|Windfall Trust|Institute for Law & AI|Lightcone Infrastructure|AI Alignment Foundation|
General-Purpose AI Policy Lab|Redwood Research|Cambridge Boston Alignment Initiative|Syntony|Foresight Institute|Center on Long-Term Risk|
Arcadia Impact|AI Whistleblower Initiative|Lyptus Research|Survival & Flourishing Corp|Survival and Flourishing|
Center for AI Risk Management & Alignment (CARMA)|Center for AI Risk Management and Alignment|Responsible AIxBio Collaborative|
Americans for Responsible Innovation|AIXI Labs|Atlas Computing|Compassion Aligned Machine Learning|Encode AI|Evitable|
Le Centre pour la Sécurité de l'IA|Centre Pour la Sécurité de l'IA (CeSIA)|CeSIA|ML4Good|London Initiative for Safe AI|Collective Intelligence Project|
Institute for AI Policy and Strategy|Tilde Research|SaferAI|Alignment Research Center|AI Security Bootcamp|Mathematical AI Safety Institute|
Beneficial AI Foundation|GovAI|Centre for the Governance of AI|Centre for the Governance of AI (GovAI)|Global Shield|Secure AI Futures Lab|
AI Safety Quest|Forethought|Haize Labs|Legal Advocates for Safe Science and Technology|Heron AI Security|Concordia AI|Sophron Research|
AI Futures Project|Machine Intelligence Research Institute|Machine Intelligence Research Institute (MIRI)|Principles of Intelligence|
Good Ancestors New Zealand|Partnership on AI|Partnership on AI (PAI)|Cambridge Digital Minds|Intelligence Rising|European Network For AI Safety|
Brakethrough Fellowship|Cooperative AI Foundation|Cooperative AI Foundation (CAIF)|Control AI|ControlAI|AI Safety Awareness Project|
London AI Safety Research Labs|London Interface for AI Safety|China AI Safety and Development Association|AIGS Canada|AISafety.com|
Propensity Labs|Golden Gate Institute for AI|Eleos AI Research|Safe AI Germany|AI Safety Asia|AI Alignment Network|Forecasting Research Institute|
Timaeus|Timaeus (Now Resolution)|Successif|Zurich AI Safety|Supervised Program for Alignment Research (SPAR)|Secure AI Project|AI Safety Connect|
AI Evaluation Programme|EU AI Office|Alignment Research Engineer Accelerator|Geodesic Research|Toronto AI Safety Initiative|AI Plans|
Apart Research|Lens Academy|Safe AI Forum|Centre for Long-Term Resilience|SecureBio|Coefficient Giving|Open Philanthropy|
Longview Philanthropy|80,000 Hours|Conjecture|Gladstone AI|AI Objectives Institute|Center for AI Policy|
Center for Security and Emerging Technology|Leap Labs|Cadenza Labs|Pattern Labs|Gradient Institute|Safe Superintelligence|
apolloresearch|far-ai|farai|grayswan|haizelabs|apartresearch|lensacademy|goodfire|transluce|metr|redwoodresearch|epochai|lawzero|
palisaderesearch|andonlabs|bluedot|matsresearch|constellation-institute|aisi|matsprogram|grayswanai|whitecircle|themidasproject|
centerforartificialintelligencesafetyinc|centerforaisafety|intelligence-security-laboratories|aidigest|goldengateinstituteforai|
kairos-project|epoch-ai""".replace("\n", "")
TLD = r"\.(org|com|ai|io|net|co|uk)$"
ORG_KEYS = sorted({k for x in ORGS.split("|") if len(k := norm(re.sub(TLD, "", x.strip().lower()))) >= 4})
# short or generic names: only when the job came from an impact board or a career page
AMBIG = sorted({norm(x) for x in "Constellation|Irregular|Encode|Kairos|Epoch|Principia|Iliad|Resolution|Simplex|Fathom|Astera|CAIS|"
                "Alice|Faculty|Exponential|Neo Research|Robocurve|Sequent|Humanis|Outcapped|Irreplaceable|Amodo Design|Valthos|"
                "Lucid Computing|10a Labs|SASH|Nightingale Collective|Lila Sciences|P-Zero Research|Iliad|Mycelium".split("|")})
# exact names, so Coherent Solutions / Cohere Health / Xaira Therapeutics don't count as labs
LAB_EXACT = ["anthropic", "openai", "deepmind", "googledeepmind", "xai", "mistral", "mistralai", "cohere", "thinkingmachines",
             "thinkingmachineslab", "reflectionai", "safesuperintelligence"]
LAB_PREFIXES = ["anthropic", "openai"]  # openai-foundation, openai-deployment-company, ...

SAFETY_TITLE = (r"(?i)\b(safety|alignment|interpretab\w*|red[- ]?team\w*|safeguards?|trust\s*(&|and)?\s*safety|frontier\s+risk|preparedness|"
                r"evals?|evaluations?|governance|policy|responsible\s+(ai|scaling)|model\s+welfare|societal\s+impacts?|security)\b")
AI_ROLE_TITLE = (r"(?i)\b(ai|a\.i\.|ml|llm|agi|frontier|models?)\b[^|]{0,30}\b(safety|alignment|governance|policy|evals?|evaluations?|"
                 r"interpretab\w*|red[- ]?team\w*)\b|\b(alignment|interpretability)\s+(research|engineer|scientist)|"
                 r"\bai\s+safety\b|\bai\s+governance\b|\bai\s+policy\b|\bai\s+red[- ]?team")
DESC = (r"(?i)\bai\s+safety\b|\balignment\s+research|\bexistential\s+risks?\b|\bcatastrophic\s+risks?\s+from\s+(advanced\s+)?ai|"
        r"\bai\s+alignment\b|\btransformative\s+ai\b|\bfrontier\s+ai\s+(safety|risk|governance)|\bmisaligned\s+ai")

def main(fn):
    t0 = time.time()
    day = re.search(r"\d{4}-\d{2}-\d{2}", fn).group(0)
    df = pl.scan_parquet(fn).with_columns(
        # company is a display name, an ATS slug or a domain: drop %20 and the TLD, then non-alphanumerics
        co=pl.col("company").str.to_lowercase().str.replace_all("%20", "", literal=True).str.replace(TLD, "")
            .str.replace_all(r"[\W_]+", ""),
        tagged=pl.col("source").is_in(["eawork", "probablygood"]) & pl.col("extra").cast(pl.String).str.contains(r"(?i)ai safety"),
    )
    is_lab = pl.col("co").is_in(LAB_EXACT) | pl.any_horizontal([pl.col("co").str.starts_with(p) for p in LAB_PREFIXES])
    tier = (pl.when(pl.col("tagged")).then(pl.lit("A"))
            .when((pl.col("source") == "govai") | pl.col("co").is_in(ORG_KEYS)
                  | (pl.col("co").is_in(AMBIG) & pl.col("source").is_in(["eawork", "probablygood", "careerpage"]))).then(pl.lit("B"))
            .when(is_lab & pl.col("title").str.contains(SAFETY_TITLE)).then(pl.lit("C"))
            .when(is_lab).then(pl.lit("lab_other"))
            .when(pl.col("title").str.contains(AI_ROLE_TITLE)).then(pl.lit("D"))
            .when(pl.col("description").str.slice(0, 20000).str.count_matches(DESC) >= 2).then(pl.lit("E"))  # 2+ mentions, not one boilerplate line
            .otherwise(None))
    hits = df.with_columns(ai_safety_tier=tier).filter(pl.col("ai_safety_tier").is_not_null()).drop("co", "tagged").collect()
    print(f"scanned {fn} in {time.time() - t0:.1f}s\n")
    summary = (hits.group_by("ai_safety_tier").agg(jobs=pl.len(), restricted=pl.col("restricted").sum(),
                                                    employers=pl.col("company").n_unique()).sort("ai_safety_tier"))
    print(summary)
    with pl.Config(tbl_rows=40, fmt_str_lengths=60, tbl_width_chars=160):
        for t in ["A", "B", "C", "lab_other", "D", "E"]:
            h = hits.filter(pl.col("ai_safety_tier") == t)
            print(f"\n== tier {t}: {h.height:,} jobs")
            print(h.group_by("source").len().sort("len", descending=True).head(8))
            print(h.group_by("company").len().sort("len", descending=True).head(20))
            if t in ("C", "D", "E"): print(h.select("title", "company", "source").sample(min(12, h.height), seed=1))
    out = f"corpus/ai_safety_jobs_{day}.parquet"
    hits.filter(pl.col("ai_safety_tier") != "lab_other").write_parquet(out, compression="zstd")
    print("\nwrote", out, f"({time.time() - t0:.1f}s total)")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "corpus/jobs_corpus_2026-12-07.parquet")
