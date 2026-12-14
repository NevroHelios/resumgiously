// Data cleanup and display formatting for job cards (BUILD-SPEC section 7). Pure functions, no DOM.
// The backend sends raw corpus values (slug company names, EURES location codes, messy employment types);
// every screen shows them through these helpers so the cleanup is the same everywhere.

// ---------------------------------------------------------------- numbers
export function fmtNum(n, maxFrac = 0) {
  if (n == null || !Number.isFinite(Number(n))) return "";
  return Number(n).toLocaleString("en-US", { maximumFractionDigits: maxFrac });
}
// Up to `dp` decimals, trailing zeros dropped: 18 -> "18", 1.25 -> "1.25", 2.50 -> "2.5".
const trim = (n, dp) => String(Number(n.toFixed(dp)));

// ---------------------------------------------------------------- company
const titleWord = w => (w ? w[0].toUpperCase() + w.slice(1) : w);

export function cleanCompany(name) {
  let s = name == null ? "" : String(name);
  if (/%[0-9a-f]{2}/i.test(s)) { try { s = decodeURIComponent(s); } catch { /* malformed escape: keep raw */ } }
  s = s.trim();
  if (!s) return "Company not stated";
  // Slug rule (spec 7): no spaces and all lowercase -> title-case. Hyphen/underscore slugs become words.
  if (!/\s/.test(s) && /[a-z]/.test(s) && s === s.toLowerCase()) {
    if (/[-_]/.test(s) && !/[-_]{2}|^[-_]|[-_]$/.test(s)) return s.split(/[-_]/).map(titleWord).join(" ");
    return titleWord(s);
  }
  return s;
}

// ---------------------------------------------------------------- countries and location
export const COUNTRY_NAMES = {
  // EU / EEA / Europe
  AT: "Austria", BE: "Belgium", BG: "Bulgaria", HR: "Croatia", CY: "Cyprus", CZ: "Czechia", DK: "Denmark",
  EE: "Estonia", FI: "Finland", FR: "France", DE: "Germany", GR: "Greece", EL: "Greece", HU: "Hungary",
  IE: "Ireland", IT: "Italy", LV: "Latvia", LT: "Lithuania", LU: "Luxembourg", MT: "Malta", NL: "Netherlands",
  PL: "Poland", PT: "Portugal", RO: "Romania", SK: "Slovakia", SI: "Slovenia", ES: "Spain", SE: "Sweden",
  IS: "Iceland", LI: "Liechtenstein", NO: "Norway", CH: "Switzerland", GB: "United Kingdom", UK: "United Kingdom",
  RS: "Serbia", UA: "Ukraine", TR: "Turkey", AL: "Albania", BA: "Bosnia and Herzegovina", MK: "North Macedonia",
  ME: "Montenegro", MD: "Moldova", BY: "Belarus", RU: "Russia", GE: "Georgia", AM: "Armenia",
  // Americas
  US: "United States", CA: "Canada", MX: "Mexico", BR: "Brazil", AR: "Argentina", CL: "Chile", CO: "Colombia",
  PE: "Peru", UY: "Uruguay", CR: "Costa Rica", EC: "Ecuador",
  // Asia Pacific
  IN: "India", CN: "China", JP: "Japan", KR: "South Korea", SG: "Singapore", HK: "Hong Kong", TW: "Taiwan",
  MY: "Malaysia", ID: "Indonesia", TH: "Thailand", VN: "Vietnam", PH: "Philippines", PK: "Pakistan",
  BD: "Bangladesh", LK: "Sri Lanka", NP: "Nepal", AU: "Australia", NZ: "New Zealand",
  // Middle East and Africa
  AE: "United Arab Emirates", SA: "Saudi Arabia", QA: "Qatar", KW: "Kuwait", BH: "Bahrain", OM: "Oman",
  IL: "Israel", JO: "Jordan", EG: "Egypt", MA: "Morocco", TN: "Tunisia", NG: "Nigeria", KE: "Kenya",
  ZA: "South Africa", GH: "Ghana", ET: "Ethiopia", RW: "Rwanda",
};

export function countryName(code) {
  const c = String(code || "").trim().toUpperCase();
  if (!c) return null;
  if (COUNTRY_NAMES[c]) return COUNTRY_NAMES[c];
  try {
    const n = new Intl.DisplayNames(["en"], { type: "region" }).of(c);
    if (n && n !== c) return n;
  } catch { /* not a region code */ }
  return null;
}

// One EURES/NUTS token: optional "CC:" prefix, then 2 letters + 1 to 3 letters/digits ("DE:DEA1C", "DE712").
const NUTS = /^(?:([A-Z]{2}):)?([A-Z]{2})[A-Z0-9]{1,3}$/;
function nutsCountry(location) {
  const parts = String(location).split(",").map(p => p.trim()).filter(Boolean);
  if (!parts.length) return null;
  let cc = null;
  for (const p of parts) {
    const m = p.match(NUTS);
    if (!m) return null;
    // Without a "CC:" prefix or a digit, only accept a known country prefix ("USA" yes, "NYC" no).
    if (!m[1] && !/\d/.test(p) && !COUNTRY_NAMES[m[2]]) return null;
    cc = cc || m[1] || m[2];
  }
  return cc;
}

export function isEuresCode(location) {
  return !!(location && nutsCountry(location));
}

export function cleanLocation(location, countries) {
  const first = Array.isArray(countries) && countries.length ? countryName(countries[0]) : null;
  const s = location == null ? "" : String(location).trim();
  if (!s) return first || "Location not stated";
  const cc = nutsCountry(s);
  if (cc) return first || countryName(cc) || "Location not stated";
  // Normal place string: drop empty and repeated parts ("Pune, Pune, India" -> "Pune, India").
  const seen = new Set(), out = [];
  for (const p of s.split(",").map(x => x.trim()).filter(Boolean)) {
    const k = p.toLowerCase();
    if (!seen.has(k)) { seen.add(k); out.push(p); }
  }
  return out.length ? out.join(", ") : first || "Location not stated";
}

// ---------------------------------------------------------------- mode
export function modeLabel(mode, countries) {
  switch (mode) {
    case "remote_global": return "Remote, international";
    case "remote_region": {
      const cs = (Array.isArray(countries) ? countries : []).filter(Boolean).slice(0, 3);
      return cs.length ? `Remote (${cs.join(", ")})` : "Remote";
    }
    case "remote_unspecified": return "Remote";
    case "hybrid": return "Hybrid";
    case "onsite": return "Onsite";
    default: return "Onsite (not stated)";
  }
}

// ---------------------------------------------------------------- employment type
const EMP_RULES = [
  [/intern|praktik|apprentice|trainee|stagiaire|werkstudent/, "Internship"],
  [/part|teilzeit/, "Part time"],
  [/full|permanent|regular|vollzeit|festanstellung|unbefristet|indefinido|cdi/, "Full time"],
  [/contract|freelanc|consult|selfemploy|cdd/, "Contract"],
  [/temp|seasonal|fixedterm|befristet|casual/, "Temporary"],
  [/volunt|ehrenamt/, "Volunteer"],
];
function empOne(v) {
  const k = String(v ?? "").toLowerCase().replace(/[^a-z]/g, "");
  if (!k) return null;
  for (const [re, label] of EMP_RULES) if (re.test(k)) return label;
  return null;
}
export function employmentType(raw) {
  if (raw == null) return null;
  let v = raw;
  if (typeof v === "string" && v.trim().startsWith("[")) { try { v = JSON.parse(v); } catch { /* keep string */ } }
  const list = Array.isArray(v) ? v : String(v).split(/[,;/|]/);
  for (const x of list) { const r = empOne(x); if (r) return r; }
  return null;
}

// ---------------------------------------------------------------- pay
const SYMBOLS = {
  USD: "$", EUR: "€", GBP: "£", JPY: "¥", INR: "₹", CNY: "CN¥", KRW: "₩", BRL: "R$", AUD: "A$", CAD: "C$",
  SGD: "S$", NZD: "NZ$", HKD: "HK$", MXN: "MX$", ILS: "₪", PHP: "₱", NGN: "₦", TRY: "₺", UAH: "₴", VND: "₫",
  THB: "฿", TWD: "NT$", ZAR: "R ",
};
const PERIOD = { year: "/ yr", month: "/ mo", hour: "/ hr", week: "/ wk", day: "/ day" };

// Indian digit grouping: 45000 -> "45,000", 1234567 -> "12,34,567".
export function indianGroup(n) {
  const s = String(Math.round(Math.abs(n)));
  if (s.length <= 3) return s;
  const head = s.slice(0, -3), tail = s.slice(-3);
  return head.replace(/\B(?=(\d{2})+(?!\d))/g, ",") + "," + tail;
}
// Lakh and crore, our own formatter (not Intl compact): 1800000 -> "₹18L", 25000000 -> "₹2.5Cr".
export function inr(n) {
  if (n == null || !Number.isFinite(Number(n))) return null;
  n = Math.round(Number(n));
  if (n >= 1e7 || Number((n / 1e5).toFixed(2)) >= 100) return "₹" + trim(n / 1e7, 2) + "Cr";
  if (n >= 1e5) return "₹" + trim(n / 1e5, 2) + "L";
  return "₹" + indianGroup(n);
}
export function money(n, currency = "USD") {
  if (n == null || !Number.isFinite(Number(n))) return null;
  n = Number(n);
  const cur = String(currency || "USD").toUpperCase();
  if (cur === "INR") return inr(n);
  const sym = SYMBOLS[cur] || cur + " ";
  let body;
  if (n >= 1e9) body = trim(n / 1e9, 1) + "B";
  else if (n >= 1e6 || Number((n / 1e3).toFixed(0)) >= 1000) body = trim(n / 1e6, 1) + "M";
  else if (n >= 1e3) body = trim(n / 1e3, n >= 1e5 ? 0 : 1) + "k";
  else body = fmtNum(n, n < 100 ? 2 : 0);
  return sym + body;
}
export function payText(pay, currency = "INR", period = "year") {
  if (!Array.isArray(pay) || pay.length === 0) return null;
  let [lo, hi] = pay.map(x => (x == null || !Number.isFinite(Number(x)) ? null : Number(x)));
  if (lo == null) lo = hi;
  if (hi == null) hi = lo;
  if (lo == null) return null;
  if (hi < lo) [lo, hi] = [hi, lo];
  const a = money(lo, currency), b = money(hi, currency);
  const amt = a === b ? a : `${a} – ${b}`;
  const per = PERIOD[period];
  return per ? `${amt} ${per}` : amt;
}
export function payTitle(card) {
  const raw = card && card.pay_raw ? String(card.pay_raw).trim() : "";
  return raw ? `Converted approximately. Posted: ${raw}` : "Converted approximately";
}

// ---------------------------------------------------------------- dates
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
// "2026-12-10" or an ISO datetime -> local calendar date (no UTC shift). Invalid -> null.
function parseDay(v) {
  if (v == null || v === "") return null;
  if (v instanceof Date) return isNaN(v) ? null : new Date(v.getFullYear(), v.getMonth(), v.getDate());
  const m = String(v).match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (m) return new Date(+m[1], +m[2] - 1, +m[3]);
  const d = new Date(v);
  return isNaN(d) ? null : new Date(d.getFullYear(), d.getMonth(), d.getDate());
}
export function postedText(age_days) {
  if (age_days == null || age_days === "" || !Number.isFinite(Number(age_days))) return null;
  const n = Math.max(0, Math.floor(Number(age_days)));
  if (n === 0) return "Posted today";
  if (n === 1) return "Posted 1 day ago";
  return `Posted ${n} days ago`;
}
export function closesText(valid_through, today = new Date()) {
  const d = parseDay(valid_through), t = parseDay(today);
  if (!d || !t || d < t) return null;
  return `Closes ${MONTHS[d.getMonth()]} ${d.getDate()}${d.getFullYear() !== t.getFullYear() ? ", " + d.getFullYear() : ""}`;
}
export function isExpired(valid_through, today = new Date()) {
  const d = parseDay(valid_through), t = parseDay(today);
  return !!(d && t && d < t);
}

// ---------------------------------------------------------------- level
const LEVEL_TEXT = {
  intern: "Intern", entry: "Entry level", mid: "Mid level", senior: "Senior", lead_staff: "Lead / Staff",
  manager: "Manager", director_plus: "Director+",
};
// employer type groups (ml/slices/ingest_jobs/company GROUP_LABEL): the card tag and the Matches filter
export const COMPANY_GROUPS = [
  ["early_startup", "Early startup"], ["scaleup", "Scale-up"], ["big_tech", "Big Tech"], ["ai_lab", "AI lab"],
  ["enterprise", "Large company"], ["consulting", "Consulting / IT services"],
  ["public_nonprofit", "Public sector / nonprofit"], ["small_business", "Small business"],
];
const COMPANY_TEXT = Object.fromEntries([...COMPANY_GROUPS, ["staffing", "Recruiter"]]);
export function companyText(group) {
  return group ? COMPANY_TEXT[group] || null : null;
}
// experience range stages (Matches filter): "new_grad" exists only as a range
export const EXP_STAGES = [
  ["new_grad", "Student / new grad"], ["exp_0_2", "0-2 years"], ["exp_2_5", "2-5 years"], ["exp_5_10", "5-10 years"],
  ["exp_10_plus", "10+ years"],
];
// one click on a stage -> the next [from, to]: outside the range extends it, an end shrinks it, a middle stage
// becomes the whole range. Shrinking the last stage away keeps it (a range is never empty).
export function nextRange(range, k) {
  const ids = EXP_STAGES.map(([x]) => x);
  let [a, b] = [ids.indexOf(range[0]), ids.indexOf(range[1])];
  const i = ids.indexOf(k);
  if (i < a) a = i;
  else if (i > b) b = i;
  else if (a === b) return [ids[a], ids[b]];
  else if (i === a) a += 1;
  else if (i === b) b -= 1;
  else { a = i; b = i; }
  return [ids[a], ids[b]];
}
export function levelText(level) {
  if (level == null) return null;
  return LEVEL_TEXT[String(level).toLowerCase()] || null;
}

// ---------------------------------------------------------------- fit bars (never the internal score)
export const FIT_SIGNALS = [
  ["retrieval", "Text relevance"], ["title_fit", "Title fit"], ["exp_fit", "Experience fit"],
  ["lang_fit", "Language fit"], ["city", "City fit"], ["arch_fit", "Role-type fit"], ["loc", "Location fit"],
];
export function fitRows(fit) {
  const f = fit || {};
  return FIT_SIGNALS.map(([key, label]) => {
    const v = f[key];
    const n = v == null || v === "" ? NaN : Number(v);
    return { key, label, value: Number.isFinite(n) ? Math.round(Math.min(1, Math.max(0, n)) * 100) : null };
  });
}

// ---------------------------------------------------------------- reasons
// Reason lines come from ml/slices/daily_match/reasons.py, for example:
//   ok:   "Matches 2 of your 8 core skills (...)", "has all 4 must-haves", "mid role, at your level",
//         "Remote (global)", "Pune (IN)", "London, sponsors visa", "no must-have skills listed", "posted 3d ago"
//   warn: "has 3 of 5 must-haves, missing iso 21434", "must-haves: missing X (only 2 listed)",
//         "senior role, 1 step up", "entry role, 2 steps below your level", "seniority not stated",
//         "Remote (region not stated)"
//   risk: "Needs a visa", "no sponsorship"
export function reasonKind(text) {
  const s = String(text ?? "").toLowerCase();
  if (!s) return "ok";
  if (/needs? a visa|visa (is )?(needed|required)|no (visa )?sponsorship|not sponsor|does not sponsor|doesn't sponsor|without sponsorship/.test(s)) return "risk";
  if (/^no must-have skills listed$/.test(s.trim())) return "ok";
  if (/\bmissing\b|steps? up\b|above your level|\bstretch\b|\bbelow\b|\bonly\b|\bnot\b|\bno\b|\bgap\b|\blacks?\b/.test(s)) return "warn";
  return "ok";
}
