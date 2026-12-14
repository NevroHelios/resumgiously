// pnpm test
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  cleanCompany, cleanLocation, countryName, modeLabel, employmentType, payText, payTitle, inr, money, indianGroup,
  postedText, closesText, isExpired, levelText, fitRows, reasonKind, fmtNum, isEuresCode, nextRange, companyText,
} from "./format.js";

const TODAY = new Date(2026, 11, 9); // Dec 9 2026, local

// Six fixture jobs from BUILD-SPEC section 8 (reasons and fit illustrative).
const FIX = {
  semgrep: { company: "semgrep", location: null, mode: "remote_global", countries: [], pay: null, employment_type: "Full Time" },
  delta: { company: "Delta Capita", location: "London, United Kingdom", mode: "hybrid", countries: ["GB"], pay: null },
  intangles: { company: "Intangles", location: "Pune, Pune, India", mode: "onsite", countries: ["IN"],
    pay: [1800000, 2000000], pay_raw: "1800000.0–2000000.0 INR", employment_type: "Full Time", level: "mid",
    fit: { retrieval: 0.71, title_fit: 0.64, exp_fit: 0.8, lang_fit: 1, city: 1, arch_fit: 0.58, loc: 1 } },
  hyplus: { company: "HyPlus", location: "DE:DEA1C,DE712", mode: "onsite", countries: ["DE"], pay: null },
  softexpert: { company: "Carreiras SoftExpert", location: "Brazil", mode: "remote_region", countries: ["BR"],
    valid_through: "2026-12-10" },
  zuper: { company: "Zuper", location: "Seattle, WA, United States", mode: "unknown", countries: ["US"] },
};

test("fixtures: section 8 sample jobs", () => {
  assert.equal(cleanCompany(FIX.semgrep.company), "Semgrep");
  assert.equal(modeLabel(FIX.semgrep.mode, FIX.semgrep.countries), "Remote, international");
  assert.equal(cleanLocation(FIX.hyplus.location, FIX.hyplus.countries), "Germany");
  assert.equal(cleanLocation(FIX.intangles.location, FIX.intangles.countries), "Pune, India");
  assert.equal(payText(FIX.intangles.pay, "INR", "year"), "₹18L – ₹20L / yr");
  assert.equal(closesText(FIX.softexpert.valid_through, TODAY), "Closes Dec 10");
  assert.equal(modeLabel(FIX.softexpert.mode, FIX.softexpert.countries), "Remote (BR)");
  assert.equal(modeLabel(FIX.zuper.mode, FIX.zuper.countries), "Onsite (not stated)");
  assert.equal(modeLabel(FIX.delta.mode), "Hybrid");
  assert.equal(cleanCompany(FIX.delta.company), "Delta Capita");
  assert.equal(payText(FIX.semgrep.pay, "INR", "year"), null);
});

test("cleanCompany", () => {
  assert.equal(cleanCompany("semgrep"), "Semgrep");
  assert.equal(cleanCompany("delta-capita"), "Delta Capita");
  assert.equal(cleanCompany("zuper_inc"), "Zuper Inc");
  assert.equal(cleanCompany("HyPlus"), "HyPlus");
  assert.equal(cleanCompany("Delta Capita"), "Delta Capita");
  assert.equal(cleanCompany("acme labs"), "acme labs"); // has spaces: no guessing
  assert.equal(cleanCompany("Caf%C3%A9%20Co"), "Café Co");
  assert.equal(cleanCompany("bad%zzname"), "Bad%zzname");
  assert.equal(cleanCompany("  "), "Company not stated");
  assert.equal(cleanCompany(null), "Company not stated");
  assert.equal(cleanCompany(undefined), "Company not stated");
  assert.equal(cleanCompany("123"), "123");
});

test("cleanLocation", () => {
  assert.equal(cleanLocation("DE:DEA1C,DE712", ["DE"]), "Germany");
  assert.equal(cleanLocation("DE712", []), "Germany");
  assert.equal(cleanLocation("DE:DEA1C,DE712"), "Germany");
  assert.equal(cleanLocation("FR:FR101", null), "France");
  assert.equal(cleanLocation("EL303"), "Greece");
  assert.equal(cleanLocation("NL329,NL33C", ["NL"]), "Netherlands");
  assert.equal(cleanLocation("Pune, Pune, India", ["IN"]), "Pune, India");
  assert.equal(cleanLocation("London, United Kingdom", ["GB"]), "London, United Kingdom");
  assert.equal(cleanLocation("NYC"), "NYC");
  assert.equal(cleanLocation("  Berlin ,, Germany "), "Berlin, Germany");
  assert.equal(cleanLocation("", []), "Location not stated");
  assert.equal(cleanLocation(null, null), "Location not stated");
  assert.equal(cleanLocation(null, ["IN"]), "India");
  assert.equal(cleanLocation("QQ:QQ123"), "Location not stated");
  assert.equal(isEuresCode("DE712"), true);
  assert.equal(isEuresCode("Pune"), false);
  assert.equal(countryName("in"), "India");
  assert.equal(countryName(""), null);
});

test("modeLabel", () => {
  assert.equal(modeLabel("remote_global", ["US"]), "Remote, international");
  assert.equal(modeLabel("remote_region", ["BR"]), "Remote (BR)");
  assert.equal(modeLabel("remote_region", ["DE", "AT", "CH", "NL"]), "Remote (DE, AT, CH)");
  assert.equal(modeLabel("remote_region", []), "Remote");
  assert.equal(modeLabel("remote_unspecified", ["IN"]), "Remote");
  assert.equal(modeLabel("hybrid"), "Hybrid");
  assert.equal(modeLabel("onsite"), "Onsite");
  assert.equal(modeLabel("unknown"), "Onsite (not stated)");
  assert.equal(modeLabel(null), "Onsite (not stated)");
});

test("employmentType", () => {
  assert.equal(employmentType("Full Time"), "Full time");
  assert.equal(employmentType('["fulltime"]'), "Full time");
  assert.equal(employmentType(["fulltime"]), "Full time");
  assert.equal(employmentType("FULL_TIME"), "Full time");
  assert.equal(employmentType("permanent"), "Full time");
  assert.equal(employmentType("PART_TIME"), "Part time");
  assert.equal(employmentType("Teilzeit"), "Part time");
  assert.equal(employmentType("contractor"), "Contract");
  assert.equal(employmentType("Freelance"), "Contract");
  assert.equal(employmentType("TEMPORARY"), "Temporary");
  assert.equal(employmentType("Volunteer"), "Volunteer");
  assert.equal(employmentType("intern"), "Internship");
  assert.equal(employmentType("Praktikum"), "Internship");
  assert.equal(employmentType(["CONTRACTOR", "FULL_TIME"]), "Contract");
  assert.equal(employmentType("vacancy_type_effective"), null);
  assert.equal(employmentType(""), null);
  assert.equal(employmentType(null), null);
  assert.equal(employmentType("[]"), null);
});

test("INR lakh and crore", () => {
  assert.equal(inr(1800000), "₹18L");
  assert.equal(inr(2000000), "₹20L");
  assert.equal(inr(125000), "₹1.25L");
  assert.equal(inr(100000), "₹1L");
  assert.equal(inr(25000000), "₹2.5Cr");
  assert.equal(inr(10000000), "₹1Cr");
  assert.equal(inr(9999999), "₹1Cr");
  assert.equal(inr(45000), "₹45,000");
  assert.equal(inr(999), "₹999");
  assert.equal(inr(null), null);
  assert.equal(indianGroup(1234567), "12,34,567");
  assert.equal(indianGroup(45000), "45,000");
});

test("money in other currencies", () => {
  assert.equal(money(120000, "USD"), "$120k");
  assert.equal(money(4500, "EUR"), "€4.5k");
  assert.equal(money(1250000, "GBP"), "£1.3M");
  assert.equal(money(999999, "USD"), "$1M");
  assert.equal(money(5000000, "JPY"), "¥5M");
  assert.equal(money(90000, "CHF"), "CHF 90k");
  assert.equal(money(45, "USD"), "$45");
  assert.equal(money(450, "usd"), "$450");
});

test("payText", () => {
  assert.equal(payText([1800000, 2000000], "INR", "year"), "₹18L – ₹20L / yr");
  assert.equal(payText([150000, 150000], "INR", "month"), "₹1.5L / mo");
  assert.equal(payText([45000, 60000], "INR", "month"), "₹45,000 – ₹60,000 / mo");
  assert.equal(payText([120000, 150000], "USD", "year"), "$120k – $150k / yr");
  assert.equal(payText([4500, 4500], "EUR", "month"), "€4.5k / mo");
  assert.equal(payText([40, 55], "USD", "hour"), "$40 – $55 / hr");
  assert.equal(payText([2000000, 1800000], "INR", "year"), "₹18L – ₹20L / yr");
  assert.equal(payText([1800000, null], "INR", "year"), "₹18L / yr");
  assert.equal(payText([1800000, 2000000], "INR"), "₹18L – ₹20L / yr");
  assert.equal(payText([1800000, 2000000], "INR", null), "₹18L – ₹20L");
  assert.equal(payText(null, "INR", "year"), null);
  assert.equal(payText([], "INR", "year"), null);
  assert.equal(payText([null, null], "INR", "year"), null);
});

test("payTitle", () => {
  assert.equal(payTitle({ pay_raw: "1800000.0–2000000.0 INR" }), "Converted approximately. Posted: 1800000.0–2000000.0 INR");
  assert.equal(payTitle({ pay_raw: null }), "Converted approximately");
  assert.equal(payTitle(null), "Converted approximately");
});

test("postedText", () => {
  assert.equal(postedText(0), "Posted today");
  assert.equal(postedText(1), "Posted 1 day ago");
  assert.equal(postedText(3), "Posted 3 days ago");
  assert.equal(postedText(2.7), "Posted 2 days ago");
  assert.equal(postedText(null), null);
  assert.equal(postedText(undefined), null);
  assert.equal(postedText(NaN), null);
});

test("closesText and isExpired", () => {
  assert.equal(closesText("2026-12-10", TODAY), "Closes Dec 10");
  assert.equal(closesText("2026-12-09", TODAY), "Closes Dec 9");
  assert.equal(closesText("2026-12-09T23:59:00Z", TODAY), "Closes Dec 9");
  assert.equal(closesText("2027-01-05", TODAY), "Closes Jan 5, 2027");
  assert.equal(closesText("2026-12-08", TODAY), null);
  assert.equal(closesText(null, TODAY), null);
  assert.equal(closesText("not a date", TODAY), null);
  assert.equal(isExpired("2026-12-08", TODAY), true);
  assert.equal(isExpired("2026-12-09", TODAY), false);
  assert.equal(isExpired("2026-12-10", TODAY), false);
  assert.equal(isExpired(null, TODAY), false);
  assert.equal(typeof closesText("2099-01-01"), "string");
});

test("levelText", () => {
  assert.deepEqual(
    ["intern", "entry", "mid", "senior", "lead_staff", "manager", "director_plus"].map(levelText),
    ["Intern", "Entry level", "Mid level", "Senior", "Lead / Staff", "Manager", "Director+"]);
  assert.equal(levelText(null), null);
  assert.equal(levelText("wizard"), null);
});

test("fitRows", () => {
  const rows = fitRows(FIX.intangles.fit);
  assert.deepEqual(rows.map(r => r.key), ["retrieval", "title_fit", "exp_fit", "lang_fit", "city", "arch_fit", "loc"]);
  assert.deepEqual(rows.map(r => r.label), ["Text relevance", "Title fit", "Experience fit", "Language fit", "City fit", "Role-type fit", "Location fit"]);
  assert.deepEqual(rows.map(r => r.value), [71, 64, 80, 100, 100, 58, 100]);
  const odd = fitRows({ retrieval: 1.7, title_fit: -0.2, exp_fit: null, lang_fit: NaN, score: 12.3 });
  assert.deepEqual(odd.map(r => r.value), [100, 0, null, null, null, null, null]);
  assert.equal(odd.length, 7);
  assert.ok(!odd.some(r => r.key === "score"));
  assert.equal(fitRows(null).length, 7);
});

test("reasonKind on real reason strings", () => {
  const ok = ["Matches 2 of your 8 core skills (embedded systems, threat modeling)", "Matches your target role keywords",
    "has all 4 must-haves", "no must-have skills listed", "mid role, at your level", "Remote (global)", "Remote (BR, PT)",
    "Pune (IN)", "Pune (IN), hybrid", "London, sponsors visa", "posted 3d ago",
    "Something a bit different: from your #2 interest (Data platform)", ""];
  const warn = ["has 3 of 5 must-haves, missing iso 21434, tara", "must-haves: missing Kubernetes (only 2 listed)",
    "senior role, 1 step up", "lead_staff role, 2 steps up", "entry role, 1 step below your level",
    "seniority not stated", "Remote (region not stated)", "Include stretch roles", "above your level"];
  const risk = ["Needs a visa", "needs a visa; sponsorship not stated", "JD says no sponsorship"];
  for (const s of ok) assert.equal(reasonKind(s), "ok", s);
  for (const s of warn) assert.equal(reasonKind(s), "warn", s);
  for (const s of risk) assert.equal(reasonKind(s), "risk", s);
  assert.equal(reasonKind(null), "ok");
});

test("fmtNum", () => {
  assert.equal(fmtNum(2260000), "2,260,000");
  assert.equal(fmtNum(1.234, 2), "1.23");
  assert.equal(fmtNum(null), "");
  assert.equal(fmtNum("x"), "");
});

test("nextRange: extend outside, shrink at an end, narrow to a middle stage, never empty", () => {
  assert.deepEqual(nextRange(["exp_0_2", "exp_0_2"], "new_grad"), ["new_grad", "exp_0_2"]);
  assert.deepEqual(nextRange(["new_grad", "exp_0_2"], "exp_5_10"), ["new_grad", "exp_5_10"]);
  assert.deepEqual(nextRange(["new_grad", "exp_5_10"], "new_grad"), ["exp_0_2", "exp_5_10"]);
  assert.deepEqual(nextRange(["new_grad", "exp_5_10"], "exp_5_10"), ["new_grad", "exp_2_5"]);
  assert.deepEqual(nextRange(["new_grad", "exp_5_10"], "exp_0_2"), ["exp_0_2", "exp_0_2"]);
  assert.deepEqual(nextRange(["exp_2_5", "exp_2_5"], "exp_2_5"), ["exp_2_5", "exp_2_5"]);
});

test("companyText labels groups, recruiters, and nothing for unknown", () => {
  assert.equal(companyText("early_startup"), "Early startup");
  assert.equal(companyText("staffing"), "Recruiter");
  assert.equal(companyText(null), null);
  assert.equal(companyText("unknown"), null);
});
