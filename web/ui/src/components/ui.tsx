// Small shared pieces: checkbox, toggle, segmented control, job tags and reason lines, page entrance.
import type { ReactNode } from "react";
import { motion } from "motion/react";
import type { Card, Setup } from "../api";
import { closesText, companyText, employmentType, isExpired, levelText, modeLabel, payText, reasonKind } from "../format.js";

export const spring = { type: "spring", stiffness: 380, damping: 30 } as const;

// Every screen enters the same way: fade up 10px on the mock's slow ease-out.
export function Page({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}>
      {children}
    </motion.div>
  );
}

// Children that appear one after another, 50ms apart.
export const listParent = { hidden: {}, show: { transition: { staggerChildren: 0.05 } } };
export const listItem = { hidden: { opacity: 0, y: 14 }, show: { opacity: 1, y: 0, transition: spring } };

export const Tick = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 12l5 5L20 7" /></svg>
);
export const Chevron = ({ dir = "right" }: { dir?: "right" | "left" }) => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"
    style={{ transform: dir === "left" ? "rotate(180deg)" : undefined }}><path d="M9 6l6 6-6 6" /></svg>
);

export function Check({ on }: { on: boolean }) {
  return <span className={"check" + (on ? " on" : "")} aria-hidden="true">{on && <Tick />}</span>;
}

export function CheckRow({ on, onChange, children }: { on: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <button type="button" role="checkbox" aria-checked={on} className="checkrow" onClick={() => onChange(!on)}>
      <Check on={on} />{children}
    </button>
  );
}

export function Toggle({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label: string }) {
  return <button type="button" role="switch" aria-checked={on} aria-label={label} className="tgl" onClick={() => onChange(!on)}><i /></button>;
}

export function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map(([k, text]) => (
        <button key={k} type="button" aria-pressed={value === k} onClick={() => onChange(k)}>{text}</button>
      ))}
    </div>
  );
}

// Like Seg, but any number of options can be on (each button toggles its own key).
export function Toggles<T extends string>({ value, options, onChange, label }: { value: T[]; options: [T, string][]; onChange: (k: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map(([k, text]) => (
        <button key={k} type="button" aria-pressed={value.includes(k)} onClick={() => onChange(k)}>{text}</button>
      ))}
    </div>
  );
}

const RANK_COLORS = ["var(--yellow-soft)", "var(--blue)", "var(--yellow-soft)", "var(--mint)", "var(--mint)", "var(--lilac)"];
export const rankColor = (rank: number) => RANK_COLORS[(rank - 1) % RANK_COLORS.length];

// Tags in the mock's order: mode, level, pay (or "Pay not listed"), visa, closing date, job type.
// "2000.0–2000.0 INR" -> "2,000 INR"; "1400.0–1500.0 INR" -> "1,400–1,500 INR"
export function rawPay(s: string): string {
  const fmt = (x: string) => { const n = Number(x); return Number.isFinite(n) && x !== "" ? n.toLocaleString("en-US", { maximumFractionDigits: 2 }) : x; };
  const m = s.match(/^([\d.]*)–([\d.]*)\s*(.*)$/);
  if (!m) return s;
  const [lo, hi] = [fmt(m[1]), fmt(m[2])].filter(Boolean);
  return [hi && hi !== lo ? `${lo}–${hi}` : lo, m[3]].filter(Boolean).join(" ");
}

export function JobTags({ card, setup, homeCountries }: { card: Card; setup: Setup; homeCountries: Set<string> }) {
  const mode = String(modeLabel(card.mode, card.countries));
  const lv = levelText(card.level);
  const co = companyText(card.company_group);
  const hasPay = Array.isArray(card.pay) && card.pay.some(x => Number(x) > 0);
  const pay = hasPay ? payText(card.pay, setup.currency, setup.period) : null;
  // pay stated but not converted (e.g. an odd unit): show it as posted rather than "Pay not listed"
  const raw = !pay && card.pay_raw ? rawPay(card.pay_raw) : null;
  // no stated pay: the model's estimate, always labelled as one (never shown like posted pay)
  const est = !pay && !raw && Array.isArray(card.pay_est) && card.pay_est.every(x => Number(x) > 0)
    ? payText(card.pay_est, setup.currency, setup.period) : null;
  const closes = closesText(card.valid_through);
  const remote = String(card.mode || "").startsWith("remote");
  const abroad = (card.countries || []).length > 0 && !(card.countries || []).some(c => homeCountries.has(String(c).toUpperCase()));
  const et = employmentType(card.employment_type) as string | null;
  return (
    <div className="tags">
      <span className="tag">{mode.replace(" (not stated)", "")}</span>
      {lv && <span className="tag">{lv.replace(" level", "")}</span>}
      {co && <span className={"tag" + (card.company_group === "staffing" ? " y" : "")}
        title={card.company_group === "staffing" ? "Posted by a recruiter or staffing agency for a client" : "Employer type, read from the job post"}>{co}</span>}
      {pay ? <span className="tag g" title={card.pay_src === "description" ? "Stated in the job description" : undefined}>{pay}</span>
        : raw ? <span className="tag" title="As posted by the employer">{raw}</span>
        : est ? <span className="tag" title="Pay not listed. Our estimate from similar jobs; the employer may pay more or less.">Est. ~{est}</span>
        : <span className="tag">Pay not listed</span>}
      {card.sponsors_visa === true && <span className="tag g">Sponsors visa</span>}
      {card.sponsors_visa === false && !remote && abroad && <span className="tag r">Needs a visa</span>}
      {closes ? <span className="tag y">{closes}</span> : isExpired(card.valid_through) ? <span className="tag r">Closed</span> : null}
      {et && et !== "Full time" && <span className="tag">{et}</span>}
    </div>
  );
}

const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
export function Reasons({ card, max = 4 }: { card: Card; max?: number }) {
  let rs = (card.reasons || []).filter(r => r && !/^posted /i.test(r));
  if (card.explore) rs = [...rs.filter(r => !/^something a bit different/i.test(r)).slice(0, max - 1), "Different from your usual roles, shown as an explore pick"];
  return (
    <ul className="reasons">
      {rs.slice(0, max).map(r => <li key={r} className={reasonKind(r)}>{cap(r)}</li>)}
    </ul>
  );
}
