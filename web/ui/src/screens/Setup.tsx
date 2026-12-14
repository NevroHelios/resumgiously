// Step 1: ways of working, each with its own pay floor, plus where you are based.
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { useNavigate } from "react-router";
import { api, ensureSession, type Meta, type Mode, type Setup } from "../api";
import { Check, Page, Seg, spring } from "../components/ui";
import { LiveKit, useKitQuip } from "../components/LiveKit";
import { setupQuip } from "../kitBrain";
import { useStore } from "../store";

const MODES: [Mode, string, string][] = [
  ["remote", "Remote", "Pyjamas, officially"],
  ["hybrid", "Hybrid", "Some days in an office, for the free coffee"],
  ["onsite", "Onsite", "Every day in an office. Bold."],
];
const SYMBOL: Record<string, string> = { INR: "₹", USD: "$", EUR: "€", GBP: "£", JPY: "¥", AUD: "A$", CAD: "C$", SGD: "S$", AED: "AED" };
const num = (v: string) => (v.trim() === "" ? null : Math.max(0, Math.round(Number(v.replace(/[^\d]/g, ""))) || 0));

export default function SetupScreen() {
  const store = useStore();
  const nav = useNavigate();
  const [s, setS] = useState<Setup>(store.setup);
  const prevS = useRef(s);   // Kit compares the form before and after a burst of edits
  useKitQuip(s, v => { const q = setupQuip(prevS.current, v); prevS.current = v; return q; });
  const [meta, setMeta] = useState<Meta | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { api<Meta>("GET", "/meta").then(setMeta).catch(() => setMeta(null)); }, []);

  const setMode = (m: Mode, patch: Partial<Setup["modes"][Mode]>) => setS(x => ({ ...x, modes: { ...x.modes, [m]: { ...x.modes[m], ...patch } } }));

  async function submit() {
    setErr(null);
    if (!MODES.some(([m]) => s.modes[m].on)) return setErr("Pick at least one way of working.");
    setBusy(true);
    try {
      await ensureSession();
      await api("POST", "/session/{sid}/setup", s);
      store.set({ setup: s });
      store.setMatch(null);   // the server rebuilt the matcher user: today's picks must be fetched again
      nav("/resume");
    } catch (e) { setErr((e as Error).message); }
    setBusy(false);
  }

  const currencies = meta?.currencies?.length ? meta.currencies : Object.keys(SYMBOL);
  const countries = meta?.countries?.length ? meta.countries : [{ code: "IN", name: "India", currency: "INR" }];

  return (
    <Page className="narrow">
      <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
        <div style={{ flex: 1 }}>
          <h1 className="h1">How do you want to work?</h1>
          <p className="lead">Pick every way you'd actually work. Each gets its own pay floor, so lowball offers don't get past Kit.</p>
        </div>
        <div style={{ maxWidth: 280 }}><LiveKit size={72} line="Pay floors are private. Aim high, nobody's watching." /></div>
      </div>

      <div className="row" style={{ marginTop: 28, gap: 22, alignItems: "flex-end" }}>
        <label style={{ width: 220 }}>
          <span className="label">Currency</span>
          <select className="select" value={s.currency} onChange={e => setS({ ...s, currency: e.target.value })}>
            {currencies.map(c => <option key={c} value={c}>{c}{SYMBOL[c] ? ` (${SYMBOL[c]})` : ""}</option>)}
          </select>
        </label>
        <div>
          <span className="label">Pay is shown</span>
          <Seg label="Pay period" value={s.period} onChange={p => setS({ ...s, period: p })}
            options={[["year", "per year"], ["month", "per month"]]} />
        </div>
      </div>

      <div className="stack" style={{ marginTop: 22 }}>
        {MODES.map(([m, title, sub]) => {
          const v = s.modes[m];
          return (
            <motion.div key={m} layout transition={spring} className={"card mode" + (v.on ? " on on-light" : "")}>
              <button type="button" className="box" role="checkbox" aria-checked={v.on} onClick={() => setMode(m, { on: !v.on })}>
                <Check on={v.on} />
                <span>
                  <span className="title" style={{ display: "block" }}>{title}</span>
                  <span className="muted" style={{ fontSize: 15 }}>{sub}</span>
                </span>
              </button>
              <AnimatePresence initial={false}>
                {v.on && (
                  <motion.div className="pay" initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: "auto" }} exit={{ opacity: 0, height: 0 }}
                    transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }} style={{ overflow: "hidden" }}>
                    <label><span className="label" style={{ fontWeight: 600 }}>Minimum</span>
                      <input className="input" inputMode="numeric" value={v.min ?? ""} onChange={e => setMode(m, { min: num(e.target.value) })} />
                    </label>
                    <label><span className="label" style={{ fontWeight: 600 }}>Maximum</span>
                      <input className="input" inputMode="numeric" value={v.max ?? ""} onChange={e => setMode(m, { max: num(e.target.value) })} />
                    </label>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          );
        })}
      </div>

      <div className="row" style={{ marginTop: 26, gap: 22, alignItems: "flex-start" }}>
        <label style={{ width: 260 }}>
          <span className="label">Where are you based?</span>
          <select className="select" value={s.country ?? ""} onChange={e => {
            const c = countries.find(x => x.code === e.target.value);
            setS({ ...s, country: e.target.value || null, currency: c?.currency || s.currency });
          }}>
            {countries.map(c => <option key={c.code} value={c.code}>{c.name}</option>)}
          </select>
        </label>
        <label style={{ width: 260 }}>
          <span className="label">City</span>
          <span className="muted small" style={{ display: "block", margin: "0 0 4px" }}>Optional, helps with hybrid and onsite</span>
          <input className="input" value={s.city ?? ""} onChange={e => setS({ ...s, city: e.target.value || null })} />
        </label>
      </div>

      {err && <p role="alert" style={{ color: "var(--red)", fontWeight: 600, marginTop: 18 }}>{err}</p>}
      <div className="row" style={{ marginTop: 30, gap: 16 }}>
        <button type="button" className="btn primary" onClick={submit} disabled={busy}>Continue</button>
        <button type="button" className="btn" onClick={() => nav("/")}>Back</button>
      </div>
    </Page>
  );
}
