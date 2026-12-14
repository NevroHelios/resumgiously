// App state shared by every screen. The session itself lives on the server; this mirrors what the screens show
// and keeps it across reloads (sessionStorage), plus theme and calm mode (localStorage).
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { Face } from "./components/Kit";
import { REACT } from "./kitBrain";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import type { Card, ChatMsg, Match, Profile, Setup } from "./api";
import { api } from "./api";

export const DEFAULT_SETUP: Setup = {
  modes: { remote: { on: true, min: null, max: null }, hybrid: { on: false, min: null, max: null }, onsite: { on: false, min: null, max: null } },
  currency: "INR", period: "year", country: "IN", city: null,
};

type Persisted = {
  setup: Setup; profile: Profile | null; resumeName: string | null; chat: ChatMsg[]; chatDone: boolean;
  opened: string[]; dismissed: string[]; saved: string[]; skillsRemoved: string[];
};
const EMPTY: Persisted = {
  setup: DEFAULT_SETUP, profile: null, resumeName: null, chat: [], chatDone: false,
  opened: [], dismissed: [], saved: [], skillsRemoved: [],
};
const KEY = "dm-state";
function load(): Persisted {
  try { return { ...EMPTY, ...JSON.parse(sessionStorage.getItem(KEY) || "{}") }; } catch { return EMPTY; }
}

type Sheet = { title: string; body?: string; actions: { label: string; primary?: boolean; danger?: boolean; run: () => void }[] } | null;

type Store = Persisted & {
  match: Match | null;
  jobs: Map<string, Card>;
  theme: "light" | "dark";
  calm: boolean;
  set: (patch: Partial<Persisted>) => void;
  setMatch: (m: Match | null) => void;
  toggleTheme: () => void;
  setCalm: (on: boolean) => void;
  toast: (text: string) => void;
  openSheet: (s: Sheet) => void;
  celebrate: () => void;
  feedback: (card: Card, action: string, extra?: Record<string, string>) => Promise<void>;
  kitSay: KitSay | null;                           // the latest thing Kit said; the page's LiveKit shows it
  say: (line: string, face?: Face) => void;
  reset: () => void;
};

export type KitSay = { line: string; face?: Face; n: number };

const Ctx = createContext<Store | null>(null);
export const useStore = () => {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside StoreProvider");
  return s;
};

export function StoreProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<Persisted>(load);
  const [match, setMatchState] = useState<Match | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() => (localStorage.getItem("dm-theme") as "light" | "dark") || "light");
  const [calm, setCalmState] = useState(() => localStorage.getItem("dm-calm") === "1");
  const [toasts, setToasts] = useState<{ id: number; text: string }[]>([]);
  const [sheet, setSheet] = useState<Sheet>(null);
  const [burst, setBurst] = useState(0);
  const jobs = useRef(new Map<string, Card>()).current;
  const tid = useRef(0);
  const [kitSay, setKitSay] = useState<KitSay | null>(null);
  const say = useCallback((line: string, face?: Face) => setKitSay(k => ({ line, face, n: (k?.n ?? 0) + 1 })), []);

  useEffect(() => { sessionStorage.setItem(KEY, JSON.stringify(state)); }, [state]);
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem("dm-theme", theme); }, [theme]);
  useEffect(() => { document.documentElement.dataset.calm = String(calm); localStorage.setItem("dm-calm", calm ? "1" : "0"); }, [calm]);

  const set = useCallback((patch: Partial<Persisted>) => setState(s => ({ ...s, ...patch })), []);
  const setMatch = useCallback((m: Match | null) => {
    if (m) for (const c of [...m.picks, ...m.more, ...m.programs]) jobs.set(c.uid, c);
    setMatchState(m);
  }, [jobs]);
  const toast = useCallback((text: string) => {
    const id = ++tid.current;
    setToasts(t => [...t, { id, text }]);
    setTimeout(() => setToasts(t => t.filter(x => x.id !== id)), 2400);
  }, []);
  const closeSheet = useCallback(() => setSheet(null), []);
  const celebrate = useCallback(() => { if (!calm) setBurst(b => b + 1); }, [calm]);

  const feedback = useCallback(async (card: Card, action: string, extra: Record<string, string> = {}) => {
    const brief = { title: card.title, company: card.company, url: card.url, location: card.location };
    try { await api("POST", "/session/{sid}/feedback", { uid: card.uid, action, card: brief, ...extra }); }
    catch (e) { toast((e as Error).message); throw e; }
    if (REACT[action]) say(...REACT[action]);
  }, [toast, say]);

  const reset = useCallback(() => { setState(EMPTY); setMatchState(null); jobs.clear(); }, [jobs]);

  const value = useMemo<Store>(() => ({
    ...state, match, jobs, theme, calm, set, setMatch, toast, celebrate, feedback, kitSay, say, reset,
    toggleTheme: () => setTheme(t => (t === "light" ? "dark" : "light")),
    setCalm: setCalmState,
    openSheet: setSheet,
  }), [state, match, jobs, theme, calm, set, setMatch, toast, celebrate, feedback, kitSay, say, reset]);

  return (
    <Ctx.Provider value={value}>
      <MotionConfig reducedMotion={calm ? "always" : "user"}>
        {children}
        <div className="toasts" role="status" aria-live="polite">
          <AnimatePresence>
            {toasts.map(t => (
              <motion.div key={t.id} className="toast" initial={{ opacity: 0, y: 16, scale: .9 }} animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: 8 }} transition={{ type: "spring", stiffness: 420, damping: 26 }}>{t.text}</motion.div>
            ))}
          </AnimatePresence>
        </div>
        <AnimatePresence>{sheet && <SheetView sheet={sheet} close={closeSheet} />}</AnimatePresence>
        {burst > 0 && <Confetti key={burst} />}
      </MotionConfig>
    </Ctx.Provider>
  );
}

function SheetView({ sheet, close }: { sheet: NonNullable<Sheet>; close: () => void }) {
  const first = useRef<HTMLButtonElement>(null);
  const box = useRef<HTMLDivElement>(null);
  // Focus the first action, keep Tab inside the sheet, Escape closes, and focus returns to where it was.
  useEffect(() => {
    const back = document.activeElement as HTMLElement | null;
    first.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") return close();
      if (e.key !== "Tab" || !box.current) return;
      const btns = [...box.current.querySelectorAll<HTMLElement>("button")];
      const i = btns.indexOf(document.activeElement as HTMLElement);
      if (e.shiftKey ? i <= 0 : i === btns.length - 1) { e.preventDefault(); btns[e.shiftKey ? btns.length - 1 : 0].focus(); }
    };
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); back?.focus?.(); };
  }, [close]);
  return (
    <motion.div className="scrim" onClick={close} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <motion.div ref={box} className="sheet" role="dialog" aria-modal="true" aria-label={sheet.title} onClick={e => e.stopPropagation()}
        initial={{ y: "100%" }} animate={{ y: 0 }} exit={{ y: "100%" }} transition={{ type: "spring", stiffness: 380, damping: 34 }}>
        <h2 className="h3" style={{ fontSize: 20 }}>{sheet.title}</h2>
        {sheet.body && <p className="muted small" style={{ margin: "6px 0 0" }}>{sheet.body}</p>}
        <div className="row wrapr" style={{ marginTop: 18 }}>
          {sheet.actions.map((a, i) => (
            <button key={a.label} ref={i === 0 ? first : undefined} type="button"
              className={"btn sm" + (a.primary ? " primary" : "") + (a.danger ? " danger" : "")}
              onClick={() => { close(); a.run(); }}>{a.label}</button>
          ))}
          <button type="button" className="btn sm" onClick={close}>Cancel</button>
        </div>
      </motion.div>
    </motion.div>
  );
}

const CONFETTI_COLORS = ["#ffd43b", "#b4f0d0", "#b9d8ff", "#d9d2ff", "#ffd6d6", "#ff8a3d"];
function Confetti() {
  const bits = useMemo(() => Array.from({ length: 70 }, (_, i) => ({
    i, x: Math.random() * 100, d: 0.9 + Math.random() * 1.1, delay: Math.random() * 0.25,
    rot: (Math.random() - 0.5) * 720, drift: (Math.random() - 0.5) * 160, c: CONFETTI_COLORS[i % CONFETTI_COLORS.length],
  })), []);
  return (
    <div className="confetti" aria-hidden="true">
      {bits.map(b => (
        <motion.i key={b.i} style={{ left: `${b.x}%`, background: b.c }}
          initial={{ y: 0, x: 0, rotate: 0, opacity: 1 }}
          animate={{ y: window.innerHeight + 40, x: b.drift, rotate: b.rot, opacity: [1, 1, 0] }}
          transition={{ duration: b.d + 0.8, delay: b.delay, ease: [0.22, 1, 0.36, 1] }} />
      ))}
    </div>
  );
}
