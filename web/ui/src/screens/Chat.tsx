// Step 3: a few optional questions. Kit's messages come grouped beside Kit; one-tap answers under the last one.
// Beside the chat, what Kit currently believes about you; "that's wrong" edits the fact in place (saved via /profile).
import { Fragment, useEffect, useRef, useState, type ReactNode } from "react";
import { AnimatePresence, motion } from "motion/react";
import { useNavigate } from "react-router";
import { api, fixProfile, type ChatMsg, type Chip, type FixField, type Profile, type Setup } from "../api";
import { LiveKit, useKitQuip } from "../components/LiveKit";
import { chatQuip, FACE } from "../kitBrain";
import { Page, spring } from "../components/ui";
import { useStore } from "../store";

// "**bold**" segments, as the server writes them. Text only, never HTML.
function rich(text: string): ReactNode {
  return String(text ?? "").split(/(\*\*[^*]+\*\*)/).map((p, i) =>
    p.startsWith("**") && p.endsWith("**") ? <strong key={i}>{p.slice(2, -2)}</strong> : <Fragment key={i}>{p}</Fragment>);
}

type Turn = { who: "kit"; msgs: ChatMsg[] } | { who: "me"; msg: ChatMsg };
function turns(chat: ChatMsg[]): Turn[] {
  const out: Turn[] = [];
  for (const m of chat) {
    const last = out[out.length - 1];
    if (m.role === "user") out.push({ who: "me", msg: m });
    else if (last && last.who === "kit") last.msgs.push(m);
    else out.push({ who: "kit", msgs: [m] });
  }
  return out;
}

export default function Chat() {
  const store = useStore();
  const nav = useNavigate();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  useKitQuip(text, t => chatQuip(t, store.profile));

  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }); }, [store.chat.length, busy]);

  const goMatches = () => { store.set({ chatDone: true }); nav("/matches"); };

  async function send(display: string, value: string | null, typed: string) {
    if (busy) return;
    setErr(null); setBusy(true);
    const before = store.chat;
    store.set({ chat: [...before, { role: "user", text: display }] });
    try {
      const r = await api<{ new: ChatMsg[]; profile: Profile; done: boolean; setup?: Setup; edited?: boolean }>("POST", "/session/{sid}/chat", { text: typed, value });
      store.set({ chat: [...before, { role: "user", text: display }, ...(r.new || [])], profile: r.profile || store.profile, chatDone: !!r.done,
        ...(r.setup ? { setup: { ...store.setup, ...r.setup } } : {}) });
      store.setMatch(null);   // any answer can change the search (Kit's edit tools change roles, level, filters...)
      setText("");
    } catch (e) {
      store.set({ chat: before });
      setErr((e as Error).message);
    }
    setBusy(false); setPicked(null);
  }

  function pick(c: Chip) {
    if (c.action === "match") return goMatches();
    setPicked(c.label);
    send(c.label, c.value ?? null, c.value != null ? "" : c.label);
  }

  const list = turns(store.chat);
  const lastMsg = store.chat[store.chat.length - 1];

  if (!store.profile) {
    return (
      <Page className="narrow">
        <h1 className="h1">A few quick questions</h1>
        <p className="lead">Kit can't interrogate a resume it hasn't seen. Add yours first.</p>
        <button type="button" className="btn primary" style={{ marginTop: 24 }} onClick={() => nav("/resume")}>Add your resume</button>
      </Page>
    );
  }

  return (
    <Page className="chat-page">
      <h1 className="h1">A few quick questions</h1>
      <p className="lead">Optional. Like flossing, but it actually changes your results. Skip any time.</p>

      <div className="chat-split">
      <div>
      <div className="chat" style={{ marginTop: 28 }} aria-live="polite">
        {list.map((t, ti) => t.who === "me" ? (
          <motion.div key={ti} className="me" initial={{ opacity: 0, x: 16, scale: .96 }} animate={{ opacity: 1, x: 0, scale: 1 }} transition={spring}>
            {t.msg.text}
          </motion.div>
        ) : (
          <div key={ti} className="turn">
            <div className="msgs">
              {t.msgs.map((m, mi) => (
                <Fragment key={mi}>
                  <motion.div className="bub" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ ...spring, delay: mi * 0.12 }}>
                    {rich(m.text)}
                  </motion.div>
                  {m === lastMsg && m.chips && m.chips.length > 0 && (
                    <motion.div className="row wrapr" role="radiogroup" aria-label="Quick answers" style={{ gap: 8 }}
                      initial="hidden" animate="show" variants={{ hidden: {}, show: { transition: { staggerChildren: .04, delayChildren: .15 } } }}>
                      {m.chips.map(c => (
                        <motion.button key={c.label} type="button" role="radio" aria-checked={picked === c.label}
                          className={"chip" + (picked === c.label ? " on" : "")} disabled={busy}
                          variants={{ hidden: { opacity: 0, y: 8 }, show: { opacity: 1, y: 0 } }} onClick={() => pick(c)}>
                          {c.label}
                        </motion.button>
                      ))}
                    </motion.div>
                  )}
                </Fragment>
              ))}
            </div>
          </div>
        ))}
        <AnimatePresence>
          {busy && (
            <motion.div className="turn" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
              <div className="bub" aria-label="Kit is typing"><span className="typing"><i /><i /><i /></span></div>
            </motion.div>
          )}
        </AnimatePresence>
        <div ref={end} />
      </div>

      {err && <p role="alert" style={{ color: "var(--red)", fontWeight: 600 }}>{err}</p>}

      <div className="chat-kit" style={{ marginTop: 22 }}>
        <LiveKit size={56} side="right" expr="think" line="Type away. I read along, and I have opinions." />
      </div>
      <form className="row" style={{ marginTop: 12, gap: 16 }} onSubmit={e => { e.preventDefault(); const t = text.trim(); if (t) send(t, null, t); }}>
        <input ref={input} className="input" aria-label="Your answer" placeholder="Answer, or tell Kit what to change: “switch my roles to AI safety and generalist”" value={text} onChange={e => setText(e.target.value)} disabled={busy} />
        <button type="submit" className="btn primary" disabled={busy || !text.trim()}>Send</button>
      </form>

      <div className="row" style={{ marginTop: 30, gap: 16 }}>
        <button type="button" className="btn primary" onClick={goMatches}>Show my matches</button>
        <button type="button" className="btn" onClick={() => nav("/resume")}>Back</button>
      </div>
      </div>
      <KnowPanel profile={store.profile} />
      </div>
    </Page>
  );
}

// What Kit thinks you are. Each row: Kit's label, the value, and an in-place editor that saves straight to the server.
const LEVELS = ["Intern", "Entry level", "Mid level", "Senior", "Lead / Staff", "Manager", "Director+"];
// "Student / new grad" sets an experience range of new grad only (the profile stage stays 0-2 years); Matches can span stages
const STAGES: [string, string][] = [["new_grad", "Student / new grad"], ["exp_0_2", "0-2 years' experience"], ["exp_2_5", "2-5 years' experience"], ["exp_5_10", "5-10 years' experience"], ["exp_10_plus", "10+ years' experience"]];
type Kind = "text" | "list" | "number" | "level" | "stage" | "skills";
type Fact = { k: FixField; label: string; value: string | null; kind: Kind; draft: string; hint?: string };

function facts(p: Profile): Fact[] {
  const list = (xs?: string[]) => (xs && xs.length ? xs.join(", ") : null);
  return [
    { k: "target", label: "Hunting for", value: p.target ?? null, kind: "text", draft: p.target ?? "", hint: "e.g. ML Engineer / Data Scientist" },
    { k: "level", label: "Kit files you under", value: p.level_label ?? null, kind: "level", draft: String(p.level ?? 2) },
    { k: "exp_years", label: "Years in the trenches", value: p.exp_years != null ? String(Math.round(p.exp_years * 10) / 10) : null, kind: "number", draft: p.exp_years != null ? String(Math.round(p.exp_years * 10) / 10) : "" },
    { k: "stage", label: "Right now you're", value: p.stage_label ?? null, kind: "stage", draft: p.stage ?? "exp_2_5" },
    { k: "languages", label: "Can work in", value: list(p.languages), kind: "list", draft: list(p.languages) ?? "", hint: "comma-separated, e.g. English, German" },
    { k: "skills_removed", label: "Kit's bet on your skills", value: list(p.skills?.slice(0, 6).map(s => s.name)), kind: "skills", draft: "" },
    { k: "avoid", label: "Hard pass on", value: list(p.avoid), kind: "list", draft: list(p.avoid) ?? "", hint: "companies, comma-separated" },
    { k: "reloc_countries", label: "Would move to", value: list(p.reloc_countries), kind: "list", draft: list(p.reloc_countries) ?? "", hint: "countries, e.g. Germany, NL" },
  ];
}

function KnowPanel({ profile }: { profile: Profile }) {
  const store = useStore();
  const rows = facts(profile);
  const prev = useRef<Record<string, string | null> | null>(null);
  const [flash, setFlash] = useState<string[]>([]);
  const [open, setOpen] = useState<FixField | null>(null);
  const [draft, setDraft] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const sig = rows.map(r => r.value).join("|");
  useEffect(() => {
    const now = Object.fromEntries(rows.map(r => [r.k, r.value]));
    const changed = prev.current ? rows.filter(r => prev.current![r.k] !== r.value).map(r => r.k) : [];
    prev.current = now;
    if (!changed.length) return;
    setFlash(changed);
    const r = rows.find(x => x.k === changed[0]);
    if (changed.length === 1 && r?.value) store.say(`Noted: ${r.label.toLowerCase()} is now ${r.value}. I'm learning.`, FACE.happy);
    const t = window.setTimeout(() => setFlash([]), 1600);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig]);

  const edit = (r: Fact) => { setOpen(r.k); setDraft(r.draft); setErr(null); };
  const send = async (k: FixField, value: unknown, close = true) => {
    setSaving(true); setErr(null);
    try {
      const p = await fixProfile(k, value);
      store.set(k === "skills_removed" ? { profile: p, skillsRemoved: value as string[] } : { profile: p });
      store.setMatch(null);   // level, stage, years, languages, skills all change the search: match again on Matches
      if (close) setOpen(null);   // the panel's own "Noted: ..." line confirms it
    } catch (e) { setErr((e as Error).message); }
    finally { setSaving(false); }
  };
  const save = (r: Fact) => {
    const v = r.kind === "list" ? draft.split(",").map(x => x.trim()).filter(Boolean)
      : r.kind === "number" || r.kind === "level" ? Number(draft) : draft.trim();
    if (r.kind === "number" && (draft.trim() === "" || Number.isNaN(v))) { setErr("A number, please. Kit can't count vibes."); return; }
    void send(r.k, v);
  };

  return (
    <aside className="know card" aria-label="What Kit thinks you are">
      <h2 className="h3" style={{ margin: 0 }}>What Kit thinks you are</h2>
      <p className="muted" style={{ fontSize: 13, margin: "6px 0 4px" }}>Updates as you answer. Wrong? Fix it right here.</p>
      <dl>
        {rows.map(r => (
          <div key={r.k} className={"fact" + (flash.includes(r.k) ? " flash" : "") + (open === r.k ? " editing" : "")}>
            <dt>{r.label}</dt>
            {open !== r.k ? <>
              <dd>{r.value ?? <span className="muted">No idea yet</span>}</dd>
              <button type="button" className="linkbtn" onClick={() => edit(r)} aria-label={`That's wrong: ${r.label}`}>that's wrong</button>
            </> : (
              <dd className="fix">
                {r.kind === "skills" ? (
                  <div className="row wrapr" style={{ gap: 6 }}>
                    {(profile.skills || []).slice(0, 14).map(sk => (
                      <button key={sk.name} type="button" className="chip" disabled={saving} aria-label={`Remove ${sk.name}`}
                        onClick={() => send("skills_removed", [...store.skillsRemoved, sk.name], false)}>{sk.name}<span className="x" aria-hidden="true">✕</span></button>
                    ))}
                    {!!store.skillsRemoved.length && (
                      <button type="button" className="linkbtn" disabled={saving} onClick={() => send("skills_removed", [], false)}>put them all back</button>
                    )}
                  </div>
                ) : (
                  <form onSubmit={e => { e.preventDefault(); save(r); }}>
                    {r.kind === "level" ? (
                      <select className="input" value={draft} onChange={e => setDraft(e.target.value)} aria-label={r.label} autoFocus>
                        {LEVELS.map((l, i) => <option key={l} value={i}>{l}</option>)}
                      </select>
                    ) : r.kind === "stage" ? (
                      <select className="input" value={draft} onChange={e => setDraft(e.target.value)} aria-label={r.label} autoFocus>
                        {STAGES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
                      </select>
                    ) : (
                      <input className="input" value={draft} onChange={e => setDraft(e.target.value)} aria-label={r.label} autoFocus
                        inputMode={r.kind === "number" ? "decimal" : undefined} placeholder={r.hint} />
                    )}
                    <div className="row" style={{ gap: 8, marginTop: 6 }}>
                      <button type="submit" className="btn primary sm" disabled={saving}>{saving ? "Saving..." : "Save"}</button>
                      <button type="button" className="btn sm" onClick={() => setOpen(null)}>Never mind</button>
                    </div>
                  </form>
                )}
                {r.kind === "skills" && <button type="button" className="btn sm" style={{ marginTop: 8 }} onClick={() => setOpen(null)}>Done</button>}
                {err && <p className="small" role="alert" style={{ margin: "6px 0 0", color: "var(--red)", fontWeight: 600 }}>{err}</p>}
              </dd>
            )}
          </div>
        ))}
      </dl>
    </aside>
  );
}
