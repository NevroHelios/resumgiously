// Step 2: upload or paste the resume, watch Kit read it, then check the skills it found.
import { useEffect, useRef, useState, type DragEvent } from "react";
import { AnimatePresence, motion } from "motion/react";
import { useNavigate } from "react-router";
import { api, ensureSession, getSid, type ChatMsg, type Profile, fixProfile } from "../api";
import { Kit } from "../components/Kit";
import { Page, spring } from "../components/ui";
import { LiveKit } from "../components/LiveKit";
import { FACE, resumeQuip } from "../kitBrain";
import { useStore } from "../store";

const OK_EXT = /\.(pdf|docx|txt|md|markdown)$/i;
const MAX_BYTES = 8 * 1024 * 1024;
const READING = ["Checking for anything odd", "Finding sections, dates and skills", "Working out your level, gently", "Ignoring the font choice"];

type Res = { profile: Profile; chat: ChatMsg[]; file: string; parse_ms: number };

export default function Resume() {
  const store = useStore();
  const nav = useNavigate();
  const input = useRef<HTMLInputElement>(null);
  const [phase, setPhase] = useState<"pick" | "paste" | "reading">("pick");
  const [over, setOver] = useState(false);
  const [text, setText] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [line, setLine] = useState(0);

  useEffect(() => {
    if (phase !== "reading") return;
    const t = setInterval(() => setLine(l => (l + 1) % READING.length), 1400);
    return () => clearInterval(t);
  }, [phase]);

  async function send(file: File | null) {
    setErr(null);
    if (file) {
      if (!OK_EXT.test(file.name)) return setErr("That file type is not supported. Use PDF, DOCX, TXT or Markdown.");
      if (file.size > MAX_BYTES) return setErr("That file is over 8 MB. Try a smaller export, or paste the text.");
    } else if (!text.trim()) return setErr("Paste your resume text first.");
    const fd = new FormData();
    if (file) fd.append("file", file, file.name); else fd.append("text", text);
    setPhase("reading"); setLine(0);
    try {
      const fresh = !getSid();
      await ensureSession();
      if (fresh) await api("POST", "/session/{sid}/setup", store.setup);   // new server session: give it the setup first
      const r = await api<Res>("POST", "/session/{sid}/resume", fd);
      store.set({ profile: r.profile, chat: r.chat || [], chatDone: false, resumeName: r.file, skillsRemoved: [] });
      store.setMatch(null);
      setPhase("pick");
    } catch (e) {
      setErr((e as Error).message);
      setPhase(file ? "pick" : "paste");
    }
  }

  const onDrop = (e: DragEvent) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) send(f); };
  const skills = (store.profile?.skills || []).filter(s => !store.skillsRemoved.includes(s.name));
  // Hide it at once, then tell the server so matching drops it too.
  const removeSkill = (name: string) => {
    const next = [...store.skillsRemoved, name];
    store.set({ skillsRemoved: next });
    store.say(`Bye, ${name}. Never liked it anyway.`, FACE.smug);
    fixProfile("skills_removed", next).then(p => { store.set({ profile: p, skillsRemoved: next }); store.setMatch(null); })
      .catch(e => { store.set({ skillsRemoved: next.filter(n => n !== name) }); store.toast((e as Error).message); });
  };
  const done = !!store.profile && phase === "pick";

  return (
    <Page className="narrow">
      <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
        <div style={{ flex: 1 }}>
          <h1 className="h1">Add your resume</h1>
          <p className="lead">PDF, DOCX, TXT or Markdown, up to 8 MB. Or paste it. Kit has read worse.</p>
        </div>
        <div style={{ maxWidth: 300 }}>
          <LiveKit size={72} expr={phase === "reading" ? "sniff" : "think"}
            line={phase === "reading" ? "Reading. Don't watch, it makes me nervous." : resumeQuip(store.profile)?.[0] ?? "Drop it in. I've seen worse. Not many, but some."}
            face={phase === "reading" ? undefined : resumeQuip(store.profile)?.[1]} />
        </div>
      </div>

      <div style={{ marginTop: 26 }}>
        <AnimatePresence mode="wait">
          {phase === "reading" ? (
            <motion.div key="reading" className="card dashed drop" role="status" aria-live="polite"
              initial={{ opacity: 0, scale: .98 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }}>
              <div className="row" style={{ gap: 18 }}>
                <Kit expr="sniff" size={74} float />
                <div>
                  <div className="h3">Reading your resume</div>
                  <AnimatePresence mode="wait">
                    <motion.div key={line} className="muted" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: .22 }}>
                      {READING[line]}
                    </motion.div>
                  </AnimatePresence>
                </div>
              </div>
            </motion.div>
          ) : phase === "paste" ? (
            <motion.div key="paste" className="card dashed" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
              <label className="label" htmlFor="paste" style={{ fontWeight: 700 }}>Paste your resume</label>
              <textarea id="paste" className="textarea" rows={9} value={text} onChange={e => setText(e.target.value)} autoFocus />
              <div className="row" style={{ marginTop: 14 }}>
                <button type="button" className="btn sm primary" onClick={() => send(null)}>Read it</button>
                <button type="button" className="btn sm" onClick={() => setPhase("pick")}>Upload a file instead</button>
              </div>
            </motion.div>
          ) : (
            <motion.button key="pick" type="button" className={"card dashed drop" + (over ? " over" : "")}
              onClick={() => input.current?.click()} onDragOver={e => { e.preventDefault(); setOver(true); }}
              onDragLeave={() => setOver(false)} onDrop={onDrop}
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
              <div className="row" style={{ gap: 18 }}>
                <div>
                  <div className="h3">{done ? store.resumeName || "Your resume" : "Drop your resume here"}</div>
                  <div className="muted">{done ? "Read it. Drop another file to replace it." : "or click to choose a file"}</div>
                </div>
              </div>
            </motion.button>
          )}
        </AnimatePresence>
        <input ref={input} type="file" accept=".pdf,.docx,.txt,.md,.markdown" hidden
          onChange={e => { const f = e.target.files?.[0]; e.target.value = ""; if (f) send(f); }} />
        {phase === "pick" && (
          <button type="button" className="back" style={{ marginTop: 12 }} onClick={() => setPhase("paste")}>Paste the text instead</button>
        )}
      </div>

      {err && <p role="alert" style={{ color: "var(--red)", fontWeight: 600 }}>{err}</p>}

      <AnimatePresence>
        {done && (
          <motion.section className="card" style={{ marginTop: 20 }} aria-labelledby="found-h"
            initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={spring}>
            <div className="row">
              <h2 id="found-h" className="h3">What Kit found</h2>
              <span className="spacer" />
              <span className="muted small">Tap a skill to remove it</span>
            </div>
            <p className="muted small" style={{ margin: "4px 0 14px" }}>Check this before Kit runs with it. Wrong skills get you wrong jobs, and nobody wants that interview.</p>
            <motion.div className="row wrapr" style={{ gap: 8 }} layout>
              <AnimatePresence>
                {skills.map(s => (
                  <motion.button key={s.name} type="button" className="chip" layout aria-label={`Remove ${s.name}`}
                    initial={{ opacity: 0, scale: .8 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: .6 }} transition={spring}
                    onClick={() => removeSkill(s.name)}>
                    {s.name}<span className="x" aria-hidden="true">✕</span>
                  </motion.button>
                ))}
              </AnimatePresence>
              {!skills.length && <span className="muted small">No skills left. That's a choice. Upload again to start over.</span>}
            </motion.div>
          </motion.section>
        )}
      </AnimatePresence>

      <div className="row" style={{ marginTop: 26, gap: 16 }}>
        <button type="button" className="btn primary" disabled={!done} onClick={() => nav("/chat")}>Looks right, continue</button>
        <button type="button" className="btn" onClick={() => nav("/setup")}>Back</button>
      </div>
    </Page>
  );
}
