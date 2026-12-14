// One job: why Kit picked it, skills, the posting, pay, a calm pre-apply checklist, and apply / save / not for me.
import { useEffect, useMemo, useState } from "react";
import { motion } from "motion/react";
import { Link, useNavigate, useParams } from "react-router";
import { api, type Card, type Match } from "../api";
import { Kit } from "../components/Kit";
import { CheckRow, Chevron, JobTags, Page, Reasons, listItem, listParent } from "../components/ui";
import { cleanCompany, cleanLocation, payText } from "../format.js";
import { LiveKit } from "../components/LiveKit";
import { jobQuip } from "../kitBrain";
import { useStore } from "../store";

const NOT_FOR_ME: [string, string][] = [["company", "The company"], ["role", "The role"], ["level", "The level"], ["location", "The location"], ["pay", "The pay"], ["other", "Something else"]];

export default function JobDetail() {
  const { uid = "" } = useParams();
  const store = useStore();
  const nav = useNavigate();
  const [card, setCard] = useState<Card | undefined>(() => store.jobs.get(uid));
  const [missing, setMissing] = useState(false);
  const [checks, setChecks] = useState([false, false, false]);
  const saved = store.saved.includes(uid);

  // Reloaded straight onto this page: fetch today's match once to find the card (poll while the index warms up).
  const { setMatch } = store;
  useEffect(() => {
    if (store.jobs.has(uid)) return;
    let stop = false, timer = 0;
    const tryLoad = () => api<Match>("POST", "/session/{sid}/match").then(r => {
      if (stop) return;
      if (r._status === 202) { timer = window.setTimeout(tryLoad, 2500); return; }
      setMatch(r);
      const c = [...r.picks, ...r.more, ...r.programs].find(x => x.uid === uid);
      c ? setCard(c) : setMissing(true);
    }).catch(() => { if (!stop) setMissing(true); });
    tryLoad();
    return () => { stop = true; clearTimeout(timer); };
  }, [uid]); // eslint-disable-line react-hooks/exhaustive-deps -- once per job, not on every store change

  useEffect(() => {
    if (card && !store.opened.includes(card.uid)) store.set({ opened: [...store.opened, card.uid] });
  }, [card, store]);

  const setup = { ...store.setup, ...(store.match?.setup || {}) };
  const home = useMemo(() => new Set([setup.country || ""].filter(Boolean).map(c => c.toUpperCase())), [setup.country]);

  if (!card) {
    return (
      <Page className="narrow" >
        <Link to="/matches" className="back"><Chevron dir="left" /> Back to matches</Link>
        <div className="card" style={{ marginTop: 20, textAlign: "center" }}>
          <Kit expr={missing ? "worry" : "sniff"} size={80} float />
          <p className="muted">{missing ? "This job is not in today's matches any more." : "Sniffing out this job…"}</p>
        </div>
      </Page>
    );
  }

  const hasPay = Array.isArray(card.pay) && card.pay.some(x => Number(x) > 0);
  const pay = hasPay ? payText(card.pay, setup.currency, setup.period) : null;
  const est = !pay && Array.isArray(card.pay_est) && card.pay_est.every(x => Number(x) > 0)
    ? payText(card.pay_est, setup.currency, setup.period) : null;
  const have = card.skills_have || [], miss = card.skills_missing || [];

  async function apply() {
    if (card!.url && /^https?:\/\//i.test(card!.url)) window.open(card!.url, "_blank", "noopener,noreferrer");  // scraped URL: never javascript:
    store.feedback(card!, "apply_click").catch(() => {});
    store.openSheet({
      title: "Did you apply?",
      body: "Kit adds it to your applications and checks in about ten days later, like a nosy friend.",
      actions: [
        { label: "Yes, I applied", primary: true, run: async () => {
          try { await store.feedback(card!, "applied"); } catch { return; }   // feedback already showed the error
          store.set({ saved: store.saved.filter(x => x !== uid) });
          store.celebrate(); store.toast("Added to your applications. Fingers crossed.");
        } },
        { label: "Not yet", run: () => { store.feedback(card!, "not_yet").catch(() => {}); } },
        { label: "Changed my mind", run: () => { store.feedback(card!, "changed_mind").catch(() => {}); } },
      ],
    });
  }

  async function toggleSave() {
    try { await store.feedback(card!, saved ? "unsave" : "save"); } catch { return; }
    store.set({ saved: saved ? store.saved.filter(x => x !== uid) : [...store.saved, uid] });
    store.toast(saved ? "Removed from saved" : "Saved. It's not going anywhere.");
  }

  function notForMe() {
    store.openSheet({
      title: "What's not right about it?",
      body: "Kit won't show this one again. Pick the company and Kit ghosts all of its jobs.",
      actions: NOT_FOR_ME.map(([reason, label]) => ({ label, run: async () => {
        try { await store.feedback(card!, "not_for_me", { reason }); } catch { return; }
        store.set({ dismissed: [...store.dismissed, uid], saved: store.saved.filter(x => x !== uid) });
        if (reason === "company") store.setMatch(null);   // the server now hides the whole company: fetch fresh picks
        store.toast("Got it. Kit won't bring it up again.");
        nav("/matches");
      } })),
    });
  }

  return (
    <Page className="wrap">
      <Link to="/matches" className="back"><Chevron dir="left" /> Back to matches</Link>
      <div className="detail" style={{ marginTop: 18 }}>
        <motion.div initial="hidden" animate="show" variants={listParent}>
          <motion.div variants={listItem}>
            {card.explore && <span className="tag p cap" style={{ marginBottom: 8 }}>Explore pick</span>}
            <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
              <div style={{ flex: 1 }}>
                <h1 className="h1">{card.title || "Untitled role"}</h1>
                <p className="muted" style={{ margin: "8px 0 0" }}>{[cleanCompany(card.company), cleanLocation(card.location, card.countries)].join(" · ")}</p>
                <JobTags card={card} setup={setup} homeCountries={home} />
              </div>
              <div style={{ maxWidth: 340 }}><LiveKit size={72} line={jobQuip(card)[0]} face={jobQuip(card)[1]} /></div>
            </div>
          </motion.div>
          <motion.section className="card" style={{ marginTop: 26 }} variants={listItem} aria-labelledby="why-h">
            <h2 id="why-h" className="h3">Why Kit picked it</h2>
            <Reasons card={card} max={6} />
          </motion.section>
          <motion.section className="card" style={{ marginTop: 16 }} variants={listItem} aria-labelledby="sk-h">
            <h2 id="sk-h" className="h3">Skills</h2>
            {have.length || miss.length ? (
              <div className="row wrapr" style={{ gap: 8, marginTop: 12 }}>
                {have.map(s => <span key={s} className="tag g">✓ {s}</span>)}
                {miss.map(s => <span key={s} className="tag" style={{ borderStyle: "dashed" }}>{s}</span>)}
              </div>
            ) : <p className="muted small" style={{ margin: "8px 0 0" }}>The posting does not list required skills.</p>}
          </motion.section>
          {card.snippet && (
            <motion.section className="card soft" style={{ marginTop: 16 }} variants={listItem} aria-labelledby="post-h">
              <h2 id="post-h" className="h3">From the posting</h2>
              <p className="snippet">{String(card.snippet).slice(0, 1800)}</p>
            </motion.section>
          )}
        </motion.div>

        <motion.aside initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: .42, ease: [0.22, 1, 0.36, 1], delay: .08 }}>
          <section className="card soft" aria-labelledby="before-h" style={{ paddingBottom: 30 }}>
            <h2 id="before-h" style={{ fontSize: 15, fontWeight: 700 }}>Before you apply</h2>
            <p className="muted xs" style={{ margin: "2px 0 8px", fontSize: 13 }}>Optional. No timer. Apply when you're ready, not when you panic.</p>
            {["I read why Kit picked it", "I looked at the skills I'm missing", "My resume is up to date"].map((t, i) => (
              <CheckRow key={t} on={checks[i]} onChange={v => setChecks(c => c.map((x, j) => (j === i ? v : x)))}>{t}</CheckRow>
            ))}
          </section>
          <section className="card" style={{ marginTop: 16 }} aria-labelledby="pay-h">
            <div id="pay-h" className="muted small">Pay</div>
            <div className="bigpay">{pay || (est ? `Est. ~${est}` : "Not listed")}</div>
            <div className="muted xs" title={card.pay_raw || undefined}>
              {pay ? (card.pay_src === "description" ? "Stated in the job description, converted approximately." : "Converted approximately.")
                : est ? "Not listed by the employer. This is our estimate from similar jobs, not an offer."
                : "As posted by the employer."}</div>
          </section>
          <button type="button" className="btn primary block" style={{ marginTop: 16 }} onClick={apply}>Apply on employer site</button>
          <p className="muted xs" style={{ fontSize: 13 }}>Opens the employer's page in a new tab. Daily Match never applies for you.</p>
          <div className="row wrapr" style={{ gap: 10 }}>
            <button type="button" className="btn sm" aria-pressed={saved} onClick={toggleSave}
              style={saved ? { background: "var(--mint)" } : undefined}>{saved ? "Saved" : "Save"}</button>
            <button type="button" className="btn sm" onClick={notForMe}>Not for me</button>
          </div>
        </motion.aside>
      </div>
    </Page>
  );
}
