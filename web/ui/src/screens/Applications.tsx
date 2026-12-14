// The tracker: Saved, Applied, Interviewing, Closed. Built only from what the user told Kit.
import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { api, type TrackerItem } from "../api";
import { Page, listItem, listParent } from "../components/ui";
import { cleanCompany } from "../format.js";
import { LiveKit } from "../components/LiveKit";
import { appsQuip } from "../kitBrain";
import { useStore } from "../store";

const COLS: [string, TrackerItem["status"][]][] = [
  ["Saved", ["saved"]], ["Applied", ["applied"]], ["Interviewing", ["interviewing", "offer"]], ["Closed", ["rejected", "ghosted"]],
];
const HEARD: [string, string][] = [["interview", "Got an interview"], ["offer", "Got an offer"], ["rejected", "They said no (their loss)"], ["no_reply", "No reply yet"]];

export default function Applications() {
  const store = useStore();
  const [items, setItems] = useState<TrackerItem[] | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const load = () => api<{ items: TrackerItem[] }>("GET", "/session/{sid}/tracker")
    .then(r => setItems(r.items || [])).catch(e => { setItems([]); setErr((e as Error).message); });
  useEffect(() => { load(); }, []);

  function heard(it: TrackerItem) {
    store.openSheet({
      title: `Did you hear back from ${cleanCompany(it.company)}?`,
      actions: HEARD.map(([answer, label]) => ({ label, run: async () => {
        try { await api("POST", "/session/{sid}/feedback", { uid: it.uid, action: "heard", answer }); store.toast("Updated"); load(); }
        catch (e) { store.toast((e as Error).message); }
      } })),
    });
  }

  return (
    <Page className="wrap">
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div>
          <h1 className="h1">Applications</h1>
          <p className="lead" style={{ marginTop: 4 }}>Built from what you tell Kit. No guessing, no judging. Mostly no judging.</p>
        </div>
        <span className="spacer" />
        <div style={{ maxWidth: 360 }}><LiveKit size={68} line={appsQuip(items)[0]} face={appsQuip(items)[1]} /></div>
      </div>
      {err && <p role="alert" className="muted">{err}</p>}
      <motion.div className="cols" style={{ marginTop: 22 }} initial="hidden" animate="show" variants={listParent}>
        {COLS.map(([name, statuses]) => {
          const list = (items || []).filter(i => statuses.includes(i.status));
          return (
            <motion.section key={name} className="colbox" variants={listItem} aria-label={name}>
              <h2 className="h3" style={{ fontSize: 15, color: "var(--ink-2)" }}>{name}{list.length ? ` · ${list.length}` : ""}</h2>
              {list.length ? list.map(it => (
                <motion.div key={it.uid} className="item" layout initial={{ opacity: 0, scale: .95 }} animate={{ opacity: 1, scale: 1 }}>
                  <b>{it.title || "Untitled role"}</b>
                  <span className="muted">{cleanCompany(it.company)}</span>
                  <div className="row" style={{ gap: 8, marginTop: 8 }}>
                    {/^https?:\/\//i.test(it.url || "") && <a className="back" href={it.url} target="_blank" rel="noopener noreferrer">Posting</a>}
                    {it.status === "applied" && <button type="button" className="back" onClick={() => heard(it)}>Heard back?</button>}
                  </div>
                </motion.div>
              )) : <div className="empty">{items ? "Empty. For now." : "…"}</div>}
            </motion.section>
          );
        })}
      </motion.div>
      <p className="muted small" style={{ marginTop: 26 }}>Save a job or apply from its page and it lands here. About ten days after you apply, Kit asks if you heard back, so you don't have to refresh your inbox forty times.</p>
    </Page>
  );
}
