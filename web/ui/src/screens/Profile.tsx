// What Kit knows: work preferences, what the resume says, calm mode, and the privacy page.
import { useNavigate } from "react-router";
import type { Mode } from "../api";
import { Page, Toggle, listItem, listParent } from "../components/ui";
import { motion } from "motion/react";
import { countryName, money } from "../format.js";
import { useStore } from "../store";

const MODE_NAME: Record<Mode, string> = { remote: "Remote", hybrid: "Hybrid", onsite: "Onsite" };

export default function ProfileScreen() {
  const store = useStore();
  const nav = useNavigate();
  const s = store.setup, p = store.profile;
  const on = (Object.keys(MODE_NAME) as Mode[]).filter(m => s.modes[m].on);
  const floors = on.map(m => s.modes[m].min).filter((v): v is number => v != null && v > 0);
  const per = s.period === "month" ? "per month" : "per year";
  const minPay = floors.length ? `${s.currency === "INR" ? "₹" + Math.min(...floors).toLocaleString("en-IN") : money(Math.min(...floors), s.currency)} ${per}` : null;
  const based = [s.city, countryName(s.country)].filter(Boolean).join(", ");

  const Row = ({ k, v }: { k: string; v: string | null | undefined }) => (
    <dl className="kv"><dt>{k}</dt><dd className={v ? "" : "muted"}>{v || "Nothing yet"}</dd></dl>
  );

  return (
    <Page className="narrow">
      <h1 className="h1">Profile</h1>
      <p className="lead" style={{ marginTop: 4 }}>Everything Kit knows about you. Change anything and your matches follow. Kit won't sulk.</p>
      <motion.div className="stack" style={{ marginTop: 24 }} initial="hidden" animate="show" variants={listParent}>
        <motion.section className="card" variants={listItem} aria-labelledby="wp-h">
          <div className="row"><h2 id="wp-h" className="h3">Work preferences</h2><span className="spacer" />
            <button type="button" className="btn sm" onClick={() => nav("/setup")}>Edit</button></div>
          <div style={{ marginTop: 6 }}>
            <Row k="Ways of working" v={on.map(m => MODE_NAME[m]).join(", ")} />
            <Row k="Minimum pay" v={minPay} />
            <Row k="Based in" v={based} />
          </div>
        </motion.section>
        <motion.section className="card" variants={listItem} aria-labelledby="rs-h">
          <div className="row"><h2 id="rs-h" className="h3">Resume</h2><span className="spacer" />
            <button type="button" className="btn sm" onClick={() => nav("/resume")}>Replace</button></div>
          <div style={{ marginTop: 6 }}>
            <Row k="Level" v={p?.level_label} />
            <Row k="Target roles" v={p?.target ? p.target.split(/;\s*/).join(", ") : null} />
            <Row k="Avoids" v={p?.avoid?.length ? p.avoid.join(", ") : null} />
          </div>
        </motion.section>
        <motion.section className="card soft row" variants={listItem}>
          <div>
            <h2 className="h3">Calm mode</h2>
            <p className="muted small" style={{ margin: "2px 0 0" }}>Turns off movement, confetti and Kit's reactions. Everything else stays the same.</p>
          </div>
          <span className="spacer" />
          <Toggle label="Calm mode" on={store.calm} onChange={store.setCalm} />
        </motion.section>
        <motion.div variants={listItem}>
          <button type="button" className="btn" onClick={() => nav("/privacy")}>Privacy and your data</button>
        </motion.div>
      </motion.div>
    </Page>
  );
}
