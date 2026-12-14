// What leaves the device, where it goes, how long it stays. Export downloads what this browser holds;
// delete forgets the session here (the server keeps it in memory until it restarts).
import { useNavigate } from "react-router";
import { clearSid } from "../api";
import { Chevron, Page } from "../components/ui";
import { useStore } from "../store";

const ROWS: [string, string, string][] = [
  ["Resume text", "Claude (Anthropic) reads it to find skills and experience", "Parse result is cached on our server"],
  ["Contact details", "Dropped by the parser", "Not kept"],
  ["Your profile", "Never shown to employers", "This session, until accounts exist"],
];

export default function Privacy() {
  const store = useStore();
  const nav = useNavigate();

  function exportData() {
    const data = { setup: store.setup, profile: store.profile, chat: store.chat, saved: store.saved, dismissed: store.dismissed, exported_at: new Date().toISOString() };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    a.download = "daily-match-data.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);   // revoking at once can cancel the download
  }

  function deleteAll() {
    store.openSheet({
      title: "Delete everything?",
      body: "This forgets your resume, answers, saved jobs and applications in this browser. It cannot be undone.",
      actions: [{ label: "Delete everything", danger: true, run: () => { clearSid(); store.reset(); store.toast("Everything is deleted"); nav("/"); } }],
    });
  }

  return (
    <Page className="narrow">
      <button type="button" className="back" onClick={() => (window.history.state?.idx ? nav(-1) : nav("/"))}><Chevron dir="left" /> Back</button>
      <h1 className="h1" style={{ marginTop: 18 }}>Privacy and your data</h1>
      <p className="lead">What leaves your device, where it goes and how long it stays.</p>
      <div className="card" style={{ marginTop: 24, padding: "18px 22px" }}>
        <table className="ptable">
          <caption className="sr-only">What happens to each piece of your data</caption>
          <thead><tr><th scope="col">Data</th><th scope="col">Where it goes</th><th scope="col">How long</th></tr></thead>
          <tbody>{ROWS.map(([a, b, c]) => <tr key={a}><th scope="row">{a}</th><td>{b}</td><td>{c}</td></tr>)}</tbody>
        </table>
      </div>
      <div className="row" style={{ marginTop: 22, gap: 14 }}>
        <button type="button" className="btn" onClick={exportData}>Export my data</button>
        <button type="button" className="btn danger" onClick={deleteAll}>Delete everything</button>
      </div>
    </Page>
  );
}
