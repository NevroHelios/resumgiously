// Today's picks: greeting, opened progress, search filters (way of working, posting date, experience range, level,
// company type, recruiters, job type, pay), ranked
// job cards, and a calm end card.
import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Link, useNavigate } from "react-router";
import { api, ApiError, type Card, type Match, type Mode, type ModePref } from "../api";
import { Kit } from "../components/Kit";
import { Chevron, JobTags, Page, Reasons, Seg, Toggles, listItem, listParent, rankColor } from "../components/ui";
import { COMPANY_GROUPS, EXP_STAGES, cleanCompany, cleanLocation, nextRange } from "../format.js";
import { LiveKit } from "../components/LiveKit";
import { cardQuip } from "../kitBrain";
import { useStore } from "../store";

// Every filter here is the server's (POST /filters): a change re-runs the match, so the picks are the best jobs that
// pass it, not today's picks thinned out. Posting window: "0" is any age (up to the matcher's one-year cap), default 2 weeks.
type Window = "7" | "14" | "30" | "90" | "0";
const WINDOWS: [Window, string][] = [["7", "1 week"], ["14", "2 weeks"], ["30", "1 month"], ["90", "3 months"], ["0", "Any time"]];
const MODES: [Mode, string][] = [["remote", "Remote"], ["hybrid", "Hybrid"], ["onsite", "Onsite"]];
type JobType = "full_time" | "internship" | "contract" | "part_time" | "temporary" | "volunteer";
const JOB_TYPES: [JobType, string][] = [["full_time", "Full-time"], ["internship", "Internship"], ["contract", "Contract"],
  ["part_time", "Part-time"], ["temporary", "Temporary"], ["volunteer", "Volunteer"]];
const greeting = () => { const h = new Date().getHours(); return h < 12 ? "Good morning." : h < 18 ? "Good afternoon." : "Good evening."; };
const today = () => new Date().toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" }).replace(/^(\w+)/, "$1,");

export default function Matches() {
  const [peek, setPeek] = useState<string | null>(null);
  const store = useStore();
  const nav = useNavigate();
  const [state, setState] = useState<"loading" | "warming" | "ready" | "error">(store.match ? "ready" : "loading");
  const [err, setErr] = useState<ApiError | null>(null);
  const [warm, setWarm] = useState<string | null>(null);
  const [pace, setPace] = useState<"calm" | "steady">("steady");
  const [filterErr, setFilterErr] = useState<string | null>(null);

  const load = useCallback(async () => {
    setState("loading");
    try {
      const r = await api<Match & { waiting?: boolean; status?: string }>("POST", "/session/{sid}/match");
      if (r._status === 202 || r.waiting) { setWarm(r.status || null); setState("warming"); return; }
      store.setMatch(r);
      if (r.profile) store.set({ profile: r.profile });
      setState("ready");
    } catch (e) { setErr(e as ApiError); setState("error"); }
  }, [store]);

  useEffect(() => { if (!store.match) load(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (state !== "warming") return;
    const t = setTimeout(load, 2500);
    return () => clearTimeout(t);
  }, [state, load]);

  const m = store.match;
  const setup = { ...store.setup, ...(m?.setup || {}) };
  const home = useMemo(() => new Set(((m?.filters?.countries_ok as string[] | undefined)?.length ? m!.filters!.countries_ok! : [setup.country || ""])
    .filter(Boolean).map(c => String(c).toUpperCase())), [m, setup.country]);
  const picks = (m?.picks || []).filter(c => !store.dismissed.includes(c.uid));
  const shown = picks.slice(0, pace === "calm" ? 3 : picks.length);
  const opened = picks.filter(c => store.opened.includes(c.uid)).length;
  const roles = (m?.filters?.roles as string[] | undefined) || [];
  const age = m?.filters?.max_age_days;
  const win = String(typeof age === "number" ? age : 14) as Window;
  const modes = (setup.modes || {}) as Record<Mode, ModePref>;
  const modesOn = MODES.map(([k]) => k).filter(k => modes[k]?.on);
  const types = ((m?.filters?.job_types as JobType[] | undefined) || ["full_time", "internship"]);
  const stretch = m?.filters?.stretch ? "up" : "mine";
  const payOnly = m?.filters?.hide_no_salary ? "listed" : "any";
  // experience range: the user's own span, else the profile's stage (new grad when they picked it in the profile)
  const ownRange = (m?.filters?.exp_range as string[] | null | undefined) || null;
  const profStage = String(m?.profile?.stage || store.profile?.stage || "exp_0_2");
  const range = ownRange || [profStage, profStage];
  const stages = EXP_STAGES.map(([k]) => k as string);
  const inRange = stages.filter(k => stages.indexOf(k) >= stages.indexOf(range[0]) && stages.indexOf(k) <= stages.indexOf(range[1]));
  const groups = ((m?.filters?.company_groups as string[] | undefined) || []);
  const recruiters = m?.filters?.hide_staffing ? "hide" : "show";

  // one filter change -> the server keeps it on the session and the picks are fetched again (never cached)
  async function refilter(body: Record<string, unknown>) {
    setFilterErr(null);
    try {
      await api("POST", "/session/{sid}/filters", body);
      store.setMatch(null);
      await load();
    } catch (e) { setFilterErr((e as Error).message); }
  }
  function toggleMode(k: Mode) {
    if (modesOn.length === 1 && modesOn[0] === k) { setFilterErr("Keep at least one way of working on."); return; }
    const next = Object.fromEntries(MODES.map(([x]) => [x, modes[x] ? { ...modes[x] } : { on: false, min: null, max: null }])) as Record<Mode, ModePref>;
    next[k] = { ...next[k], on: !next[k].on };
    store.set({ setup: { ...store.setup, modes: next } });
    refilter({ modes: next });
  }
  function toggleType(k: JobType) {
    const next = types.includes(k) ? types.filter(t => t !== k) : [...types, k];
    if (!next.length) { setFilterErr("Keep at least one job type on."); return; }
    refilter({ job_types: next });
  }

  return (
    <Page className="wrap">
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div>
          <div className="kicker">{today()}</div>
          <h1 className="h1" style={{ fontSize: 52, marginTop: 10 }}>{greeting()}</h1>
          <p className="lead" style={{ maxWidth: 520 }}>
            {state === "ready" ? `${picks.length} jobs picked for you. None of them are on fire. Open what catches your eye.` : "Kit is sniffing through today's postings. Hold tight."}
          </p>
        </div>
        <span className="spacer" />
        <div style={{ maxWidth: 380 }}>
          <LiveKit size={96} float expr={state === "error" ? "oops" : state === "ready" ? "happy" : "sniff"}
            line={state === "ready" ? "Hover a job and I'll tell you what I really think." : state === "error" ? "Something broke. Not me. Probably." : "Sniffing through today's postings..."} />
        </div>
      </div>

      {state === "ready" && m && (
        <>
          <div className="pbar" style={{ marginTop: 18 }} role="img" aria-label={`${opened} of ${picks.length} opened`}>
            {picks.map((c, i) => <i key={c.uid} className={i < opened ? "on" : ""} />)}
            <b className="small" style={{ marginLeft: 8 }}>{opened} of {picks.length} opened</b>
          </div>
          <div className="filters" style={{ marginTop: 14 }}>
            <div>
              <span className="label">Way of working</span>
              <Toggles label="Way of working" value={modesOn} onChange={toggleMode} options={MODES} />
            </div>
            <div>
              <span className="label">Posted within</span>
              <Seg label="Posted within" value={win} options={WINDOWS}
                onChange={w => { if (w !== win) refilter({ max_age_days: Number(w) }); }} />
            </div>
            <div>
              <span className="label">Experience{ownRange ? "" : " (from your profile)"}</span>
              <Toggles label="Experience range" value={inRange} options={EXP_STAGES as [string, string][]}
                onChange={k => refilter({ exp_range: nextRange(range, k) })} />
            </div>
            <div>
              <span className="label">Level</span>
              <Seg label="Level" value={stretch} options={[["mine", "My level"], ["up", "Also one level up"]]}
                onChange={v => { if (v !== stretch) refilter({ stretch: v === "up" }); }} />
            </div>
            <div>
              <span className="label">Pay</span>
              <Seg label="Pay" value={payOnly} options={[["any", "Any"], ["listed", "Pay listed"]]}
                onChange={v => { if (v !== payOnly) refilter({ hide_no_salary: v === "listed" }); }} />
            </div>
            <div>
              <span className="label">Company type{groups.length ? "" : ": any"}</span>
              <Toggles label="Company type" value={groups} options={COMPANY_GROUPS as [string, string][]}
                onChange={k => refilter({ company_groups: groups.includes(k) ? groups.filter(g => g !== k) : [...groups, k] })} />
            </div>
            <div>
              <span className="label">Recruiters</span>
              <Seg label="Recruiters" value={recruiters} options={[["show", "Show"], ["hide", "Hide"]]}
                onChange={v => { if (v !== recruiters) refilter({ hide_staffing: v === "hide" }); }} />
            </div>
            <div>
              <span className="label">Job type</span>
              <Toggles label="Job type" value={types} onChange={toggleType} options={JOB_TYPES} />
            </div>
            <div>
              <span className="label">How many to show</span>
              <Seg label="How many to show" value={pace} onChange={setPace}
                options={[["calm", "Calm: top 3"], ["steady", `Steady: all ${picks.length}`]]} />
            </div>
          </div>
          {filterErr && <p role="alert" className="small" style={{ color: "var(--red)", fontWeight: 600, margin: "8px 0 0" }}>{filterErr}</p>}

          {m.role_hits != null && m.role_hits < 5 && roles.length > 0 && (
            <motion.div className="banner info" style={{ marginTop: 26 }} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
              {m.role_hits ? <>Only <b>{m.role_hits}</b> {m.role_hits === 1 ? "job has" : "jobs have"} a title that matches {roles.join(" / ").toLowerCase()}. The rest are the closest matches.</>
                : <>No job today has a title that matches {roles.join(" / ").toLowerCase()}. These are the closest matches.</>}
              {" "}Allow onsite or abroad to see more.
            </motion.div>
          )}

          <motion.div className="stack" style={{ marginTop: 20 }} initial="hidden" animate="show" variants={listParent} key={pace}>
            {shown.map((c, i) => (
              <motion.div key={c.uid} variants={listItem} className="peek-host"
                onMouseEnter={() => setPeek(c.uid)} onMouseLeave={() => setPeek(p => p === c.uid ? null : p)}
                onFocus={() => setPeek(c.uid)} onBlur={() => setPeek(p => p === c.uid ? null : p)}>
                <AnimatePresence>{peek === c.uid && <CardPeek card={c} />}</AnimatePresence>
                <Link to={`/job/${encodeURIComponent(c.uid)}`} className={"job" + (i === 0 ? " first" : "")}>
                  <div className="top">
                    <div className="rank" style={{ background: rankColor(c.rank) }} aria-hidden="true">{c.rank}</div>
                    <div>
                      {c.explore && <span className="tag p cap" style={{ marginBottom: 6 }}>Explore pick</span>}
                      <div className="t"><span className="sr-only">Pick {c.rank}: </span>{c.title || "Untitled role"}</div>
                      <div className="meta">{[cleanCompany(c.company), cleanLocation(c.location, c.countries)].join(" · ")}</div>
                      <JobTags card={c} setup={setup} homeCountries={home} />
                      <Reasons card={c} />
                    </div>
                    <span className="chev"><Chevron /></span>
                  </div>
                </Link>
              </motion.div>
            ))}
            {!shown.length && <p className="muted" style={{ textAlign: "center", padding: "30px 0" }}>No jobs pass these filters today. Loosen one and Kit will look again.</p>}
          </motion.div>

          <motion.div className="endcard" initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }}>
            <Kit expr="sleep" size={90} />
            <h2 className="h3" style={{ marginTop: 10 }}>That's everything for today. Go touch grass.</h2>
            <p>No need to refresh. Kit hunts overnight and new matches land here tomorrow.</p>
            <button type="button" className="btn sm" onClick={() => nav("/applications")}>See your applications</button>
          </motion.div>
        </>
      )}

      {(state === "loading" || state === "warming") && (
        <div className="stack" style={{ marginTop: 28 }} role="status" aria-live="polite">
          {state === "warming" && <div className="banner info">Kit is still waking up the job index. {warm}</div>}
          {[0, 1, 2].map(i => <div key={i} className="skel" aria-hidden="true" />)}
        </div>
      )}

      {state === "error" && err && (
        <div className="card" style={{ marginTop: 28 }} role="alert">
          <h2 className="h3">{err.status === 409 ? "Kit needs your resume first" : err.status === 404 ? "Your session ended" : "Kit could not load your matches"}</h2>
          <p className="muted" style={{ margin: "6px 0 16px" }}>{err.message}</p>
          {err.status === 409 ? <button className="btn primary sm" onClick={() => nav("/resume")}>Add your resume</button>
            : err.status === 404 ? <button className="btn primary sm" onClick={() => { store.reset(); nav("/setup"); }}>Start again</button>
              : <button className="btn sm" onClick={load}>Try again</button>}
        </div>
      )}
    </Page>
  );
}

// Kit pops up over the corner of the hovered card with its take on that job (screen readers get the card itself).
function CardPeek({ card }: { card: Card }) {
  const [line, face] = cardQuip(card);
  return (
    <motion.div className="card-peek" aria-hidden="true" initial={{ opacity: 0, y: 14, scale: .8, rotate: 8 }}
      animate={{ opacity: 1, y: 0, scale: 1, rotate: 0 }} exit={{ opacity: 0, y: 10, scale: .85, transition: { duration: .12 } }}
      transition={{ type: "spring", stiffness: 500, damping: 22, delay: .15 }}>
      <span className="cp-bub">{line}</span>
      <Kit expr="happy" face={face} size={54} />
    </motion.div>
  );
}
