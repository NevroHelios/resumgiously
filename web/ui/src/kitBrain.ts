// What Kit says, worked out from the user's own data (profile, setup, job cards, tracker). Plain rules, no model:
// each function returns [line, face] or null when Kit has nothing worth saying.
import type { Card, Profile, Setup, TrackerItem } from "./api";
import type { Face } from "./components/Kit";

export type Quip = [string, Face?];

export const FACE = {
  glad: { e: "dot" }, happy: { e: "happy" }, think: { e: "dot", b: "think" }, side: { e: "side", m: "flat" },
  smug: { e: "half", b: "one", m: "smirk" }, shock: { e: "wide", m: "o" }, roll: { e: "roll", m: "flat" },
  worry: { e: "dot", b: "worried", m: "frown" }, sweat: { e: "dot", b: "worried", m: "wavy", x: ["sweat"] },
  party: { e: "party", m: "grin", x: ["hat"] },
} satisfies Record<string, Face>;

const TECH = ["Python", "Java", "Go", "Rust", "C++", "TypeScript", "JavaScript", "React", "Kubernetes", "Docker", "AWS", "GCP",
  "Azure", "SQL", "Spark", "PyTorch", "TensorFlow", "Kafka", "Terraform", "Figma", "Excel", "Tableau", "Node", "Swift", "Kotlin"];
const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const has = (text: string, word: string) => new RegExp(`(^|[^\\w+#])${esc(word)}($|[^\\w+#])`, "i").test(text);
const round = (n: number) => Math.round(n * 10) / 10;
const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

// The chat box, as the user types.
export function chatQuip(text: string, p: Profile | null): Quip | null {
  const t = text.trim(), low = t.toLowerCase();
  if (t.length < 3) return null;
  if (t.length > 220) return ["Writing a novel? I'll read it. Eventually.", FACE.roll];
  if (/\b(fuck|shit|damn|crap)\b/.test(low)) return ["Language. I'm a family-friendly fox. Mostly.", FACE.shock];
  const yrs = low.match(/(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b/);
  if (yrs) {
    const n = Number(yrs[1]), mine = p?.exp_years;
    if (mine == null) return [`${n} years. Noted, and slightly envied.`, FACE.glad];
    if (n > mine + 2) return [`${n} years? Your resume says about ${round(mine)}. Generous maths.`, FACE.side];
    if (n < mine - 2) return [`Only ${n}? Your resume claims ${round(mine)}. Modesty doesn't pay rent.`, FACE.think];
    return [`${n} years. Matches your resume. Boring, but honest.`, FACE.glad];
  }
  const big = low.match(/\b(senior|lead|staff|principal|director|head of)\b/);
  if (big) {
    return (p?.level ?? 2) <= 2
      ? [`${cap(big[1])}? I had you down as ${(p?.level_label || "mid level").toLowerCase()}. Bold.`, FACE.smug]
      : [`${cap(big[1])}. Fancy. I'm pretending not to be impressed.`, FACE.smug];
  }
  if (/\b(junior|intern|internship|entry)\b/.test(low)) return ["Going junior? Humble. Or tactical. I respect both.", FACE.think];
  const avoid = t.match(/\b(?:avoid|hate|never|not|no more|anything but)\s+([A-Z][\w&.'-]+(?:\s+[A-Z][\w&.'-]+)?)/);
  if (avoid) return [`What did ${avoid[1]} do to you? Spill. Later.`, FACE.shock];
  const known = (p?.skills || []).map(s => s.name).find(n => n.length > 1 && has(t, n));
  if (known) return [`${known}? Already on your resume. Show-off.`, FACE.happy];
  const fresh = TECH.find(n => has(t, n));
  if (fresh) return [`${fresh}? Not on your resume. Add it before someone asks about it.`, FACE.side];
  if (/\bremote\b/.test(low)) return ["Remote. Pants optional. Noted.", FACE.happy];
  if (/\b(office|onsite|on-site)\b/.test(low)) return ["An office? Brave. Commute podcasts it is.", FACE.shock];
  if (/\b(relocat\w*|move|abroad|overseas)\b/.test(low)) return ["Moving? Pack light. I can't carry boxes. No thumbs.", FACE.happy];
  if (/\b(visa|sponsor\w*)\b/.test(low)) return ["Visa sponsorship. I'll only show the generous ones.", FACE.think];
  if (/(\$|€|£|₹|\blpa\b|\blakh|\d+\s?k\b|salary|pay)/.test(low)) return ["Talking money already. I like you.", FACE.smug];
  if (t.endsWith("?")) return ["Asking me questions? Cheeky. Answer mine first.", FACE.side];
  return null;
}

// Setup: compares the last form state with the new one and comments on what changed.
const MODES = ["remote", "hybrid", "onsite"] as const;
export function setupQuip(a: Setup, b: Setup): Quip | null {
  if ((a.city || "") !== (b.city || "") && (b.city || "").trim().length >= 3)
    return [`${b.city!.trim()}? Nice. I've heard about the traffic.`, FACE.side];
  for (const m of MODES) {
    const x = a.modes[m], y = b.modes[m];
    if (x.on !== y.on) {
      const on = MODES.filter(k => b.modes[k].on);
      if (!on.length) return ["No way of working at all? Then what are we doing here?", FACE.roll];
      if (on.length === 3) return ["All three? Flexible. Recruiters love that.", FACE.happy];
      if (y.on && m === "onsite") return ["Onsite? You like people. Interesting.", FACE.think];
      if (y.on && m === "remote") return ["Remote. Your couch just cheered.", FACE.happy];
      if (y.on) return ["Hybrid. Office on Tuesdays, pyjamas the rest. Classic.", FACE.glad];
      return [`No ${m}. Your call. I'm not judging. Out loud.`, FACE.side];
    }
    if (y.min != null && y.max != null && y.min > y.max && (x.min !== y.min || x.max !== y.max))
      return ["Your minimum is higher than your maximum. Bold maths.", FACE.roll];
    if (x.max !== y.max && y.min && y.max && y.max > y.min * 3) return ["That range is wider than my tail.", FACE.smug];
    if (x.min !== y.min && y.min) return [`${y.min.toLocaleString()} minimum for ${m}. Lowballers, consider yourselves warned.`, FACE.smug];
  }
  if (a.currency !== b.currency) return [`${b.currency}. Same rent problems, different symbol.`, FACE.glad];
  return null;
}

// A match card the user is hovering. Picks one of the things worth saying, varied by rank.
export function cardQuip(c: Card): Quip {
  const out: Quip[] = [];
  const miss = c.skills_missing?.length ?? 0, have = c.skills_have?.length ?? 0;
  if (c.rank === 1) out.push(["My top pick. Don't make it weird.", FACE.party]);
  if (have && !miss) out.push(["You tick every skill box. Suspiciously perfect.", FACE.happy]);
  if (miss >= 3) out.push([`Missing ${miss} skills. Confidence is a skill too, right?`, FACE.sweat]);
  else if (miss) out.push([`Only missing ${c.skills_missing![0]}. A weekend and some coffee.`, FACE.think]);
  if (c.age_days != null && c.age_days <= 1) out.push(["Posted today. Be applicant 3, not applicant 400.", FACE.shock]);
  if (c.age_days != null && c.age_days >= 10) out.push([`${c.age_days} days old. Someone's interviewing already. Move.`, FACE.worry]);
  if (/remote/i.test(c.mode || "")) out.push(["Remote. Your couch approves.", FACE.happy]);
  if (c.sponsors_visa) out.push(["Sponsors visas. Passport, look alive.", FACE.party]);
  if (c.pay && c.pay.some(v => v)) out.push(["Pay is listed up front. Rare. Cherish it.", FACE.glad]);
  if (c.explore) out.push(["A wildcard. Trust me. Or don't, I'm a fox.", FACE.smug]);
  if (c.company) out.push([`${c.company}. Heard good things. Made them up, but still.`, FACE.side]);
  return out.length ? out[c.rank % out.length] : ["This one. Click it. I dare you.", FACE.smug];
}

// One job's page, on arrival.
export function jobQuip(c: Card): Quip {
  const miss = c.skills_missing || [];
  if (!miss.length) return ["You fit this one. Read why, then stop overthinking.", FACE.happy];
  if (miss.length === 1) return [`Only ${miss[0]} missing. That's a weekend, not a dealbreaker.`, FACE.think];
  return [`Missing ${miss.slice(0, 2).join(" and ")}${miss.length > 2 ? " and friends" : ""}. Apply anyway. Worst case, they say no.`, FACE.smug];
}

// The tracker, from its counts.
export function appsQuip(items: TrackerItem[] | null): Quip {
  if (!items) return ["Fetching your job-hunt diary...", FACE.think];
  const n = (s: TrackerItem["status"]) => items.filter(i => i.status === s).length;
  const saved = n("saved"), applied = n("applied"), talks = n("interviewing"), offers = n("offer"), nope = n("rejected") + n("ghosted");
  if (offers) return ["An offer! Negotiate. I'll wait. With snacks.", FACE.party];
  if (talks) return [`${talks} interview${talks > 1 ? "s" : ""}. Practise "I'm a fast learner" with a straight face.`, FACE.happy];
  if (nope >= 3) return [`${nope} rejections or ghostings. Their loss. Statistically, someone says yes.`, FACE.worry];
  if (applied) return [`${applied} applied. Proud of you. Mildly.`, FACE.glad];
  if (saved) return [`${saved} saved, 0 applied. Window shopping, I see.`, FACE.side];
  return ["Nothing here yet. Bold strategy for a job hunt.", FACE.roll];
}

// Resume read: from the skill count.
export function resumeQuip(p: Profile | null): Quip | null {
  if (!p) return null;
  const n = p.n_skills ?? p.skills?.length ?? 0;
  if (n < 5) return [`Only ${n} skills? Either you're modest or that PDF is a photo.`, FACE.worry];
  if (n >= 15) return [`${n} skills. Overachiever. Some of these are lies, right?`, FACE.smug];
  return [`${n} skills. We can work with that. Bin anything I got wrong.`, FACE.glad];
}

// Reactions to job feedback (save, not for me, apply).
export const REACT: Record<string, Quip> = {
  save: ["Saved. Future you says thanks.", FACE.glad],
  unsave: ["Unsaved. Commitment issues?", FACE.think],
  not_for_me: ["Sniffed and binned. Fewer like that from now on.", FACE.happy],
  apply_click: ["Go on. Hit submit over there. I'll wait.", FACE.smug],
  applied: ["Applied! Look at you, being employable.", FACE.party],
  not_yet: ["Not yet? It'll still be there. Probably.", FACE.worry],
};

// Gentler than the home page: a guide gets mildly annoyed, never furious.
export const POKES: Quip[] = [
  ["Hey, I'm working here.", FACE.shock],
  ["That tickles. Stop it.", { e: "half", m: "flat" }],
  ["I'm a guide, not a stress ball.", FACE.roll],
  ["One more and I'm charging rent.", { e: "side", b: "angry", m: "pout" }],
  ["Fine. Poke away. I'm unbothered.", FACE.smug],
];
