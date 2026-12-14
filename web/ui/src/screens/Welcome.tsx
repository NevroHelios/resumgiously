// Welcome: hero with Kit in a sun, floating work-mode stickers, a ticker, and three steps.
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { AnimatePresence, motion, useAnimate } from "motion/react";
import { Link } from "react-router";
import { Kit, type Extra, type Face } from "../components/Kit";
import { listItem, listParent, spring } from "../components/ui";

const TICKER = ["Remote, hybrid or onsite", "Unknown stays unknown", "Every pick has a reason"];
// Poke Kit and it gets angrier, with no surrender; leave it alone and it goes back to sleep.
const HELLO = "Hi, I'm Kit. Share your resume and I'll find your first matches.";
const P = (line: string, e: Face["e"], b: Face["b"], m: Face["m"], x: Extra[] = [], heat = 0): [Face, string] => [{ e, b, m, x, heat }, line];
const POKES: [Face, string][] = [
  P("Mmh? Five more minutes...", "half", "none", "none", ["zz"]),
  P("Hey. I was napping.", "dot", "raised", "o"),
  P("Do not touch me.", "wide", "none", "o"),
  P("Excuse me?", "half", "one", "flat"),
  P("Do not disturb me. I'm a busy fox.", "side", "none", "flat", ["sweat"]),
  P("Don't you have anything better to do?", "roll", "none", "flat"),
  P("Go fix your resume.", "squint", "none", "pout", [], 0.05),
  P("Are you still unemployed? Ah. I see why now.", "side", "one", "smirk", [], 0.1),
  P("Go apply for a job. Any job.", "half", "one", "smirk", [], 0.1),
  P("Go fix your life. Start with that resume.", "dot", "worried", "wavy", ["sweat"], 0.1),
  P("Is this how you spent your notice period?", "roll", "angry", "flat", [], 0.15),
  P("Still poking? Recruiters can't see this, you know.", "side", "angry", "flat", [], 0.15),
  P("No wonder they 'went with another candidate'.", "half", "one", "smirk", [], 0.2),
  P("I'm counting. That's fourteen.", "glare", "angry", "frown", [], 0.2),
  P("My eye is twitching. Look what you did.", "twitch", "angry", "wavy", [], 0.25),
  P("This is a job board, not a petting zoo.", "glare", "angry", "teeth", ["flush"], 0.3),
  P("Did you poke your way through exams too?", "squint", "angry", "pout", [], 0.3),
  P("Your cover letter won't write itself.", "roll", "angry", "flat", ["sweat"], 0.3),
  P("Stop. Poking. Me.", "glare", "furious", "frown", ["anger"], 0.35),
  P("Did you just do that again?", "tiny", "angry", "o", ["bang"], 0.4),
  P("This is why HR says 'we'll keep your resume on file'.", "side", "angry", "smirk", ["sweat"], 0.4),
  P("I have 400 postings to read!", "glare", "furious", "teeth", ["anger", "flush"], 0.45),
  P("I can feel my fur getting warmer.", "squint", "furious", "snarl", ["steam"], 0.5),
  P("Your 'Open to work' banner is older than me.", "side", "furious", "teeth", ["sweat", "anger"], 0.5),
  P("Laid off, and now you're bullying a fox. Great career move.", "roll", "furious", "wavy", ["sweat", "anger"], 0.5),
  P("HEY!", "glare", "furious", "shout", ["anger", "bang"], 0.55),
  P("Breathe, Kit. Breathe.", "closed", "furious", "wavy", ["vein"], 0.55),
  P("Okay. I'm not mad. I'm disappointed.", "roll", "furious", "flat", ["steam"], 0.6),
  P("You studied four years for THIS?", "roll", "furious", "flat", ["steam"], 0.6),
  P("Nope. I'm mad.", "glare", "furious", "snarl", ["vein", "anger"], 0.65),
  P("@#$%! Every single time!", "wide", "furious", "shout", ["bang", "curse"], 0.7),
  P("Every poke is a job you didn't apply to.", "fire", "furious", "teeth", ["steam", "flush"], 0.72),
  P("Rejection email number 47 is waiting. Go read it.", "tiny", "furious", "o", ["bang"], 0.72),
  P("I'm telling the recruiters about you.", "twitch", "furious", "snarl", ["vein", "sweat"], 0.75),
  P("GO. APPLY. TO. SOMETHING.", "glare", "furious", "shout", ["anger", "steam"], 0.8),
  P("Poking me won't get you past the interview round.", "glare", "furious", "teeth", ["vein"], 0.8),
  P("I'm going to need a minute.", "x", "furious", "wavy", ["tear"], 0.8),
  P("That's it. 'Pokes foxes' is going on your resume.", "fire", "furious", "teeth", ["vein", "anger", "curse"], 0.85),
  P("'Unfortunately, we have decided...' That's you. Every time.", "fire", "furious", "snarl", ["steam", "anger"], 0.88),
  P("WHY ARE YOU LIKE THIS?", "tiny", "furious", "shout", ["steam", "bang"], 0.9),
  P("I am a fox of pure rage now.", "fire", "furious", "snarl", ["flames", "vein", "anger"], 0.95),
  P("THE GET STARTED BUTTON IS RIGHT THERE!", "fire", "furious", "shout", ["flames", "steam", "curse"], 1),
  P("I will remember this. Forever.", "fire", "furious", "teeth", ["flames", "anger", "vein"], 1),
  P("AAAAAARGH!", "glare", "furious", "shout", ["flames", "steam", "curse", "bang"], 1),
];
const RAGE = POKES.length - 4; // past the end, loop the four most furious faces
const pokeAt = (n: number): [Face, string] =>
  POKES[n <= POKES.length ? n - 1 : RAGE + ((n - 1 - RAGE) % (POKES.length - RAGE))];

const STEPS = [
  { n: 1, bg: "var(--mint)", t: "Tell Kit how you want to work", p: "Remote, hybrid or onsite, with a pay floor for each." },
  { n: 2, bg: "var(--blue)", t: "Share your resume", p: "Kit reads it, shows what it found and lets you correct it." },
  { n: 3, bg: "var(--lilac)", t: "Get matches with reasons", p: "Each job lists what fits, what is missing and what is unknown." },
];

export default function Welcome() {
  const [pokes, setPokes] = useState(0);
  const [scope, animate] = useAnimate();
  const idle = useRef<number | undefined>(undefined);
  const bubble = useRef<HTMLDivElement>(null);
  const [poked, setPoked] = useState(false);
  useEffect(() => () => window.clearTimeout(idle.current), []);
  // Spotlight: poking Kit blurs the rest of the page; moving off Kit (or Kit falling asleep) clears it.
  const [spot, setSpot] = useState(false);
  useEffect(() => {
    document.documentElement.toggleAttribute("data-kit-spot", spot && pokes > 0);
    return () => document.documentElement.removeAttribute("data-kit-spot");
  }, [spot, pokes]);
  const [face, line] = pokes ? pokeAt(pokes) : [undefined, HELLO];
  const heat = face?.heat ?? 0;

  const poke = () => {
    setPokes(n => n + 1);
    setPoked(true);
    setSpot(true);
    if (bubble.current) animate(bubble.current, { scale: [1, 1.08, 1] }, { duration: 0.3 });
    const k = 1 + heat * 1.5; // shakes harder the angrier it gets
    animate(scope.current, { rotate: [0, -14 * k, 11 * k, -6 * k, 0], scale: [1, 0.9, 1.06 + heat * 0.06, 1] }, { duration: 0.45 });
    window.clearTimeout(idle.current);
    idle.current = window.setTimeout(() => setPokes(0), 6000);
  };

  return (
    <>
      <section className="hero">
        <motion.div initial="hidden" animate="show" variants={listParent}>
          <motion.h1 className="h-hero" variants={listItem}>
            Jobs that <span className="hl">fit</span> you.<br />With the reason for each.
          </motion.h1>
          <motion.p className="lead" variants={listItem} style={{ maxWidth: 590, fontSize: 16.5, marginTop: 16 }}>
            Upload your resume and answer a few questions. Kit reads through live postings and picks the ones worth
            your time. Every pick says why it ranked, and where Kit does not know, it says so.
          </motion.p>
          <motion.div className="row wrapr" variants={listItem} style={{ marginTop: 28, gap: 16 }}>
            <Link to="/setup" className="btn primary">Get started</Link>
            <Link to="/privacy" className="btn">How your resume is handled</Link>
          </motion.div>
        </motion.div>

        <div className="art" onPointerLeave={() => setSpot(false)}>
          <motion.div className="blob" initial={{ scale: 0.6, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
            transition={{ type: "spring", stiffness: 260, damping: 18, delay: 0.1 }}>
            <button type="button" className={"kit-poke" + (heat >= 0.5 ? " tremble" : "")} onClick={poke} aria-label="Poke Kit">
              <span ref={scope} style={{ display: "block" }}><Kit expr="sleep" face={face} size={170} float /></span>
            </button>
          </motion.div>
          <Sticker text="Remote" bg="var(--mint)" style={{ left: 6, top: 8, rotate: "-8deg" }} delay={0.25} bobDelay="0s" />
          <Sticker text="Hybrid" bg="var(--blue)" style={{ right: -4, top: 74, rotate: "9deg" }} delay={0.35} bobDelay="-1.2s" />
          <Sticker text="Onsite" bg="var(--lilac)" style={{ left: -6, top: 222, rotate: "5deg" }} delay={0.45} bobDelay="-2.4s" />
          <AnimatePresence>
            {!poked && (
              <motion.span className="poke-hint" aria-hidden="true" initial={{ opacity: 0, scale: 0.6 }} animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.6 }} transition={{ type: "spring", stiffness: 420, damping: 16, delay: 1.2 }}>
                poke me!
              </motion.span>
            )}
          </AnimatePresence>
          <motion.div ref={bubble} className="say" aria-live="polite" initial={{ opacity: 0, y: 12, scale: 0.95 }} animate={{ opacity: 1, y: 0, scale: 1 }} transition={{ ...spring, delay: 0.55 }}>
            <AnimatePresence mode="wait" initial={false}>
              <motion.span key={line} style={{ display: "block" }} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.15 }}>
                {line}
              </motion.span>
            </AnimatePresence>
          </motion.div>
        </div>
      </section>

      <div className="marq" aria-hidden="true">
        <div className="marq-track">
          {[...TICKER, ...TICKER, ...TICKER, ...TICKER].map((t, i) => <span key={i}>{t}</span>)}
        </div>
      </div>

      <motion.section className="grid3" aria-label="How it works" initial="hidden" whileInView="show" viewport={{ once: true, amount: 0.3 }} variants={listParent}>
        {STEPS.map(s => (
          <motion.div key={s.n} className="card step" variants={listItem}>
            <div className="n" style={{ background: s.bg }}>{s.n}</div>
            <h2 className="h3">{s.t}</h2>
            <p>{s.p}</p>
          </motion.div>
        ))}
      </motion.section>
      <div style={{ height: 96 }} />
    </>
  );
}

function Sticker({ text, bg, style, delay, bobDelay }: { text: string; bg: string; style: CSSProperties; delay: number; bobDelay: string }) {
  return (
    <motion.span className="stk" aria-hidden="true" style={{ ...style, background: bg, animationDelay: bobDelay }}
      initial={{ opacity: 0, scale: 0.5 }} animate={{ opacity: 1, scale: 1 }} transition={{ type: "spring", stiffness: 420, damping: 16, delay }}>
      {text}
    </motion.span>
  );
}
