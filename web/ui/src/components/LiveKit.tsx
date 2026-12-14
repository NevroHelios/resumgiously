// The one Kit on a page, living in the page's own header (not a corner widget). It shows a resting line, and
// anything the page says through store.say() (typing, hovering, saving) replaces it for a few seconds with a hop.
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion, useAnimate } from "motion/react";
import { POKES } from "../kitBrain";
import { useStore } from "../store";
import { Kit, type Face, type KitExpr } from "./Kit";

type Props = { line: string; face?: Face; expr?: KitExpr; size?: number; side?: "left" | "right"; float?: boolean };

export function LiveKit({ line, face, expr = "happy", size = 80, side = "left", float = false }: Props) {
  const { kitSay, say } = useStore();
  const seen = useRef(kitSay?.n ?? 0);          // only lines said after this Kit appeared
  const [live, setLive] = useState<{ line: string; face?: Face } | null>(null);
  const pokes = useRef(0);
  const [scope, animate] = useAnimate();

  useEffect(() => {
    if (!kitSay || kitSay.n <= seen.current) return;
    seen.current = kitSay.n;
    setLive(kitSay);
    if (scope.current) animate(scope.current, { y: [0, -8, 0], rotate: [0, -6, 4, 0] }, { duration: 0.4 });
    const t = window.setTimeout(() => setLive(null), 7000);
    return () => window.clearTimeout(t);
  }, [kitSay, animate, scope]);

  const poke = () => { say(...POKES[pokes.current++ % POKES.length]); };
  const show = live ?? { line, face };

  return (
    <div className={"live-kit " + side}>
      <button type="button" className="kit-poke" onClick={poke} aria-label="Poke Kit">
        <span ref={scope} style={{ display: "block" }}><Kit expr={expr} face={show.face} size={size} float={float} /></span>
      </button>
      <div className="lk-bub" aria-live="polite">
        <AnimatePresence mode="wait" initial={false}>
          <motion.span key={show.line} style={{ display: "block" }} initial={{ opacity: 0, y: 6, scale: .97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -4, transition: { duration: .1 } }}
            transition={{ type: "spring", stiffness: 420, damping: 26 }}>
            {show.line}
          </motion.span>
        </AnimatePresence>
      </div>
    </div>
  );
}

// Fires `fn(value)` once the user pauses typing, and has Kit say the result (skips repeats and nulls).
export function useKitQuip<T>(value: T, fn: (v: T) => [string, Face?] | null, ms = 650) {
  const { say } = useStore();
  const last = useRef("");
  const first = useRef(true);
  useEffect(() => {
    if (first.current) { first.current = false; return; }  // nothing typed yet, just mounted
    const t = window.setTimeout(() => {
      const q = fn(value);
      if (q && q[0] !== last.current) { last.current = q[0]; say(...q); }
    }, ms);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
}
