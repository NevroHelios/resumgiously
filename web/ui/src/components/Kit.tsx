// Kit the fox, built from face parts (eyes, brows, mouth, extras) so screens can mix new moods.
// The seven named expressions keep the original look; `face` overrides them (the Welcome poke game uses it).
import type { ReactNode } from "react";

const INK = "#2A1740";
const RED = "#E2332B";
const BLUE = "#4FA3FF";
const L = 52, R = 98; // eye centres

export type KitExpr = "happy" | "think" | "sniff" | "sleep" | "oops" | "party" | "worry";
export type Eyes = "dot" | "closed" | "happy" | "wide" | "tiny" | "squint" | "half" | "side" | "roll" | "glare" | "twitch" | "x" | "fire" | "party";
export type Brows = "none" | "think" | "raised" | "one" | "worried" | "angry" | "furious";
export type Mouth = "none" | "flat" | "frown" | "wavy" | "o" | "smirk" | "pout" | "teeth" | "snarl" | "shout" | "grin";
export type Extra = "zz" | "sweat" | "anger" | "steam" | "flush" | "tear" | "bang" | "vein" | "curse" | "flames" | "hat";
export type Face = { e: Eyes; b?: Brows; m?: Mouth; x?: Extra[]; heat?: number };

const PRESETS: Record<KitExpr, Face> = {
  happy: { e: "dot" },
  think: { e: "dot", b: "think" },
  sniff: { e: "happy" },
  sleep: { e: "closed", x: ["zz"] },
  oops: { e: "wide", m: "o" },
  party: { e: "party", m: "grin", x: ["hat"] },
  worry: { e: "dot", b: "worried", m: "frown" },
};

const both = (f: (cx: number, s: 1 | -1) => ReactNode) => <>{f(L, 1)}{f(R, -1)}</>;
const line = { stroke: INK, strokeWidth: 5, fill: "none", strokeLinecap: "round" as const };

function EyesSvg({ e, fur }: { e: Eyes; fur: string }) {
  switch (e) {
    case "closed": return both(c => <path d={`M${c - 8} 76 Q${c} 84 ${c + 8} 76`} {...line} />);
    case "happy": return both(c => <path d={`M${c - 8} 78 Q${c} 68 ${c + 8} 78`} {...line} />);
    case "party": return both(c => <path d={`M${c - 10} 80 L${c} 68 L${c + 10} 80`} {...line} />);
    case "wide": return both(c => <><circle cx={c} cy={76} r={9} fill="#fff" stroke={INK} strokeWidth={3} /><circle cx={c} cy={78} r={3} fill={INK} /></>);
    case "tiny": return both(c => <><circle cx={c} cy={76} r={10} fill="#fff" stroke={INK} strokeWidth={3} /><circle cx={c} cy={76} r={2} fill={INK} /></>);
    case "squint": return both(c => <path d={`M${c - 9} 76 L${c + 9} 76`} {...line} />);
    case "half": return both(c => <><circle cx={c} cy={78} r={7} fill={INK} /><rect x={c - 9} y={68} width={18} height={9} fill={fur} /><path d={`M${c - 9} 77 L${c + 9} 77`} {...line} strokeWidth={4} /></>);
    case "side": return both(c => <><ellipse cx={c} cy={76} rx={10} ry={7} fill="#fff" stroke={INK} strokeWidth={3} /><circle cx={c + 5} cy={77} r={3.5} fill={INK} /></>);
    case "roll": return both(c => <><circle cx={c} cy={76} r={9} fill="#fff" stroke={INK} strokeWidth={3} /><circle cx={c} cy={70} r={3.5} fill={INK} /></>);
    case "glare": return both((c, s) => <polygon points={`${c - 9 * s},70 ${c + 9 * s},77 ${c + 7 * s},84 ${c - 7 * s},84`} fill={INK} strokeLinejoin="round" />);
    case "twitch": return <><circle cx={L} cy={76} r={7} fill={INK} /><path d={`M${R - 9} 74 L${R + 9} 78`} {...line} /></>;
    case "x": return both(c => <path d={`M${c - 7} 69 L${c + 7} 83 M${c + 7} 69 L${c - 7} 83`} {...line} />);
    case "fire": return both((c, s) => <><polygon points={`${c - 10 * s},69 ${c + 10 * s},77 ${c + 8 * s},85 ${c - 8 * s},85`} fill="#fff" stroke={INK} strokeWidth={3} strokeLinejoin="round" /><circle cx={c} cy={80} r={3} fill={RED} /></>);
    default: return both(c => <circle cx={c} cy={76} r={7} fill={INK} />);
  }
}

function BrowsSvg({ b }: { b: Brows }) {
  const w = b === "furious" ? 7 : 4;
  switch (b) {
    case "think": return <path d="M40 60 L66 64" stroke={INK} strokeWidth={4} fill="none" />;
    case "raised": return both(c => <path d={`M${c - 10} 60 Q${c} 52 ${c + 10} 60`} {...line} strokeWidth={4} />);
    case "one": return <><path d="M40 63 L64 63" {...line} strokeWidth={4} /><path d={`M88 58 Q98 48 110 56`} {...line} strokeWidth={4} /></>;
    case "worried": return <><path d="M38 64 L64 58" stroke={INK} strokeWidth={4} /><path d="M112 64 L86 58" stroke={INK} strokeWidth={4} /></>;
    case "angry": case "furious": return <><path d="M38 56 L64 66" {...line} strokeWidth={w} /><path d="M112 56 L86 66" {...line} strokeWidth={w} /></>;
    default: return null;
  }
}

function MouthSvg({ m }: { m: Mouth }) {
  switch (m) {
    case "flat": return <path d="M65 114 L85 114" {...line} strokeWidth={4} />;
    case "frown": return <path d="M62 116 Q75 106 88 116" {...line} strokeWidth={4} />;
    case "wavy": return <path d="M60 114 q5 -5 10 0 t10 0 t10 0" {...line} strokeWidth={3.5} />;
    case "o": return <ellipse cx={75} cy={115} rx={8} ry={6} fill={INK} />;
    case "smirk": return <path d="M64 114 Q78 118 88 108" {...line} strokeWidth={4} />;
    case "pout": return <path d="M69 117 Q75 111 81 117" {...line} strokeWidth={4} />;
    case "grin": return <path d="M60 108 Q75 128 90 108 Z" fill="#FF8FB1" stroke={INK} strokeWidth={3} />;
    case "teeth": return <g stroke={INK} strokeWidth={3}><rect x={60} y={107} width={30} height={12} rx={3} fill="#fff" /><path d="M67.5 107 V119 M75 107 V119 M82.5 107 V119" /></g>;
    case "snarl": return <g stroke={INK} strokeWidth={3} strokeLinejoin="round"><path d="M58 112 L92 104 L92 120 L58 120 Z" fill="#fff" /><path d="M66 110 L68 117 L70 109 M80 107 L82 114 L84 106" fill="none" /></g>;
    case "shout": return <g stroke={INK} strokeWidth={3}><ellipse cx={75} cy={116} rx={13} ry={11} fill={INK} /><ellipse cx={75} cy={122} rx={7} ry={4} fill="#FF6B8B" stroke="none" /></g>;
    default: return null;
  }
}

function ExtrasSvg({ x }: { x: Extra[] }) {
  const has = (k: Extra) => x.includes(k);
  return <>
    {has("flush") && <><ellipse cx={40} cy={94} rx={13} ry={7} fill={RED} opacity={0.45} /><ellipse cx={110} cy={94} rx={13} ry={7} fill={RED} opacity={0.45} /></>}
    {has("tear") && <path className="drip" d="M44 86 Q40 96 44 100 Q48 96 44 86Z" fill={BLUE} stroke={INK} strokeWidth={1.5} />}
    {has("sweat") && <path className="drip" d="M132 46 Q124 60 132 64 Q140 60 132 46Z" fill={BLUE} stroke={INK} strokeWidth={2} />}
    {has("vein") && <g className="pulse" stroke={RED} strokeWidth={3.5} fill="none" strokeLinecap="round"><path d="M68 44 Q72 50 68 56" /><path d="M82 44 Q78 50 82 56" /><path d="M66 50 L84 50" /></g>}
    {has("anger") && <g className="pulse" stroke={RED} strokeWidth={4} fill="none" strokeLinecap="round"><path d="M110 18 Q117 25 110 32" /><path d="M130 18 Q123 25 130 32" /><path d="M112 16 Q120 23 128 16" /><path d="M112 34 Q120 27 128 34" /></g>}
    {has("bang") && <text className="pop" x={4} y={30} fontSize={34} fontWeight={900} fill={RED} stroke={INK} strokeWidth={1.5}>!</text>}
    {has("curse") && <text className="pop" x={12} y={2} fontSize={18} fontWeight={900} fill={RED}>#@$%!</text>}
    {has("steam") && <g className="steam" fill="#cfd3da" stroke={INK} strokeWidth={2}><circle cx={18} cy={30} r={7} /><circle cx={10} cy={18} r={5} /><circle cx={132} cy={30} r={7} /><circle cx={140} cy={18} r={5} /></g>}
    {has("flames") && <g className="flame" stroke={INK} strokeWidth={3} strokeLinejoin="round"><path d="M45 34 Q40 10 55 -6 Q56 12 66 4 Q64 20 75 -18 Q86 20 84 4 Q94 12 95 -6 Q110 10 105 34 Z" fill="#FF6A1A" /><path d="M58 34 Q56 18 66 10 Q68 22 75 2 Q82 22 84 10 Q94 18 92 34 Z" fill="#FFD43B" strokeWidth={2} /></g>}
    {has("hat") && <polygon points="55,12 75,-22 95,12" fill="#7B4DFF" stroke={INK} strokeWidth={4} strokeLinejoin="round" />}
    {has("zz") && <>
      <text className="zz" x={118} y={22} fontSize={22} fontWeight={800} fill="#7B4DFF">z</text>
      <text className="zz b" x={132} y={4} fontSize={16} fontWeight={800} fill="#7B4DFF">z</text>
    </>}
  </>;
}

// Fur shifts from orange toward angry red as heat goes 0 -> 1.
const furOf = (h: number) => `rgb(255, ${Math.round(138 - 88 * h)}, ${Math.round(61 - 21 * h)})`;

export function Kit({ expr = "happy", face, size = 100, float = false, label }: { expr?: KitExpr; face?: Face; size?: number; float?: boolean; label?: string }) {
  const f = face ?? PRESETS[expr];
  const fur = furOf(f.heat ?? 0);
  const x = f.x ?? [];
  return (
    <svg className={"kit" + (float ? " kit-float" : "")} viewBox="0 -25 150 175" width={size} height={(size * 175) / 150}
      role={label ? "img" : undefined} aria-label={label} aria-hidden={label ? undefined : true} xmlns="http://www.w3.org/2000/svg">
      <polygon points="20,50 35,10 62,40" fill={fur} stroke={INK} strokeWidth="4" strokeLinejoin="round" />
      <polygon points="130,50 115,10 88,40" fill={fur} stroke={INK} strokeWidth="4" strokeLinejoin="round" />
      <ellipse cx="75" cy="85" rx="62" ry="52" fill={fur} stroke={INK} strokeWidth="4" />
      <path d="M20 100 Q75 140 130 100 Q110 78 75 96 Q40 78 20 100Z" fill="#fff" />
      <EyesSvg e={f.e} fur={fur} />
      <BrowsSvg b={f.b ?? "none"} />
      <circle cx="75" cy="98" r="6" fill={INK} />
      {!x.includes("flush") && <><circle cx="40" cy="92" r="7" fill="#FF8FB1" opacity="0.8" /><circle cx="110" cy="92" r="7" fill="#FF8FB1" opacity="0.8" /></>}
      <MouthSvg m={f.m ?? "none"} />
      <ExtrasSvg x={x} />
    </svg>
  );
}
