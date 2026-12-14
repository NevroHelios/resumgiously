// Client for the FastAPI routes in web/server.py. Same request and response shapes the old front-end used.

export type Mode = "remote" | "hybrid" | "onsite";
export type ModePref = { on: boolean; min: number | null; max: number | null };
export type Setup = {
  modes: Record<Mode, ModePref>;
  currency: string;
  period: "year" | "month" | "hour";
  country: string | null;
  city: string | null;
};
export type Chip = { label: string; value?: string; action?: "match" };
export type ChatMsg = { role: "assistant" | "user"; text: string; chips?: Chip[] };
export type Skill = { name: string; w: number };
export type Profile = {
  level?: number; stage?: string; level_label?: string; exp_years?: number | null; stage_label?: string; target?: string | null;
  languages?: string[]; avoid?: string[]; n_skills?: number; skills?: Skill[]; reloc_countries?: string[];
};
export type Card = {
  uid: string; rank: number; title?: string; company?: string; location?: string; countries?: string[];
  mode?: string; level?: string | null; age_days?: number | null; pay?: (number | null)[] | null; pay_raw?: string; pay_est?: number[] | null; pay_src?: string | null;
  employment_type?: unknown; sponsors_visa?: boolean | null; valid_through?: string | null; reasons?: string[];
  snippet?: string; url?: string; explore?: boolean; skills_have?: string[]; skills_missing?: string[];
  company_group?: string | null;
};
export type Match = {
  picks: Card[]; more: Card[]; programs: Card[]; pool?: number; ms?: number; role_hits?: number | null;
  profile?: Profile; setup?: Setup & Record<string, unknown>;
  filters?: { roles?: string[]; countries_ok?: string[]; [k: string]: unknown };
};
export type TrackerItem = {
  uid: string; title: string; company: string; url: string; location: string;
  status: "saved" | "applied" | "ghosted" | "interviewing" | "offer" | "rejected";
  applied_at: string | null; status_at: string | null;
};
export type Meta = {
  countries: { code: string; name: string; currency: string }[];
  currencies: string[];
  languages: { code: string; name: string }[];
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

const SID_KEY = "dm-sid";
export const getSid = () => sessionStorage.getItem(SID_KEY);
export const clearSid = () => sessionStorage.removeItem(SID_KEY);

// How long a request may take before it counts as lost. A tunnel (VS Code dev tunnels) can drop a request without
// answering, which without a limit left a button spinning for good. Resume reading and the first match of a session
// do real work (Claude, retrieval), so they get longer.
const TIMEOUT_MS = (path: string) =>
  /\/resume$/.test(path) ? 45_000 : /\/match$/.test(path) ? 60_000 : /\/chat$/.test(path) ? 60_000 : 20_000;
// Requests that give the same result when sent twice: a lost one is sent again on its own (twice at most).
// Chat turns and feedback are not, so their errors go to the user, who can try again.
const SAFE_TO_RESEND = (method: string, path: string) =>
  method === "GET" || /^\/session(\/\{sid\}\/(setup|resume|match|profile))?$/.test(path);

// api("POST", "/session/{sid}/chat", body). "{sid}" is filled in; FormData goes as multipart.
export async function api<T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T & { _status: number }> {
  const url = "/api" + path.replace("{sid}", encodeURIComponent(getSid() || ""));
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  // A POST always carries a JSON body ("{}" when there is nothing to send); harmless, and some proxies treat a
  // bodyless browser POST badly.
  else if (body !== undefined || method === "POST") { init.body = JSON.stringify(body ?? {}); init.headers = { "Content-Type": "application/json" }; }
  const tries = SAFE_TO_RESEND(method, path) ? 3 : 1;
  let r: Response | null = null;
  for (let i = 0; i < tries && !r; i++) {
    try { r = await fetch(url, { ...init, signal: AbortSignal.timeout(TIMEOUT_MS(path)) }); }
    catch (e) {
      if (i < tries - 1) continue;
      const timedOut = e instanceof DOMException && e.name === "TimeoutError";
      throw new ApiError(0, timedOut ? "The connection stalled and no answer came back. Please try again."
        : "You seem to be offline. Check your connection and try again.");
    }
  }
  r = r!;
  let data: Record<string, unknown> = {};
  try { data = await r.json(); } catch { /* empty body */ }
  if (!r.ok) {
    if (r.status === 404 && path.includes("{sid}")) clearSid();
    const msg = typeof data.detail === "string" ? data.detail : `Something went wrong (${r.status}). Please try again.`;
    throw new ApiError(r.status, msg);
  }
  return { ...(data as T), _status: r.status };
}

// One fact fixed in the profile panel; the server applies it directly and returns the rebuilt profile.
export type FixField = "target" | "level" | "exp_years" | "stage" | "languages" | "skills_removed" | "avoid" | "reloc_countries";
export const fixProfile = (field: FixField, value: unknown) =>
  api<{ profile: Profile }>("POST", "/session/{sid}/profile", { field, value }).then(r => r.profile);

export async function ensureSession(): Promise<string> {
  let sid = getSid();
  if (!sid) {
    sid = (await api<{ id: string }>("POST", "/session")).id;
    sessionStorage.setItem(SID_KEY, sid);
  }
  return sid;
}
