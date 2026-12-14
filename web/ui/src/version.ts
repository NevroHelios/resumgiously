// Keeps open tabs on the newest build. The build id is baked in at build time (vite.config.ts); the server's
// /version.json names the build it serves now. When they differ, the next page change reloads into the new build
// (never mid-typing). A lazy chunk that no longer exists (old build deleted on deploy) also triggers a reload.
declare const __APP_VERSION__: string;
declare const __BUILD_ID__: string;
export const APP_VERSION = __APP_VERSION__;
export const BUILD_ID = __BUILD_ID__;

let stale = false;

async function check() {
  if (import.meta.env.DEV || stale) return;
  try {
    const r = await fetch("/version.json", { cache: "no-store" });
    if (r.ok && (await r.json()).build !== BUILD_ID) stale = true;
  } catch { /* offline: try again later */ }
}

export function watchVersion() {
  void check();
  window.setInterval(check, 5 * 60 * 1000);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") void check(); });
  window.addEventListener("hashchange", () => { if (stale) window.location.reload(); });
  window.addEventListener("vite:preloadError", () => window.location.reload());
}
