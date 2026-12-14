# Daily Match front end

The web app's screens, as a React + TypeScript app built with Vite. Animation uses `motion`, routing `react-router`
(hash routes).

> **Not in git:** `node_modules` and the build output `dist/`. After a clone or pull, run `pnpm install && pnpm build`
> here, or the server has nothing to serve at `/`.

## Commands

| Command | Does |
|---|---|
| `pnpm install` | dependencies |
| `pnpm build` | type-check, then build to `dist/` (emptied first). `web/server.py` serves it at `/` |
| `pnpm dev` | hot reload on http://127.0.0.1:5173, with `/api` proxied to :8000 (the real server: `uv run python -m web.server --dev`) |
| `pnpm test` | `format.js` tests (Node's built-in test runner) |
| `pnpm lint` | oxlint |

## Layout

| Path | What |
|---|---|
| `src/App.tsx` | routes: `/`, `/setup`, `/resume`, `/chat`, `/matches`, `/job/:uid`, `/applications`, `/profile`, `/privacy` |
| `src/screens/` | one file per screen |
| `src/components/Kit.tsx` | Kit the fox, built from face parts: 14 eyes, 6 brows, 10 mouths, 11 extras (steam, flames, tears...) |
| `src/components/LiveKit.tsx` | the Kit in each page's header. It shows a resting line, and anything the page says through `store.say()` (typing, hovering, saving) replaces it for a few seconds |
| `src/kitBrain.ts` | what Kit says, worked out by rules from the user's own profile, setup, job cards and tracker. Add lines here |
| `src/store.tsx` | shared state (kept per tab in sessionStorage), toasts, the bottom sheet, theme, calm mode |
| `src/api.ts` | typed API client and session id |
| `src/index.css` | design tokens (light and dark), calm mode, every component's styles |
| `src/version.ts` | the build id check (below) |

The home page's poke game (44 escalating lines and faces) is the `POKES` list at the top of `src/screens/Welcome.tsx`.

## Versions

`vite.config.ts` gives every build an id (`package.json` version + git commit + build time). The id is baked into the
bundle and written to `dist/version.json`.
- **Open tabs move up:** `src/version.ts` checks `/version.json` on focus and every 5 minutes. When the build changed,
  the next page change reloads into it.
- **Old files are removed:** each build empties `dist/`, so the previous build's files are gone. A tab that asks for
  one reloads instead of breaking.
- **Release:** bump `version` in `package.json` and tag the commit (`git tag v1.0.1`).

## Accessibility and motion

- Calm mode (Profile) and the OS "reduce motion" setting both stop animation.
- Kit's lines are announced politely to screen readers.
- Every interactive element works from the keyboard.
