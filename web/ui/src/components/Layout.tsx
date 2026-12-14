// Header (brand, tabs or onboarding progress, theme button), the page, and the footer.
import type { ReactNode } from "react";
import { Link, NavLink, useLocation } from "react-router";
import { useStore } from "../store";
import { Kit } from "./Kit";
import { APP_VERSION, BUILD_ID } from "../version";

const STEPS: Record<string, number> = { "/setup": 25, "/resume": 50, "/chat": 75 };

const Sun = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
    <circle cx="12" cy="12" r="3.6" /><path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6" />
  </svg>
);
const Moon = () => (
  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" aria-hidden="true">
    <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" />
  </svg>
);

export function Layout({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useStore();
  const { pathname } = useLocation();
  const step = STEPS[pathname];
  const showNav = pathname !== "/" && step === undefined;
  return (
    <div className="app">
      {/* Hash routing: a plain href="#main" would change the route, so move focus instead. */}
      <a href="#main" className="sr-only skip" onClick={e => { e.preventDefault(); document.getElementById("main")?.focus(); }}>Skip to content</a>
      <header className="app-header">
        <div className="in">
          <Link to="/" className="brand" aria-label="Daily Match, home"><Kit expr="happy" size={30} /><span>Daily Match</span></Link>
          {showNav && (
            <nav className="nav" aria-label="Main">
              <NavLink to="/matches" className={({ isActive }) => (isActive || pathname.startsWith("/job") ? "active" : "")}>Matches</NavLink>
              <NavLink to="/applications">Applications</NavLink>
              <NavLink to="/profile">Profile</NavLink>
            </nav>
          )}
          <span className="spacer" />
          <button type="button" className="iconbtn" onClick={toggleTheme}
            aria-label={theme === "light" ? "Switch to dark theme" : "Switch to light theme"}>
            {theme === "light" ? <Sun /> : <Moon />}
          </button>
        </div>
        {step !== undefined && (
          <div className="progress" role="progressbar" aria-label="Setup progress" aria-valuenow={step} aria-valuemin={0} aria-valuemax={100}>
            <i style={{ width: `${step}%` }} />
          </div>
        )}
      </header>
      <main id="main" tabIndex={-1} className="main" style={pathname === "/" ? { padding: 0 } : undefined}>{children}</main>
      <footer className="footer">
        <Link to="/privacy">Privacy</Link>
        <Link to="/">Daily Match</Link>
        <span className="muted" title={`Build ${BUILD_ID}`}>v{APP_VERSION}</span>
      </footer>
    </div>
  );
}
