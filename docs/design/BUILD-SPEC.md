# Daily Match with Kit: build spec

Version 1.0, Dec 9 2026. Stack-agnostic. Written so an AI coding agent can build the front end end to end without asking questions.

Read this file, then open `prototype/index.html` (clickable, light and dark) and `tokens/tokens.css`. The prototype is the visual source of truth. This file is the behavioural source of truth. If they disagree, this file wins, and note the difference.

## 0. How to use this spec

1. Read sections 1 to 4 fully (product, rules, tokens, components).
2. Build in the order in section 12.
3. For each screen (section 6), match layout to the prototype, then implement every state and every copy string listed.
4. Check the acceptance criteria (section 11) before calling anything done.
5. Anything marked **OPTIONAL** is a pending idea the owner has not approved. Build it behind a feature flag, default off. Anything marked **NOT BUILT (backend)** needs an API that does not exist yet: build the UI against the mock contract in section 8 and stub it.

Status words used throughout:
- **BUILT**: the backend or logic exists today.
- **NOT BUILT (backend)**: UI is wanted, backend is missing.
- **OPTIONAL**: owner has not ruled on this idea. Flag off.
- **PROPOSAL**: a design default chosen to unblock the build. Easy to change.

## 1. Product

**Name:** Daily Match, with a fox guide called Kit (the look is called Kitsune). In code the product is "Daily Match"; Kit is the assistant's name and mascot. Owner's call on whether Kit replaces the unnamed "Assistant" is a PROPOSAL (default: yes, adopt Kit).

**What it does:** A job seeker uploads a resume and answers up to six chat questions. The engine ranks a snapshot of about 2.26M postings and shows 10 picks a day (the 10th is a "Wildcard pick"), each with plain reasons and per-signal fit bars. It never shows an overall match percentage.

**Users:** Technical job seekers, students to senior engineers. India-first defaults (country IN, currency INR), global matching.

**Platforms:** Web, desktop first, one responsive breakpoint at 920px (a 390px phone layout is specified). English only. No native app.

**Backend today (do not redesign):** 4-step flow Work setup, Resume, Chat, Matches. Sessions are in memory (a refresh loses everything). No accounts. 10 picks, max one per company. Programs list of up to 5. "Show 20 more". Engine takes 60 to 120 s to load after a server start; a match takes 0.2 to 1.5 s.

**Production data rules (design for these):**
- Restricted job-board rows (Indeed, Glassdoor, Naukri, LinkedIn via scraping) are hidden in production. No "Internal source" tag anywhere.
- The India feed is thinner and most jobs have no pay. About 7% of jobs list pay. "Pay not listed" is a common state, not an error.
- 41% of company names are raw slugs (for example `semgrep`) and 21% of locations are raw EURES codes (for example `DE:DEA1C,DE712`). Clean these in the UI (section 7).
- Snapshot is dated (Dec 7 2026). Expired postings are not re-checked. Never write "live" or "verified" next to a job.

## 2. Design rules (non-negotiable)

1. **Say why.** Every pick shows up to 4 reason lines. No pick without reasons.
2. **No fake precision.** No overall 0 to 100 score, no "great match", no reply odds, no hassle score, no employer response rates. Fit bars are labelled "fit signals, not probabilities".
3. **Unknown stays unknown.** Missing pay shows "Pay not listed". Missing visa info shows "Sponsorship not stated". Missing level shows nothing or "Seniority not stated", never a guess.
4. **Numbers, not adjectives.** "Matches 4 of your 8 core skills", not "great fit". No hype words: perfect, dream, amazing.
5. **Admit limits.** Banners say when few jobs match. Empty states say what to widen.
6. **User sends, Kit never does.** Daily Match never applies, emails or messages anyone for the user. Apply opens the employer page in a new tab.
7. **No fake urgency.** "Closes Dec 10" only where the posting states a close date (`valid_through`, about 8% of jobs). No countdown timers, no streaks.
8. **Nothing hidden from the user about their data.** Privacy page says what leaves the device (section 6, screen 10). The old line "read on this machine, never stored" is false and must not appear anywhere.

## 3. Design tokens

Source: `tokens/tokens.json` (canonical), `tokens/tokens.css` (generated, CSS custom properties). Light is the default; dark is set with `data-theme="dark"` on `<html>`. Respect `prefers-color-scheme` on first visit and then the user's saved choice.

| Role | Light | Dark (grey) |
|---|---|---|
| bg | #FFE8F0 | #18181B |
| surface | #FFFFFF | #27272A |
| panel | #F1EBFF | #3F3F46 |
| soft | #FFF4F8 | #2E2E32 |
| outline | #2A1740 | #A1A1AA |
| shadow (hard offset) | #2A1740 | #52525B |
| text | #2A1740 | #FAFAFA |
| muted | #6B5A82 | #B4B4BC |
| accent (fills) | #7B4DFF | #D4D4D8 |
| accent-text (small purple text) | #6B3FF0 | #D4D4D8 |
| my chat bubble | #7B4DFF / white text | #D4D4D8 / #18181B text |
| focus ring | #7B4DFF | #FFD93D |

Shared in both themes: yellow #FFD93D (primary button, caution), green #6EE7B7 (good), pink #FF8FB1 (risk), blue #93C5FD (info), orange #FF8A3D (wildcard, closing soon), on-pastel text #1B0F2E. Pastel fills always carry on-pastel text in both themes.

Type: Noto Sans (fallback Inter, system-ui). Weights: 500 body, 700 strong, 800 headings and buttons. Sizes: h1 38, h2 28, h3 20, h4 15, body 16, small 14, xs 12.5, kicker 14 uppercase with 2.5px letter spacing. Never use weights below 500.

Shape: 3px outline on cards and chips (2.5px on small controls, 4px on windows). Hard offset shadow with zero blur: card `0 7px 0`, button `0 4px 0`, window `0 10px 0`. Radii: pill 999, card 22, job card 20, bubble 20, window 26, phone 40, tag 10. Spacing scale 4, 8, 12, 16, 20, 24, 32, 40.

Motion: entering views fade up 8px over 240ms; job cards stagger 40ms; chips pop 120ms; bars fill over 600ms; Kit tilts his head while thinking. With `prefers-reduced-motion` all motion is off.

Contrast (checked): text on bg 13.9 (light) and 17.0 (dark); muted on bg, surface and panel at least 4.5 in both themes; on-pastel on yellow, green, pink at least 8.5. Do not put `muted` on a pastel fill. Do not use `accent` (#7B4DFF) for small text on light; use `accent-text`.

Dark theme details: outlines are light grey, so cards stay readable without color. Kit gets a 1px light glow in dark (`drop-shadow`) so his dark outline does not vanish.

Kit expressions (SVG in `prototype/assets/kit-*.svg`): happy (default, greeting, results), think (ranking, low confidence), sniff (searching, parsing), sleep (empty, daily cap), oops (errors), party (applied, reply), worry (expired, offline). Each is a 150 by 175 viewBox SVG. Always give it an `aria-label`.

## 4. Components

Build these once, then compose. Class names match `prototype/app.css`; mirror or map 1:1.

| Component | Rules |
|---|---|
| Button `.btn` | Pill, yellow fill, on-pastel text, 2.5px outline, 4px hard shadow. Variants: `ghost` (surface fill), `sm`. Active state moves down 3px and shrinks shadow. Disabled 50% opacity, not-allowed cursor. Min height 40px, 32px for `sm` on desktop, 44px on touch. |
| Chip `.chip` | Pill, 2.5px outline. Single-select chip group uses `aria-pressed`. Pressed = yellow. Colored variants g, p, b for status. |
| Tag `.tag` | Small rounded label on cards: mode, level, posted age, pay, job type, closing soon. Colors: green good, yellow unknown or caution, pink risk, blue info, orange closing or wildcard. |
| Card `.card` | Surface, 3px outline, 22px radius, hard shadow. `.panel` variant uses panel fill. |
| Job card `.job` | See screen 5. Whole card is a link to the detail view; Apply is on detail only (see 6.5 for why). |
| Mode card `.mode` | `role="checkbox"`, `aria-checked`, contains Min and Max inputs. Whole card toggles; inputs do not toggle. Keyboard: space toggles. |
| Segmented control `.seg` | 2 to 3 options, one pressed. |
| Bar `.bar` | 14px tall, 2.5px outline, fill color by meaning. Used for skill weights and fit signals. Always show the number next to it. |
| Chat bubble `.bub` / `.me` | Kit left (panel fill), user right (me-bg). Chips for answers sit under Kit's bubble. |
| Banner `.banner` | Yellow caution (default), blue info, pink risk. Full-width, 3px outline. |
| Switch `.sw` | `role="switch"` with `aria-checked`. |
| Bottom sheet `.sheet` | Used for "Did you apply?". Slides up 240ms, `role="dialog"`, focus moves into it, Escape closes. |
| Toast `.toast` | Top right, green, 2.2 s, `role="status"`. |
| Kit | SVG with expression prop. Props: expression, size. |
| Optional tag `.opt` | Dashed pill labelled "Optional idea" shown only in the prototype and design review. Do not ship it to users. |

States for every interactive component: default, hover (panel fill on chips), focus-visible (3px focus ring, 3px offset), pressed, disabled. Focus ring must never be removed.

## 5. Information architecture

Top bar (sticky): brand (Kit + "Daily Match"), 4-step nav (Work setup, Resume, Chat, Matches), engine status text ("Connecting…", then "2.26M jobs ready"), theme toggle. Step nav marks the current step with `aria-current="step"`; completed steps are links, future steps are disabled until the minimum data exists.

Routes (hash or path, your choice): `welcome`, `setup`, `resume`, `chat`, `today`, `job/:id`, `funnel` (OPTIONAL), `tailor/:id` (OPTIONAL, NOT BUILT), `tracker` (NOT BUILT, needs accounts), `states` (design reference only), `privacy`, plus mobile variants of the same routes.

Minimum before jobs show: one work mode, a country, and a resume that parses (at least 40 words). Chat is optional; "Skip ahead: find matches" is available from the moment the resume is read.

## 6. Screens

Every screen below lists purpose, layout, data fields, copy, interactions, states. Quoted copy marked **verbatim** exists in the product and must not be reworded. Other copy is a PROPOSAL and may be edited for voice, keeping the rules in section 2.

### 6.1 Welcome (BUILT as a redesign)
- Purpose: explain in one screen, start.
- Layout: left column kicker "Daily Match with Kit", h1 "10 jobs a day that fit you, and the reason for each.", lead paragraph, primary "Start, it takes 3 minutes", ghost "What happens to my resume?" (to privacy). Right column Kit (happy, 150px) with one sample job card beside him. The card must not overlap or clip Kit's face or its own text at any width.
- Fine print under buttons: "No account needed to try it. Your resume is processed by Claude (Anthropic) and cached; see exactly what leaves your device." (links to privacy).
- Sample-data note: "Sample data: jobs are real rows from the Dec 7 snapshot. Reasons, pay math and counts are illustrative." Keep this line wherever sample data is shown in a demo build; remove in production.
- States: engine loading shows the status text in the top bar only; Start stays enabled.

### 6.2 Work setup (BUILT)
- Purpose: modes, pay floors, country.
- Fields: currency select (50 currencies, default INR), "Pay is" segmented control (per year default, per month), three mode cards Remote (preselected), Hybrid, Onsite, each with Min and Max number inputs, Country select (required, default IN), City text (optional; show "recommended" hint when hybrid or onsite is on).
- Rules: at least one mode is required. Max is collected and validated (min must not exceed max) but the matcher does not use it yet: do not claim it filters. Jobs with no pay pass a pay floor, and the UI says so in the helper line.
- Errors, verbatim: "Pick at least one way of working." and "{Mode}: the minimum is above the maximum."
- Copy: h1 "How do you want to work?"; lead "Pick every way you would work. Each has its own pay floor. Max is saved but does not filter yet."; helper beside Continue: "Pay is converted approximately. Jobs with no pay listed still show, labelled."
- Primary action: "Continue →".

### 6.3 Resume (BUILT, plus OPTIONAL X-ray)
- Layout: drop zone (dashed 4px, panel fill) that accepts PDF, DOCX, TXT, MD up to 8 MB, plus a "paste text" link. Keyboard operable (Enter opens file picker).
- Parsing state: Kit sniff, "Reading your resume…" and a rotating subline: "Finding sections, dates and skills" / "Weighting recent work above old work" / "Placing your level".
- Errors, verbatim:
  - Wrong type: "Please upload a PDF, DOCX or plain-text resume."
  - Too large: "That file is over 8 MB. Please upload a smaller PDF, DOCX or text file."
  - Unreadable: "Couldn't read that file ({Exception}). Try another format, or paste the text."
  - Under 40 words: "I could only read a few words from that file. If it's a scanned PDF, try a DOCX or paste the text instead." (OCR is NOT BUILT.)
  - No resume yet: "Upload your resume first."
- Partial parse (fewer than 5 skills) continues, with the chat opener below.
- **OPTIONAL: Resume X-ray.** After parse, a card lists skills found with weight bars (0 to 1). User can drop a skill, keep it, or add one. Low-confidence or odd skills get a pink chip "Is this right? Looks like a parser slip" (example: "electronic health records" at 0.49). Edits change the profile skills sent to matching. NOT BUILT (backend): confirm and remove skills.
- Footer actions: "Looks right, continue →" and "Skip ahead: find matches".
- Privacy: show a one-line link "What happens to my resume?" under the drop zone. Never "never stored".

### 6.4 Chat and Kit's notebook (BUILT, plus OPTIONAL notebook)
- Layout: two columns. Left: conversation. Right: live profile panel that updates as answers arrive.
- Chat rules: every question accepts free text or one tap on a chip. Chips are single select. No sliders, no multi-select. Send button has an aria-label.
- Questions in order (**verbatim intent**, placeholders in braces):
  0. Opener: "I've read your resume. I count **{n} skills** and **{years}** of work experience, so I'd place you at **{level}**. A few quick questions so your matches fit." If fewer than 5 skills: "I could only pick out a few skills from that file, so your answers here matter more than usual. (A text-based PDF or DOCX usually reads better than a scanned one.)"
  1. Target (always): "Your most recent role is **{title}**. What kind of role do you want next? Name one or more titles, or tap a suggestion." Chips: up to 4 suggestions.
  2. Relocate (only if hybrid or onsite is picked): "For onsite and hybrid roles: should I stay close to **{city}**, or would you move? Abroad means roles that sponsor a visa, unless you tell me countries you can already work in." Chips: "Stay near {where}", "Only in {Country}", "{Country} and abroad", "Abroad only".
  3. Level (always): experienced users: "…I'll focus on **{level}** roles, plus one step either side… Does that sound right?" with chips "Sounds right", "Go more junior", "Go more senior". Students: "…Want me to also include **stretch roles**, one level up?" with chips "Just my level", "Include stretch roles", "Go more junior", "Go more senior".
  4. Languages: "I'll only show jobs in languages you can work in. From your resume that's **{langs}**. Any others you speak at a professional level?" Chip: "That's all".
  5. Avoid: "Any companies you'd rather not see, such as your current employer or places you've already applied to?" Chip: "No one".
  6. Extra: "Last one: anything else I should know? For example industries you love or want to avoid, technologies you want more of, or whether you need visa sponsorship." Chip: "Nothing else, find my matches".
  End: "That's everything I need. Check the profile on the right, then find your matches. You can change any answer later." Chip: "Find my matches".
- Note: visa need typed in "extra" is currently echoed back but not used in matching. Do not promise filtering on it.
- Profile panel fields: level, years (stage is read-only), "Your resume reads as…" (up to 3 role names), avoids, top 18 skills with weight bars, readiness line "It lists {n}% of the key skills for {role}." When readiness is under 25%: "{role}: these roles are a stretch for this resume."
- **OPTIONAL: Kit's notebook.** The same panel with every line editable and a "why?" chip showing the evidence for each belief. NOT BUILT (backend): edits write back to the profile.
- Wrong chat error, verbatim: "Sorry, something went wrong: {message}"

### 6.5 Today / Matches (BUILT)
- Header: kicker "Step 4 · Today", h1 "Your 10 picks for {weekday}", Kit happy at top right.
- Toolbar: **OPTIONAL** pace control (Calm 3, Steady 10, Sprint more) , "Why not more? ▸" link (OPTIONAL funnel), pay display chip, "All filters", "Refresh". Default pace is Steady 10 (PROPOSAL; code gives 10, an older spec says 3).
- Few-matches banner (yellow), shown when fewer than 5 jobs have a title matching the chosen roles. **Verbatim:** "Only **{n}** job(s) with your filters ha(s/ve) a title matching {roles}. The rest below are the closest matches, not those roles. To see more, allow onsite or abroad, pick a longer time window, or turn on stretch." For n = 0: "No job with your filters has a title matching {roles}…"
- Job card (see data in section 8):
  - Rank badge (1 to 10), title, "{company} · {location} · {mode}".
  - Tags: mode (Remote, Hybrid, Onsite, or "Onsite (not stated)" when unknown), level (only if confidence at least 0.6), "Posted {n} days ago", pay tag or yellow "Pay not listed", job type (normalised, see section 7), green "Sponsors visa" or pink "Needs a visa" only where known.
  - Up to 4 reason lines, in this order: skills match, must-haves, seniority, location. Warning dot (yellow) when the reason points to a gap or step up.
  - Wildcard (#10): panel fill, orange sticker "Wildcard pick", and a reason that says why it differs: "Different from your usual roles, shown as an explore slot".
  - **OPTIONAL: "from Daily Match" count.** See 6.12. Hidden unless threshold met.
  - **OPTIONAL: "Closes {date}"** orange tag, only when `valid_through` exists and is in the future (about 8% of jobs).
- Under the list: "Show 20 more good fits" and the Programs block: up to 5 programs with the verbatim note "Kept apart from jobs: they are time-boxed, may be unpaid or charge fees, and are applied to differently."
- Max one pick per company. Never show restricted-source rows.
- States: loading "Finding your matches…" with 3 skeleton cards; engine warming "Getting the job index ready…" plus the status string, auto-retry every 2.5 s; empty "No matches with these settings" with "Nothing passed your filters. Try widening a salary floor, adding a way of working, or saying you'd relocate."; error "Something went wrong" with "Request failed ({status})".
- Whole card is the link to the detail view. Apply lives on detail so the tracking loop (6.12) has one entry point.

### 6.6 All filters (BUILT)
Inline panel (a `<details>`, not a modal). Fields and rules: level (chosen level becomes the floor), pay floor per mode, location and countries ("Also these countries"), "No relocation abroad: abroad only for remote jobs", posting window (7, 14, 30, 90, any) and "include undated", roles (max 10, 80 chars each), "Title must match", languages, "More of" and "Less of" keywords, never-show companies, job types (default full time plus internship). Primary "Apply filters". Re-ranks immediately.

### 6.7 Job detail (BUILT inline; full page NOT BUILT)
- Header: back link, kicker "Pick {n}", title, meta line, tags.
- Left: "Why Kit picked it" (all reason lines), then "Details and why it ranked here": seven fit bars with numbers: Text relevance, Title fit, Experience fit, Language fit, City fit, Role-type fit, Location fit. Subline: "These are fit signals from 0 to 100, not probabilities. There is no overall score." Snippet text (up to 1800 chars) under a "From the posting" heading.
- Right column:
  - **OPTIONAL: Pay lens.** Segmented lakh per year, per month, in-hand ≈. Default lakh per year ("₹18L – ₹20L"). INR lakh and crore formatting is NOT BUILT: implement your own formatter (do not rely on `Intl` compact notation). In-hand needs tax and CTC split, which is not captured: show "≈" and the line "In-hand needs tax and CTC split, which Daily Match does not know. Estimates are labelled approximate." Hide the in-hand option when pay is not listed.
  - **OPTIONAL: Visa passport.** Shows the user's work-authorization countries versus this job's country: green "No visa needed", pink "Needs a visa", grey "Sponsorship not stated" (95.6% of jobs are null). Unknown stays labelled unknown.
  - **OPTIONAL: From Daily Match count** card (6.12).
  - Primary "Apply ↗" (opens the employer page, `apply_url` else `url`, new tab, `rel="noopener noreferrer"`), helper "Opens the employer's page in a new tab. Daily Match never applies for you." Secondary: "Save", "Not for me" (reasons: company, role, level, location, pay, other; NOT BUILT UI, backend exists), "Tailor resume" (OPTIONAL).
- States: pay not listed, level unknown, raw company and location cleaned, "Closes {date}" where known.

### 6.8 Tailor resume (OPTIONAL, NOT BUILT)
Truth lock. Kit rewords resume lines using only facts already in the resume. Each change shows Before (pink, struck) and After (green) with "source: {section}, line {n}" and requires Accept, Edit or Keep original. A closing line: "I only used facts from your resume. Nothing invented." A cover-note draft follows the same rule, and the user copies and sends it themselves. No bulk tailoring (LLM calls are allowed only on low-volume, user-picked jobs). No output formats or versioning beyond copy and download.

### 6.9 Tracker (NOT BUILT, needs accounts)
- Four columns: Saved, Applied, Interviewing, Not selected (offer shows as a green card inside Interviewing or its own column when present). Proposed full status enum: saved, applied, viewed, interviewing, offer, rejected, withdrawn, ghosted (label "No reply yet").
- Each application: company, title, url, source (portal, linkedin_export, gmail, manual), applied_at, status, status_at, resume_version, note.
- Applied cards older than 10 days with no update show "Heard back?" with chips: No reply, Interview, Offer, Rejected. Answers save immediately and show a confirmation line.
- Follow-up nudge for quiet applications: Kit offers a draft; the user sends it, never Kit (OPTIONAL).
- Applied jobs are suppressed from future picks and their titles and companies become role hints.
- Import (LinkedIn export ZIP, Gmail read-only, GitHub skill evidence) is later and needs explicit consent screens. Not part of v1.

### 6.10 Privacy (OPTIONAL page, but the false line must be fixed regardless)
Plain table: what, where it goes, how long. Rows: resume text (to Claude/Anthropic for reading; parse result cached on our server, period to confirm), contact details (dropped by the parser, not kept), profile (never shown to employers; session only until accounts exist). Buttons: Export my data, Delete everything (both NOT BUILT). Legal wording here is a placeholder for a lawyer. Needs a consent line before upload once the legal text exists.

### 6.11 Funnel "Why only 10?" (OPTIONAL)
A stack of horizontal bars from all postings down to the 10 picks, with counts per step (all postings, technical and usable, posted in window, mode and country, level and years, pay floor, best 10 with one per company). Each step has a "Loosen …" chip that opens the matching filter. Counts come from the engine; numbers in the prototype are illustrative. Honest rule: no step may be shown unless the engine returns its count.

### 6.12 Apply tracking loop and on-platform counts (OPTIONAL, needs accounts)
This comes from the owner's latest idea: show how many people applied via the platform, and track outcomes.

Tracking, cheapest first:
1. **Apply click.** Pressing Apply ↗ logs `apply_click` (user, job uid, timestamp) and opens the employer page. This counts clicks, not applications.
2. **"Did you apply?"** When the user returns to the tab (window focus or visibility change after the click), a bottom sheet asks: "Did you apply to {company}?" Buttons: "Yes, I applied", "Not yet", "Changed my mind". One tap. "Yes" sets status applied and shows the toast "Logged in your tracker". Ask at most once per job per click; never nag.
3. **"Heard back?"** After about 10 days, Kit asks per applied job: No reply, Interview, Offer, Rejected. In the tracker and in the digest.
4. Later, optional Gmail import for verified data. Heavy on consent; not in v1.

Counts shown to users:
- Label always: "{n} from Daily Match applied". Sublabel: "Not total applicants." Never present it as total applicants.
- Hidden when n is below a threshold. Default threshold 20 (PROPOSAL; make it a config value).
- Show next to context: posting age and "how long open". Never as a verdict or a rank input.
- Count source: distinct users with status applied for that job uid. Exclude "apply_click" only.
- Later, when enough outcome data exists: "People like you who applied heard back {x}% of the time", only above a higher threshold (PROPOSAL: 50 answers per segment), always with the sample size shown.
- Do not scrape LinkedIn applicant counts.
- Privacy: counts are aggregate only; never show who applied.

### 6.13 States library
Implement all of these with Kit's matching expression and the exact copy. Items marked proposal are not backed by the backend yet.

| State | Kit | Copy |
|---|---|---|
| Engine loading | sniff | "Getting the job index ready…" + status "loading full corpus (jobs, index, embeddings)" |
| Matching | think | "Finding your matches…" (3 skeleton cards) |
| No jobs | sleep | "No matches with these settings" / "Nothing passed your filters. Try widening a salary floor, adding a way of working, or saying you'd relocate." |
| Few role matches | none | Yellow banner (6.5) |
| Wrong file type | oops | "Please upload a PDF, DOCX or plain-text resume." |
| Too large | oops | "That file is over 8 MB. Please upload a smaller PDF, DOCX or text file." |
| Unreadable | oops | "Couldn't read that file ({Exception}). Try another format, or paste the text." |
| Scanned or short | oops | "I could only read a few words from that file. If it's a scanned PDF, try a DOCX or paste the text instead." |
| Partial parse | none | The under-5-skills opener (6.4) |
| Session lost | worry | "Session expired. Please start again." (404 on session) |
| Generic error | oops | "Request failed ({status})"; chat: "Sorry, something went wrong: {message}"; matches: "Something went wrong" |
| Conflicting prefs | none | "Pick at least one way of working." / "{Mode}: the minimum is above the maximum." |
| Pay not listed | none | Yellow tag "Pay not listed" (never imply the job meets the floor) |
| Applied logged | party | "Logged. Good luck." (proposal) |
| Offline | worry | "Lost the connection. Your answers stay on this device. Retrying in 10 seconds." (proposal) |
| Job expired | worry | "This one just closed." Only where `valid_through` has passed (proposal; re-fetch diffing is NOT BUILT) |
| Rate limit or daily cap | sleep | proposal; no backend |

### 6.14 Mobile (390px) and digest
- Same routes. Single column, top bar collapses (hide step nav, keep brand and theme). Bottom tab bar: Picks, Tracker, Kit, Profile (Tracker and Profile need accounts; hide until then).
- Job cards stack, tags wrap, fit bars use a 110px label column. Apply button full width, 44px min height. Safe-area padding at the bottom.
- **OPTIONAL digest** (WhatsApp or email, NOT BUILT: needs scheduler and sending). Morning message, default 8:30 am IST, quiet hours 10 pm to 7 am, weekdays. WhatsApp sample: "Good morning. 10 new picks, 1 wildcard." then the top 2 picks with their first reason, chips "Open all 10" and "Pause". Reply parsing exists (English, Hinglish, basic German) but there is no sender. Every message has a stop: "Reply \"stop\" any time." Channel choices: WhatsApp, Email, App only. Do not send until the user opts in per channel.

## 7. Data cleanup rules (apply in the front end until the backend fixes them)

- **Company slug:** if the company has no spaces and is all lowercase, title-case it ("semgrep" becomes "Semgrep"). Do not guess beyond that.
- **EURES location codes** like `DE:DEA1C,DE712`: show the country name only ("Germany") and drop the codes. If country is unknown, show "Location not stated".
- **Mode:** `remote_global`, `remote_region`, `remote_unspecified` all show "Remote"; add the region where known ("Remote (BR)"), and "Remote, international" for global. `unknown` shows "Onsite (not stated)". Never say onsite silently.
- **Level:** show only when confidence is at least 0.6.
- **Employment type:** raw and messy (`Full Time`, `["fulltime"]`, `vacancy_type_effective`). Normalise to Full time, Part time, Contract, Temporary, Volunteer, Internship; show nothing when unknown.
- **Pay:** `pay` is [lo, hi] in the user's currency and period. Period was guessed from the amount, so label "approx." in tooltips and show the posted range raw on hover. Fixed FX is for floors, not payroll.
- **Posted age:** "Posted {n} days ago", "Posted today", "Posted 1 day ago". Use the card's `age_days`.
- **Visa:** `sponsors_visa` null means "Sponsorship not stated". Visa-blocked jobs are never shown to users who need a visa.
- **Scam cues, verified:** the user sees nothing today. Do not add badges or write "verified".

## 8. Data contracts (mock these until the backend is wired)

Card payload (from `web/engine.py`):
```json
{
  "uid": "85bbcd4f362697f28740e98b3b41a09d7fafe9d0",
  "rank": 3, "main": true, "explore": false,
  "title": "Product / IoT Security Engineer",
  "company": "Intangles",
  "location": "Pune, Pune, India",
  "mode": "onsite", "mode_label": "Onsite",
  "countries": ["IN"], "age_days": 3, "level": "mid",
  "pay": [1800000, 2000000], "pay_raw": "1800000.0–2000000.0 INR",
  "valid_through": null,
  "url": "https://intangles.keka.com/careers/...",
  "source": "employer_ats", "employment_type": "Full Time",
  "snippet": "...", "restricted": false,
  "reasons": ["Matches 2 of your 8 core skills (embedded systems, threat modeling)", "has 3 of 5 must-haves, missing iso 21434, tara", "mid role, at your level", "Pune (IN)"],
  "fit": {"retrieval": 0.71, "title_fit": 0.64, "exp_fit": 0.8, "lang_fit": 1, "city": 1, "arch_fit": 0.58, "loc": 1}
}
```
(Bars show fit values times 100. `score` is internal and unbounded. Never display it.)

Profile (session, in memory today): `stage` (year_1, year_3_4, new_grad, exp_0_2, exp_2_5, exp_5_10, exp_10_plus), `country`, `level` 0 to 6 (intern, entry, mid, senior, lead_staff, manager, director_plus), `skills` [[name, weight 0..1]], `target_text`, `remote_only`, `level_lo`, `level_hi`, `stretch`, `never_companies`, `exp_years`, `languages`, `countries_ok`, `open_to_relocate`, plus display-only `reads_as` (max 3) and `readiness` 0..1. Contact details, links, notice period and projects are not stored.

Proposed new objects (NOT BUILT, needs accounts):
```json
// application
{"user_id":"…","uid":"85bbcd4f…","company":"Intangles","title":"Product / IoT Security Engineer",
 "url":"…","source":"portal","status":"applied","applied_at":"2026-12-05","status_at":"2026-12-05",
 "resume_version":null,"note":""}
// apply_click event
{"user_id":"…","uid":"85bbcd4f…","ts":"2026-12-05T10:41:00+05:30","answer":"applied|not_yet|changed_mind|null"}
// public count (computed)
{"uid":"85bbcd4f…","dm_applied":31,"show":true,"threshold":20}
```

Six real sample jobs (Dec 7 snapshot) for fixtures: Semgrep Senior Technical Support Engineer (remote global, no pay), Delta Capita Senior AI Solution Architect (London hybrid, sponsors visa), Intangles Product / IoT Security Engineer (Pune onsite, ₹18L to ₹20L), HyPlus Senior Data Engineer (Germany onsite, location raw `DE:DEA1C,DE712`), Carreiras SoftExpert Especialista de ABM (Brazil remote, closes 2026-12-10), Zuper Solutions Architect (Seattle onsite, JD says no sponsorship, so a user who needs a visa never sees it). Reasons, fit and counts in fixtures are illustrative. Mark them so in any demo.

Sample profile for fixtures: hypothetical data engineer, 4.92 years, skills airflow .96, dbt .95, python .82, spark .75, snowflake .49 (plus the false positive "electronic health records" .49 to demo the X-ray).

## 9. Accessibility (build in, not after)

- Semantic landmarks: header with nav, main, aside for the notebook. One h1 per view.
- All controls keyboard operable. Mode cards and chips: space or enter toggles. Chat chips are a radio-like group. Focus ring never removed.
- Meet WCAG 2.2 AA contrast (checked in tokens). Never rely on color alone: status tags carry text; warning dots sit next to text.
- Targets at least 44px on touch.
- Kit images have aria-labels; decorative repeats use `aria-hidden`.
- Live regions: status text, toasts and loading messages use `role="status"`; errors use `role="alert"`.
- Reduced motion turns all animation off. Text must reflow at 200% zoom without horizontal scroll.
- Mode flags to consider later (OPTIONAL): larger text, high contrast, calm mode (no animation, no Kit), screen-reader-first card order.
- English only for now. Hindi and Hinglish lines in design files are placeholders for a native reviewer. No i18n yet; keep strings in one file so it can be added.

## 10. Copy and tone

Plain, specific, first person for Kit, numbers over adjectives, admits limits. Good: "Only 2 jobs with your filters have a title matching…", "Asks only what your resume can't say". Avoid: perfect match, dream job, guaranteed, hype, "verified jobs", implied success odds. Money is "converted approximately". Visa copy never implies a guarantee. No emoji in product copy.

## 11. Acceptance criteria

Global
- [ ] Light and dark both work from the same markup, switched by `data-theme`; no hard-coded colors outside tokens.
- [ ] Every text pair meets 4.5:1; every interactive element has a visible focus ring and works by keyboard.
- [ ] No overlapping text or clipped cards at 1440, 1024, 768 and 390px wide.
- [ ] No overall percentage match, no reply odds, no applicant totals, no "verified" anywhere.
- [ ] No "Internal source" tag, and no restricted-source rows.
- [ ] No string says resume is "never stored".

Per screen
- [ ] Welcome: Kit and sample card do not overlap; both links work.
- [ ] Setup: cannot continue with no mode; min above max shows the verbatim error; pay field accepts INR values; country is required.
- [ ] Resume: all five error cases show the verbatim copy; a parsed resume with fewer than 5 skills shows the alternate opener; "Skip ahead" works from the moment the resume is read.
- [ ] Chat: relocate question appears only when hybrid or onsite is picked; students see the stretch question; every question is answerable by chip or text; profile panel updates after each answer.
- [ ] Today: exactly 10 picks max, one per company, 10th is Wildcard with its sticker; banner appears under 5 role matches with the verbatim text; cards show at most 4 reasons; pay-not-listed jobs show the yellow tag.
- [ ] Detail: seven bars with numbers and the "not probabilities" line; Apply opens the employer URL in a new tab with `noopener`.
- [ ] Data cleanup (section 7) applied to slug company names and EURES codes in fixtures.
- [ ] States library: every row in 6.13 renders with its Kit expression and exact copy.
- [ ] Mobile: 390px layout has no horizontal scroll; Apply is full width and 44px tall.

OPTIONAL features (only when their flag is on)
- [ ] Tracking: returning to the tab after Apply shows the "Did you apply?" sheet once; "Yes" adds to the tracker and toasts; "Not yet" and "Changed my mind" close it without logging an application.
- [ ] Counts: hidden below threshold 20 (configurable); label always says "from Daily Match" and "Not total applicants"; never used for ranking.
- [ ] Heard back: tracker shows chips after 10 days and saves each answer.
- [ ] Pay lens: INR formats as lakh (₹18L) and crore; in-hand is approximate and hidden when pay is missing.
- [ ] Visa passport: unknown shows "Sponsorship not stated", not green.
- [ ] Funnel: only shows steps for which the engine returned a count.
- [ ] Tailor: every changed line has a source and needs explicit Accept.

## 12. Build order

1. Tokens and base CSS (`tokens.css`, theme toggle, fonts), Kit SVG component.
2. Components in section 4, with a gallery page that shows every state in both themes.
3. App shell: top bar, step nav, routing, status polling, theme persistence.
4. Setup, Resume, Chat with the profile panel, against mocked endpoints.
5. Today with job cards, banners, states, filters panel, "Show 20 more", Programs.
6. Job detail with the fit bars.
7. States library and all error copy.
8. Mobile layouts for steps 4 to 6.
9. Accessibility pass (keyboard, screen reader, zoom, reduced motion).
10. Flagged OPTIONAL features, in this order of value: Resume X-ray, "Why not more?" funnel, visa passport, truth-lock tailoring (these four build trust in the matching), then the tracking loop and counts (needs accounts), then pay lens, pace modes, digest, notebook, privacy page extras.
11. Replace mocks with the real API; remove the sample-data notes and the `Optional idea` tags.

## 13. Decisions still open (defaults chosen so you can build)

| # | Question | Default used here |
|---|---|---|
| 1 | Accounts and persistence | No login in v1; tracker and counts are OPTIONAL and gated on accounts |
| 2 | Picks per day | 10 plus Wildcard; Calm 3 and Sprint are OPTIONAL |
| 3 | Channel | Web first; digest OPTIONAL |
| 4 | Brand | Kit and Kitsune look adopted |
| 5 | Thin India feed | Show it honestly, "Pay not listed" is common |
| 6 | INR display | Lakh per year; in-hand OPTIONAL and approximate |
| 7 | Feedback UI | Save, Apply, "Not for me" with 6 reasons; backend exists |
| 8 | Applications | Tracker with statuses above; imports later |
| 9 | Marks | Missing-pay and closing-soon marks on; unknown level shows nothing |
| 10 | Visa | Passport OPTIONAL; matching does not use `visa_needed` yet |
| 11 | Count threshold | 20 (config) |
| 12 | Do-you-apply sheet | Once per click; "Not yet" does not log |

## 14. Caveats for whoever builds this

- Reasons, fit bars, pay math, counts, applications and persona-based claims in the prototype are illustrative. Jobs are real Dec 7 rows.
- The prototype uses a few lines of JavaScript for routing, theme and the apply sheet. Real behaviour is defined here, not in that script.
- Legal and privacy wording is a placeholder for a lawyer. Hindi lines are placeholders for a native reviewer.
- "Tracker", "tailor", "digest", "notifications", "accounts" and "import" have no backend. Build UI against mocks and stub.
- Dark muted text is #B4B4BC, slightly lighter than the #A1A1AA in the earlier PDFs, because the earlier value failed contrast on the panel fill.
