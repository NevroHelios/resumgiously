//! Rust port of ml/slices/onboard_user/parse.py + profile.py (years, stage, level) + ml/core/skill_matcher.py,
//! and the group skill-overlap scoring kernel. C ABI, batch calls, rayon threads.
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use rayon::prelude::*;
use regex::Regex;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;
use std::sync::LazyLock;

const TODAY_Y: f64 = 2026.0 + 11.0 / 12.0 + 7.0 / 365.0;
const MON: &str = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?";

fn re(s: &str) -> Regex { Regex::new(s).unwrap() }

static HEADS: LazyLock<Vec<(usize, Regex)>> = LazyLock::new(|| {
    [(0, r"education|academic"),
     (1, r"(technical )?skills|technologies|tech stack|competencies|tools"),
     (2, r"(work |professional )?experience|employment|work history|internships?|positions? of responsibility"),
     (3, r"projects?|selected work|portfolio"),
     (4, r"achievements?|awards?|honou?rs|publications?|research|open source|certifications?|extracurricular")]
        .iter().map(|(i, p)| (*i, re(&format!(r"(?i)^\s*({p})\s*:?\s*$")))).collect()
});
static POINT: LazyLock<String> = LazyLock::new(|| format!(r"(?:{MON}\s+)?(?:19|20)\d\d|present|current|now|ongoing|today"));
static DATE_RANGE: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"(?i)(?P<a>{p})\s*(?:–|—|-|to|until)\s*(?P<b>{p})", p = *POINT)));
static SINGLE: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"(?i)(?P<a>(?:{MON}\s+)?(?:19|20)\d\d)")));
static POINT_RE: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"^(?:({MON})\s+)?((?:19|20)\d\d)")));
static BULLET: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*(?:[-*•▪◦]|\d+\.)\s+"));
static HDR: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*([a-z_]+)\s*:\s*(.*)$"));
static CM1: LazyLock<Regex> = LazyLock::new(|| re(r"^(.*?)\s{2,}\((.*)\)\s*$"));
static CM2: LazyLock<Regex> = LazyLock::new(|| re(r"^(\S+)\s+\((.*)\)\s*$"));
static STUDENT_ROLE: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)secretary|council|club|society|volunteer|student|teaching assistant"));
static INTERN_ROLE: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bintern(ship)?\b|trainee|apprentic|\bapprenti|alternan|work[- ]study|werkstudent|praktikant|stagiaire|\bstagi"));
static PHD_ROLE: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bph\.?\s?d\b|doctoral|doktorand"));
static NOTE_YEARS: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs)"));
static TITLE_SPLIT: LazyLock<Regex> = LazyLock::new(|| re(r"[,|]"));
static TITLE_LEVEL: LazyLock<Vec<(i32, Regex)>> = LazyLock::new(|| {
    [(6, r"\b(director|vp|vice president|head of|chief|cto|ceo)\b"), (5, r"\bmanager\b"),
     (4, r"\b(lead|staff|principal|architect)\b"), (3, r"\bsenior|\bsr\.?\b"),
     (1, r"\b(junior|jr\.?|associate|analyst|graduate|entry)\b"), (0, r"\b(intern|trainee|apprentice)\b")]
        .iter().map(|(l, p)| (*l, re(&format!("(?i){p}")))).collect()
});
const STAGES: [&str; 4] = ["exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"];
const STAGE_LO: [f64; 4] = [0.0, 2.0, 5.0, 10.0];
const STAGE_LEVEL: [i32; 4] = [1, 2, 3, 4];

fn py_round(x: f64) -> i64 { x.round_ties_even() as i64 }

fn point(s: &str, is_end: bool) -> f64 {
    let s = s.trim().to_lowercase();
    if matches!(s.as_str(), "present" | "current" | "now" | "ongoing" | "today") { return TODAY_Y; }
    let c = match POINT_RE.captures(&s) { Some(c) => c, None => return f64::NAN };
    let year: f64 = c[2].chars().filter_map(|ch| ch.to_digit(10)).fold(0.0, |a, d| a * 10.0 + d as f64);
    if let Some(m) = c.get(1) {
        let k: String = m.as_str().chars().take(3).collect();
        let mi = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
            .iter().position(|x| *x == k).unwrap_or(0) as f64 + 1.0;
        return year + (mi - 1.0) / 12.0 + if is_end { 1.0 / 12.0 } else { 0.0 };
    }
    year + 0.5
}

fn parse_dates(line: &str) -> Option<(f64, f64)> {
    if let Some(c) = DATE_RANGE.captures(line) {
        let (a, b) = (point(&c["a"], false), point(&c["b"], true));
        return Some((a.min(b), a.max(b)));
    }
    SINGLE.captures(line).map(|c| { let a = point(&c["a"], false); (a, a) })
}

fn section_of(line: &str) -> Option<usize> {
    if line.chars().count() > 40 || BULLET.is_match(line) { return None; }
    HEADS.iter().find(|(_, r)| r.is_match(line)).map(|(i, _)| *i)
}

#[derive(Default)]
struct Resume { stage: Option<String>, note: String, edu: Vec<(Option<f64>, Option<f64>)>, exp: Vec<(String, Option<f64>, Option<f64>)> }

fn parse(text: &str) -> Resume {
    let t = text.replace("\r\n", "\n");
    let lines: Vec<&str> = t.split('\n').collect();
    let mut r = Resume::default();
    let mut start = lines.len();
    for (i, ln) in lines.iter().enumerate() {
        if ln.trim().is_empty() { start = i + 1; break; }
        match HDR.captures(ln) {
            None => { start = i; break; }
            Some(c) => {
                let key = c[1].to_string();
                let mut val = c[2].trim().to_string();
                if key == "stage" || key == "country" || key == "user_id" {
                    let cm = CM1.captures(&val).or_else(|| CM2.captures(&val));
                    if let Some(cm) = cm {
                        let (v, n) = (cm[1].trim().to_string(), cm[2].trim().to_string());
                        if key == "stage" { r.note = n; }
                        val = v;
                    }
                }
                if key == "stage" { r.stage = Some(val); }
            }
        }
    }
    let mut cur: Option<usize> = None;
    for ln in &lines[start.min(lines.len())..] {
        if ln.trim().is_empty() { continue; }
        if let Some(s) = section_of(ln) { cur = Some(s); continue; }
        let c = match cur { Some(c) => c, None => continue };
        if BULLET.is_match(ln) || c == 1 || c == 4 || c == 3 { continue; }
        let d = parse_dates(ln);
        let (a, b) = match d { Some((a, b)) => (Some(a), Some(b)), None => (None, None) };
        if c == 0 { r.edu.push((a, b)); } else { r.exp.push((ln.trim().to_string(), a, b)); }
    }
    r
}

fn exp_years(r: &Resume) -> Option<f64> {
    let spans: Vec<(i64, i64)> = r.edu.iter().filter_map(|(a, b)| match (a, b) {
        (Some(a), Some(b)) if b - a >= 0.5 => Some((py_round(a * 12.0), py_round(b * 12.0))), _ => None }).collect();
    let mut months: HashMap<i64, f64> = HashMap::new();
    for (h, s, e) in &r.exp {
        let (s, e) = match (s, e) { (Some(s), Some(e)) if e > s => (*s, *e), _ => continue };
        let mut w: f64 = if STUDENT_ROLE.is_match(h) { 0.25 } else if INTERN_ROLE.is_match(h) { 0.5 } else { 1.0 };
        if w == 1.0 && PHD_ROLE.is_match(h) { w = 0.5; }
        for m in py_round(s * 12.0)..py_round(e * 12.0) {
            let wm = if spans.iter().any(|(a, b)| *a <= m && m < *b) { w.min(0.5) } else { w };
            let v = months.entry(m).or_insert(0.0);
            if wm > *v { *v = wm; }
        }
    }
    if !months.is_empty() {
        let s: f64 = months.values().sum();
        return Some((s / 12.0 * 100.0).round() / 100.0);
    }
    NOTE_YEARS.captures(&r.note).and_then(|c| c[1].parse::<f64>().ok())
}

fn stage_of(r: &Resume, years: Option<f64>) -> usize {
    if let Some(s) = &r.stage {
        let s = match s.trim() { "year_1" | "year_3_4" | "new_grad" => "exp_0_2", x => x };
        if let Some(i) = STAGES.iter().position(|x| *x == s) { return i; }
    }
    let y = years.unwrap_or(0.0);
    (0..4).rev().find(|&i| y >= STAGE_LO[i]).unwrap_or(0)
}

fn title_part(h: &str) -> String {
    let parts: Vec<&str> = TITLE_SPLIT.split(h).map(|x| x.trim_matches(|c| c == ' ' || c == ',' || c == '|' || c == '-'))
        .filter(|x| !x.is_empty()).collect();
    if parts.len() > 1 { parts[1].to_string() } else if let Some(p) = parts.first() { p.to_string() } else { h.to_string() }
}

fn level_of(r: &Resume, st: usize, years: Option<f64>) -> i32 {
    let edu_end = r.edu.iter().filter_map(|(_, b)| *b).fold(f64::NAN, |m, b| if m.is_nan() || b > m { b } else { m });
    let left = if edu_end.is_nan() { 0.0 } else { (edu_end - TODAY_Y).max(0.0) };
    if left > 2.0 && st == 0 { return 0; }
    if left > 0.0 && st == 0 {
        let mut m = 0.0;
        for (h, s, e) in &r.exp {
            if let (Some(s), Some(e)) = (s, e) {
                let w = if STUDENT_ROLE.is_match(h) { 0.25 } else if INTERN_ROLE.is_match(h) { 0.5 } else { 1.0 };
                m += (e - s).max(0.0) * 12.0 * w;
            }
        }
        return if m >= 12.0 { 1 } else { 0 };
    }
    let mut latest: Option<&(String, Option<f64>, Option<f64>)> = None;
    for x in r.exp.iter().filter(|x| x.2.is_some()) {   // python max(): first of equal keys wins
        let better = match latest { None => true, Some(l) => {
            let (ke, ks) = (x.2.unwrap(), x.1.unwrap_or(f64::NEG_INFINITY));
            let (le, ls) = (l.2.unwrap(), l.1.unwrap_or(f64::NEG_INFINITY));
            ke > le || (ke == le && ks > ls) } };
        if better { latest = Some(x); }
    }
    if let Some(l) = latest {
        let t = title_part(&l.0);
        for (lv, rx) in TITLE_LEVEL.iter() {
            if rx.is_match(&t) {
                if *lv <= 0 { return STAGE_LEVEL[st]; }
                if *lv == 1 && STAGE_LEVEL[st] >= 3 { return STAGE_LEVEL[st]; }
                let mut lv = *lv;
                if let Some(y) = years {
                    let min_y = |l: i32| match l { 2 => 2.0, 3 => 3.0, 4 => 4.0, 5 => 2.0, 6 => 3.0, _ => 0.0 };
                    while lv > 1 && y < min_y(lv) { lv -= 1; }
                }
                return lv;
            }
        }
    }
    STAGE_LEVEL[st]
}

// ---------------- skills ----------------
pub struct Dict { ac: AhoCorasick, klen: Vec<u32>, ents: Vec<Vec<(i32, u8, Vec<char>)>>, ctx: Vec<(Vec<char>, i32)>, ctx_sk: Vec<bool> }

fn trans(c: char) -> char {
    match c {
        '\n' | '\r' | '\t' | '\x0b' | '\x0c' | '\u{a0}' | '\u{2009}' | '\u{202f}' | '\u{2007}' | '\u{200a}' => ' ',
        '\u{2019}' | '\u{2018}' => '\'', '\u{2010}' | '\u{2011}' => '-', _ => c }
}
fn is_word(c: char) -> bool { c.is_alphanumeric() || c == '_' }
fn ctx_guard(c: char) -> bool { is_word(c) || matches!(c, '&' | '+' | '#' | '\'' | '-') }

impl Dict {
    fn extract(&self, text: &str) -> Vec<i32> {
        let oc: Vec<char> = text.chars().collect();
        let mut nc: Vec<char> = Vec::with_capacity(oc.len());
        let mut norm = String::with_capacity(text.len());
        let mut nb2ci: Vec<u32> = Vec::with_capacity(text.len());
        for (ci, &c) in oc.iter().enumerate() {
            let mut lo = c.to_lowercase();
            let l = match (lo.next(), lo.next()) { (Some(a), None) => a, _ => c };
            let t = trans(l);
            nc.push(t);
            let mut b = [0u8; 4];
            let s = t.encode_utf8(&mut b);
            for _ in 0..s.len() { nb2ci.push(ci as u32); }
            norm.push_str(s);
        }
        let n = nc.len();
        let mut cands: Vec<(u32, i32, i32, u8)> = Vec::new();
        for m in self.ac.find_overlapping_iter(&norm) {
            let pid = m.pattern().as_usize();
            let e = nb2ci[m.end() - 1] as usize + 1;
            let len = self.klen[pid] as usize;
            if len > e { continue; }
            let s = e - len;
            if (s > 0 && is_word(nc[s - 1])) || (e < n && is_word(nc[e])) { continue; }
            for (sid, mode, raw) in &self.ents[pid] {
                if *mode == 0 || oc[s..e] == raw[..] { cands.push((s as u32, -(len as i32), *sid, *mode)); break; }
            }
        }
        let mut i = 0;
        while i < oc.len() {      // (?<![\w&+#'-])(Julia|Go|C|R)(?![\w&+#'-]), leftmost, longest alternative first
            if i == 0 || !ctx_guard(oc[i - 1]) {
                let mut hit = None;
                for (raw, sid) in &self.ctx {
                    let e = i + raw.len();
                    if e <= oc.len() && oc[i..e] == raw[..] && (e == oc.len() || !ctx_guard(oc[e])) { hit = Some((raw.len(), *sid)); break; }
                }
                if let Some((l, sid)) = hit { cands.push((i as u32, -(l as i32), sid, 2)); i += l; continue; }
            }
            i += 1;
        }
        if cands.is_empty() { return vec![]; }
        cands.sort();
        let mut out: Vec<(u32, i32, i32, u8)> = Vec::new();
        let mut last_end: i64 = -1;
        for c in cands {
            if c.0 as i64 >= last_end { last_end = c.0 as i64 - c.1 as i64; out.push(c); }
        }
        if out.iter().any(|h| h.3 == 2) {
            let mut anchors: Vec<u32> = out.iter().filter(|h| h.3 != 2 && self.ctx_sk[h.2 as usize]).map(|h| h.0).collect();
            anchors.sort();
            out.retain(|h| {
                if h.3 != 2 { return true; }
                let lo = h.0 as i64 - 80;
                let p = anchors.partition_point(|&a| (a as i64) < lo);
                p < anchors.len() && (anchors[p] as i64) <= h.0 as i64 + 80
            });
        }
        let mut ids: Vec<i32> = out.iter().map(|h| h.2).collect();
        ids.sort(); ids.dedup();
        ids
    }
}

#[no_mangle]
pub extern "C" fn fp_load_dict(path: *const c_char) -> *mut Dict {
    let p = unsafe { CStr::from_ptr(path) }.to_str().unwrap();
    let v: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(std::fs::File::open(p).unwrap())).unwrap();
    let keys: Vec<String> = v["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap().to_string()).collect();
    let ents = v["entries"].as_array().unwrap().iter().map(|es| es.as_array().unwrap().iter().map(|e| {
        (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as u8, e[2].as_str().unwrap().chars().collect())
    }).collect()).collect();
    let ctx = v["ctx"].as_array().unwrap().iter().map(|e| (e[0].as_str().unwrap().chars().collect(), e[1].as_i64().unwrap() as i32)).collect();
    let nsk = v["sids"].as_array().unwrap().len();
    let mut ctx_sk = vec![false; nsk];
    for s in v["ctx_skills"].as_array().unwrap() { ctx_sk[s.as_i64().unwrap() as usize] = true; }
    let klen = keys.iter().map(|k| k.chars().count() as u32).collect();
    let ac = AhoCorasickBuilder::new().match_kind(MatchKind::Standard).build(&keys).unwrap();
    Box::into_raw(Box::new(Dict { ac, klen, ents, ctx, ctx_sk }))
}

static POOLS: LazyLock<std::sync::Mutex<HashMap<usize, std::sync::Arc<rayon::ThreadPool>>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));
/// one pool per thread count, built once (a fresh pool per call costs ~1 ms, which would swamp a single request)
fn pool(threads: i32) -> std::sync::Arc<rayon::ThreadPool> {
    let n = threads.max(1) as usize;
    POOLS.lock().unwrap().entry(n).or_insert_with(||
        std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap())).clone()
}

/// mode bit 1: parse (years, stage, level); bit 2: skills. Skills beyond `cap` per resume are dropped (count kept).
#[no_mangle]
pub unsafe extern "C" fn fp_parse_batch(d: *const Dict, buf: *const u8, offs: *const i64, n: i64, threads: i32, mode: i32,
                                        cap: i32, out_years: *mut f32, out_stage: *mut i8, out_level: *mut i8,
                                        out_nsk: *mut i32, out_sk: *mut i32) {
    let n = n as usize; let cap = cap as usize;
    let offs = slice::from_raw_parts(offs, n + 1);
    let all = slice::from_raw_parts(buf, offs[n] as usize);
    let d = &*d;
    let res: Vec<(f32, i8, i8, Vec<i32>)> = pool(threads).install(|| (0..n).into_par_iter().map(|i| {
        let t = std::str::from_utf8_unchecked(&all[offs[i] as usize..offs[i + 1] as usize]);
        let (mut y, mut st, mut lv) = (f32::NAN, -1i8, -1i8);
        if mode & 1 != 0 {
            let r = parse(t);
            let yy = exp_years(&r);
            let s = stage_of(&r, yy);
            y = yy.map(|v| v as f32).unwrap_or(f32::NAN); st = s as i8; lv = level_of(&r, s, yy) as i8;
        }
        let sk = if mode & 2 != 0 { d.extract(t) } else { vec![] };
        (y, st, lv, sk)
    }).collect());
    let (oy, os, ol, on, ok) = (slice::from_raw_parts_mut(out_years, n), slice::from_raw_parts_mut(out_stage, n),
        slice::from_raw_parts_mut(out_level, n), slice::from_raw_parts_mut(out_nsk, n), slice::from_raw_parts_mut(out_sk, n * cap));
    for (i, (y, s, l, sk)) in res.into_iter().enumerate() {
        oy[i] = y; os[i] = s; ol[i] = l; on[i] = sk.len() as i32;
        for (j, v) in sk.iter().take(cap).enumerate() { ok[i * cap + j] = *v; }
    }
}

// ---------------- scoring kernel ----------------
#[derive(PartialEq)]
struct Item(f32, i32);
impl Eq for Item {}
impl PartialOrd for Item { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Item {   // min-heap by score: reversed
    fn cmp(&self, o: &Self) -> Ordering { o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal).then(self.1.cmp(&o.1)) }
}

/// Per group g: jobs in layout ranges [sl[4g], sl[4g+1]) and [sl[4g+2], sl[4g+3]); members gmem[gptr[g]..gptr[g+1]].
/// Group filter: age <= 30, exp_min <= max(member years) + 1, level unknown or within [min lv - 1, max lv + 1].
/// score = ws * shared / sqrt(max(job skills, 1)) + wp * pay / pay_ref (NaN -> 0) + wf * exp(-age / 14)
///         - wl * |job level - user level| (known job levels); -inf (dropped) when exp_min > user years + 1.
/// Output: top k layout indices per member slot (gmem order), best first, -1 padded.
#[no_mangle]
pub unsafe extern "C" fn fp_score(n_groups: i64, sl: *const i64, gptr: *const i64, gmem: *const i32,
                                  jptr: *const i64, jidx: *const i32, jage: *const i16, jexp: *const f32, jlvl: *const i8,
                                  jpay: *const f32, jnnz: *const f32, n_jobs: i64,
                                  uptr: *const i64, uidx: *const i32, ulvl: *const i8, uyrs: *const f32, n_users: i64,
                                  n_skills: i64, w: *const f32, k: i32, threads: i32, out_idx: *mut i32, out_sc: *mut f32,
                                  stats: *mut i64, jbonus: *const f32) {
    let st = stats as usize;
    let jb = jbonus as usize;   // optional per-job additive term (role-bucket weight, city, title cues); null = none
    let g_n = n_groups as usize; let k = k as usize;
    let sl = slice::from_raw_parts(sl, 4 * g_n); let gptr = slice::from_raw_parts(gptr, g_n + 1);
    let n_slots = gptr[g_n] as usize;
    let gmem = slice::from_raw_parts(gmem, n_slots);
    let nj = n_jobs as usize;
    let jptr = slice::from_raw_parts(jptr, nj + 1); let jidx = slice::from_raw_parts(jidx, jptr[nj] as usize);
    let (jage, jexp, jlvl, jpay, jnnz) = (slice::from_raw_parts(jage, nj), slice::from_raw_parts(jexp, nj),
        slice::from_raw_parts(jlvl, nj), slice::from_raw_parts(jpay, nj), slice::from_raw_parts(jnnz, nj));
    let nu = n_users as usize;
    let uptr = slice::from_raw_parts(uptr, nu + 1); let uidx = slice::from_raw_parts(uidx, uptr[nu] as usize);
    let (ulvl, uyrs) = (slice::from_raw_parts(ulvl, nu), slice::from_raw_parts(uyrs, nu));
    let w = slice::from_raw_parts(w, 5); let (ws, wp, wf, wl, pay_ref) = (w[0], w[1], w[2], w[3], w[4]);
    let oi = out_idx as usize; let os = out_sc as usize;
    let nsk = n_skills as usize;
    pool(threads).install(|| (0..g_n).into_par_iter().for_each_init(
        || (vec![-1i32; nsk], Vec::<i32>::new(), Vec::<u32>::new()),
        |(head, nxt, cnt), g| {
            let t0 = std::time::Instant::now();
            let (mut n_scan, mut n_pass, mut n_pair) = (0i64, 0i64, 0i64);
            let mem = &gmem[gptr[g] as usize..gptr[g + 1] as usize];
            let m = mem.len();
            if m == 0 { return; }
            // skill -> linked list of members holding it
            nxt.clear(); let mut touched = Vec::new();
            let mut pairs: Vec<(i32, u32)> = Vec::new();
            for (mi, &u) in mem.iter().enumerate() {
                for &s in &uidx[uptr[u as usize] as usize..uptr[u as usize + 1] as usize] { pairs.push((s, mi as u32)); }
            }
            let mut pm: Vec<u32> = Vec::with_capacity(pairs.len());
            for (s, mi) in &pairs {
                let s = *s as usize;
                if head[s] < 0 { touched.push(s); }
                nxt.push(head[s]); pm.push(*mi); head[s] = (pm.len() - 1) as i32;
            }
            cnt.clear(); cnt.resize(m, 0);
            let (mut lo, mut hi, mut ymax) = (i32::MAX, i32::MIN, f32::MIN);
            for &u in mem { let u = u as usize; lo = lo.min(ulvl[u] as i32); hi = hi.max(ulvl[u] as i32); ymax = ymax.max(uyrs[u]); }
            let mut heaps: Vec<BinaryHeap<Item>> = (0..m).map(|_| BinaryHeap::with_capacity(k + 1)).collect();
            for r in 0..2 {
                let (a, b) = (sl[4 * g + 2 * r] as usize, sl[4 * g + 2 * r + 1] as usize);
                n_scan += (b - a) as i64;
                for j in a..b {
                    let jl = jlvl[j] as i32;
                    if jage[j] > 30 || !(jexp[j] <= ymax + 1.0) || !(jl < 0 || (jl >= lo - 1 && jl <= hi + 1)) { continue; }
                    n_pass += 1; n_pair += m as i64;
                    let js = &jidx[jptr[j] as usize..jptr[j + 1] as usize];
                    for &s in js { let mut p = head[s as usize]; while p >= 0 { cnt[pm[p as usize] as usize] += 1; p = nxt[p as usize]; } }
                    let pay = jpay[j] / pay_ref; let pay = if pay.is_nan() { 0.0 } else { pay.min(1.5) };
                    let mut base = wp * pay + wf * (-(jage[j] as f32) / 14.0).exp();
                    if jb != 0 { base += *(jb as *const f32).add(j); }
                    let inv = 1.0 / (jnnz[j].max(1.0)).sqrt();
                    for (mi, &u) in mem.iter().enumerate() {
                        let u = u as usize;
                        let c = cnt[mi]; cnt[mi] = 0;
                        if !(jexp[j] <= uyrs[u] + 1.0) { continue; }
                        let lp = if jl >= 0 { wl * (jl - ulvl[u] as i32).abs() as f32 } else { 0.0 };
                        let s = ws * c as f32 * inv + base - lp;
                        let h = &mut heaps[mi];
                        if h.len() < k { h.push(Item(s, j as i32)); }
                        else if s > h.peek().unwrap().0 { h.pop(); h.push(Item(s, j as i32)); }
                    }
                }
            }
            for s in touched { head[s] = -1; }
            if st != 0 {
                let p = (st as *mut i64).add(6 * g);
                *p = n_scan; *p.add(1) = n_pass; *p.add(2) = n_pair; *p.add(4) = rayon::current_thread_index().unwrap_or(0) as i64;
                *p.add(5) = m as i64;
                *p.add(3) = t0.elapsed().as_nanos() as i64;     // includes writing the top-k below? no: set again after
            }
            for (mi, h) in heaps.into_iter().enumerate() {
                let slot = gptr[g] as usize + mi;
                let v = h.into_sorted_vec();   // ascending by Ord = descending score
                let pi = (oi as *mut i32).add(slot * k); let ps = (os as *mut f32).add(slot * k);
                for t in 0..k {
                    if t < v.len() { *pi.add(t) = v[t].1; *ps.add(t) = v[t].0; } else { *pi.add(t) = -1; *ps.add(t) = f32::NEG_INFINITY; }
                }
            }
            if st != 0 { *(st as *mut i64).add(6 * g + 3) = t0.elapsed().as_nanos() as i64; }
        }));
}
