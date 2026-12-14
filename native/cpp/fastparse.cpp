// C++ (MSVC) port of the same pieces as the Rust crate: resume parse (years, stage, level), skill extraction
// (hand-written Aho-Corasick over code points), and the group scoring kernel. std::wregex for the line rules.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <queue>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <cwctype>

#define API extern "C" __declspec(dllexport)
using std::wstring; using std::vector; using std::wregex;

static const double TODAY_Y = 2026.0 + 11.0 / 12.0 + 7.0 / 365.0;

static wstring to_w(const char* s, int n) {
    int m = MultiByteToWideChar(CP_UTF8, 0, s, n, nullptr, 0);
    wstring w(m, 0); MultiByteToWideChar(CP_UTF8, 0, s, n, w.data(), m); return w;
}
static std::u32string to_u32(const char* s, size_t n) {
    std::u32string o; o.reserve(n);
    for (size_t i = 0; i < n;) {
        unsigned char c = s[i]; char32_t cp; int l;
        if (c < 0x80) { cp = c; l = 1; } else if ((c >> 5) == 6) { cp = c & 0x1f; l = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0f; l = 3; } else { cp = c & 0x07; l = 4; }
        for (int k = 1; k < l && i + k < n; k++) cp = (cp << 6) | (s[i + k] & 0x3f);
        o.push_back(cp); i += l;
    }
    return o;
}

static const wstring MON = L"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\\.?";
static const wstring POINT_P = L"(?:" + MON + L"\\s+)?(?:19|20)\\d\\d|present|current|now|ongoing|today";
static const auto IC = std::regex_constants::ECMAScript | std::regex_constants::icase;
static const auto CS = std::regex_constants::ECMAScript;
static vector<wregex> HEADS = {
    wregex(L"^\\s*(education|academic)\\s*:?\\s*$", IC),
    wregex(L"^\\s*((technical )?skills|technologies|tech stack|competencies|tools)\\s*:?\\s*$", IC),
    wregex(L"^\\s*((work |professional )?experience|employment|work history|internships?|positions? of responsibility)\\s*:?\\s*$", IC),
    wregex(L"^\\s*(projects?|selected work|portfolio)\\s*:?\\s*$", IC),
    wregex(L"^\\s*(achievements?|awards?|honou?rs|publications?|research|open source|certifications?|extracurricular)\\s*:?\\s*$", IC)};
static wregex DATE_RANGE(L"(" + POINT_P + L")\\s*(?:–|—|-|to|until)\\s*(" + POINT_P + L")", IC);
static wregex SINGLE(L"((?:" + MON + L"\\s+)?(?:19|20)\\d\\d)", IC);
static wregex POINT_RE(L"^(?:(" + MON + L")\\s+)?((?:19|20)\\d\\d)", CS);
static wregex BULLET(L"^\\s*(?:[-*•▪◦]|\\d+\\.)\\s+", CS);
static wregex HDR(L"^\\s*([a-z_]+)\\s*:\\s*(.*)$", CS);
static wregex CM1(L"^(.*?)\\s{2,}\\((.*)\\)\\s*$", CS), CM2(L"^(\\S+)\\s+\\((.*)\\)\\s*$", CS);
static wregex STUDENT_ROLE(L"secretary|council|club|society|volunteer|student|teaching assistant", IC);
static wregex INTERN_ROLE(L"\\bintern(ship)?\\b|trainee|apprentic|\\bapprenti|alternan|work[- ]study|werkstudent|praktikant|stagiaire|\\bstagi", IC);
static wregex PHD_ROLE(L"\\bph\\.?\\s?d\\b|doctoral|doktorand", IC);
static wregex NOTE_YEARS(L"(\\d+(?:\\.\\d+)?)\\+?\\s*(?:years?|yrs)", IC);
static vector<std::pair<int, wregex>> TITLE_LEVEL = {
    {6, wregex(L"\\b(director|vp|vice president|head of|chief|cto|ceo)\\b", IC)}, {5, wregex(L"\\bmanager\\b", IC)},
    {4, wregex(L"\\b(lead|staff|principal|architect)\\b", IC)}, {3, wregex(L"\\bsenior|\\bsr\\.?\\b", IC)},
    {1, wregex(L"\\b(junior|jr\\.?|associate|analyst|graduate|entry)\\b", IC)}, {0, wregex(L"\\b(intern|trainee|apprentice)\\b", IC)}};
static const char* STAGES[4] = {"exp_0_2", "exp_2_5", "exp_5_10", "exp_10_plus"};
static const double STAGE_LO[4] = {0, 2, 5, 10};
static const int STAGE_LEVEL[4] = {1, 2, 3, 4};

static wstring trim(const wstring& s) {
    size_t a = 0, b = s.size();
    while (a < b && iswspace(s[a])) a++;
    while (b > a && iswspace(s[b - 1])) b--;
    return s.substr(a, b - a);
}
static wstring lower(wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); return s; }
static long long py_round(double x) { return (long long)std::nearbyint(x); }

static double point(const wstring& s0, bool is_end) {
    wstring s = lower(trim(s0));
    if (s == L"present" || s == L"current" || s == L"now" || s == L"ongoing" || s == L"today") return TODAY_Y;
    std::wsmatch m;
    if (!std::regex_search(s, m, POINT_RE)) return NAN;
    double year = 0; for (wchar_t c : m[2].str()) if (c >= L'0' && c <= L'9') year = year * 10 + (c - L'0');
    if (m[1].matched) {
        static const wchar_t* MS[12] = {L"jan", L"feb", L"mar", L"apr", L"may", L"jun", L"jul", L"aug", L"sep", L"oct", L"nov", L"dec"};
        wstring k = m[1].str().substr(0, 3); int mi = 1;
        for (int i = 0; i < 12; i++) if (k == MS[i]) mi = i + 1;
        return year + (mi - 1) / 12.0 + (is_end ? 1.0 / 12.0 : 0.0);
    }
    return year + 0.5;
}
static bool parse_dates(const wstring& ln, double& a, double& b) {
    std::wsmatch m;
    if (std::regex_search(ln, m, DATE_RANGE)) {
        double x = point(m[1].str(), false), y = point(m[2].str(), true); a = std::min(x, y); b = std::max(x, y); return true;
    }
    if (std::regex_search(ln, m, SINGLE)) { a = b = point(m[1].str(), false); return true; }
    return false;
}
struct Ent { wstring h; bool has; double s, e; };
struct Resume { bool has_stage = false; wstring stage, note; vector<Ent> edu, exp; };

static int section_of(const wstring& ln) {
    if (ln.size() > 40 || std::regex_search(ln, BULLET)) return -1;   // UTF-16 length: same as chars for BMP text
    for (int i = 0; i < 5; i++) if (std::regex_search(ln, HEADS[i])) return i;
    return -1;
}

static Resume parse(const wstring& text) {
    vector<wstring> lines; size_t p = 0;
    wstring t; t.reserve(text.size());
    for (size_t i = 0; i < text.size(); i++) { if (text[i] == L'\r' && i + 1 < text.size() && text[i + 1] == L'\n') continue; t.push_back(text[i]); }
    while (true) { size_t q = t.find(L'\n', p); lines.push_back(t.substr(p, q == wstring::npos ? wstring::npos : q - p)); if (q == wstring::npos) break; p = q + 1; }
    Resume r; size_t start = lines.size();
    for (size_t i = 0; i < lines.size(); i++) {
        if (trim(lines[i]).empty()) { start = i + 1; break; }
        std::wsmatch m;
        if (!std::regex_search(lines[i], m, HDR)) { start = i; break; }
        wstring key = m[1].str(), val = trim(m[2].str());
        if (key == L"stage" || key == L"country" || key == L"user_id") {
            std::wsmatch c;
            if (std::regex_search(val, c, CM1) || std::regex_search(val, c, CM2)) {
                wstring v = trim(c[1].str()), n = trim(c[2].str());
                if (key == L"stage") r.note = n;
                val = v;
            }
        }
        if (key == L"stage") { r.stage = val; r.has_stage = true; }
    }
    int cur = -1;
    for (size_t i = start; i < lines.size(); i++) {
        const wstring& ln = lines[i];
        if (trim(ln).empty()) continue;
        int s = section_of(ln);
        if (s >= 0) { cur = s; continue; }
        if (cur < 0 || cur == 1 || cur == 3 || cur == 4) continue;
        if (std::regex_search(ln, BULLET)) continue;
        Ent e{trim(ln), false, 0, 0};
        e.has = parse_dates(ln, e.s, e.e);
        (cur == 0 ? r.edu : r.exp).push_back(e);
    }
    return r;
}
static double kind_w(const wstring& h) {
    return std::regex_search(h, STUDENT_ROLE) ? 0.25 : std::regex_search(h, INTERN_ROLE) ? 0.5 : 1.0;
}
static bool exp_years(const Resume& r, double& out) {
    vector<std::pair<long long, long long>> spans;
    for (auto& e : r.edu) if (e.has && e.e - e.s >= 0.5) spans.push_back({py_round(e.s * 12), py_round(e.e * 12)});
    std::unordered_map<long long, double> months;
    for (auto& e : r.exp) {
        if (!e.has || !(e.e > e.s)) continue;
        double w = kind_w(e.h);
        if (w == 1.0 && std::regex_search(e.h, PHD_ROLE)) w = 0.5;
        for (long long m = py_round(e.s * 12); m < py_round(e.e * 12); m++) {
            double wm = w;
            for (auto& sp : spans) if (sp.first <= m && m < sp.second) { wm = std::min(w, 0.5); break; }
            auto it = months.find(m);
            if (it == months.end()) months[m] = wm; else if (wm > it->second) it->second = wm;
        }
    }
    if (!months.empty()) { double s = 0; for (auto& kv : months) s += kv.second; out = std::round(s / 12 * 100) / 100; return true; }
    std::wsmatch m;
    if (std::regex_search(r.note, m, NOTE_YEARS)) { out = _wtof(m[1].str().c_str()); return true; }
    return false;
}
static int stage_of(const Resume& r, bool has_y, double y) {
    if (r.has_stage) {
        std::string s; for (wchar_t c : trim(r.stage)) s.push_back((char)c);
        if (s == "year_1" || s == "year_3_4" || s == "new_grad") s = "exp_0_2";
        for (int i = 0; i < 4; i++) if (s == STAGES[i]) return i;
    }
    double v = has_y ? y : 0.0;
    for (int i = 3; i >= 0; i--) if (v >= STAGE_LO[i]) return i;
    return 0;
}
static wstring title_part(const wstring& h) {
    vector<wstring> parts; wstring cur;
    auto flush = [&]() {
        size_t a = 0, b = cur.size();
        auto strip = [](wchar_t c) { return c == L' ' || c == L',' || c == L'|' || c == L'-'; };
        while (a < b && strip(cur[a])) a++;
        while (b > a && strip(cur[b - 1])) b--;
        if (b > a) parts.push_back(cur.substr(a, b - a));
        cur.clear();
    };
    for (wchar_t c : h) { if (c == L',' || c == L'|') flush(); else cur.push_back(c); }
    flush();
    return parts.size() > 1 ? parts[1] : parts.size() ? parts[0] : h;
}
static int level_of(const Resume& r, int st, bool has_y, double y) {
    double ee = NAN; for (auto& e : r.edu) if (e.has && (std::isnan(ee) || e.e > ee)) ee = e.e;
    double left = std::isnan(ee) ? 0.0 : std::max(0.0, ee - TODAY_Y);
    if (left > 2.0 && st == 0) return 0;
    if (left > 0 && st == 0) {
        double m = 0; for (auto& e : r.exp) if (e.has) m += std::max(0.0, e.e - e.s) * 12 * kind_w(e.h);
        return m >= 12 ? 1 : 0;
    }
    const Ent* L = nullptr;
    for (auto& e : r.exp) if (e.has && (!L || e.e > L->e || (e.e == L->e && e.s > L->s))) L = &e;
    if (L) {
        wstring t = title_part(L->h);
        for (auto& [lv0, rx] : TITLE_LEVEL) {
            if (std::regex_search(t, rx)) {
                if (lv0 <= 0) return STAGE_LEVEL[st];
                if (lv0 == 1 && STAGE_LEVEL[st] >= 3) return STAGE_LEVEL[st];
                int lv = lv0;
                if (has_y) {
                    auto mn = [](int l) { return l == 2 ? 2.0 : l == 3 ? 3.0 : l == 4 ? 4.0 : l == 5 ? 2.0 : l == 6 ? 3.0 : 0.0; };
                    while (lv > 1 && y < mn(lv)) lv--;
                }
                return lv;
            }
        }
    }
    return STAGE_LEVEL[st];
}

// ---------------- Aho-Corasick over code points ----------------
struct AC {
    vector<uint32_t> fail, out, dict;   // out: pattern id + 1 (0 none); dict: nearest terminal via fail links
    vector<vector<std::pair<char32_t, uint32_t>>> kids;
    vector<uint64_t> hk; vector<uint32_t> hv; uint64_t mask = 0; int shift = 0;
    uint32_t get(uint32_t node, char32_t c) const {
        uint64_t key = ((uint64_t)node << 21) | c, h = (key * 0x9E3779B97F4A7C15ull) >> shift;
        while (hk[h] != ~0ull) { if (hk[h] == key) return hv[h]; h = (h + 1) & mask; }
        return 0;
    }
    void put(uint32_t node, char32_t c, uint32_t v) {
        uint64_t key = ((uint64_t)node << 21) | c, h = (key * 0x9E3779B97F4A7C15ull) >> shift;
        while (hk[h] != ~0ull) h = (h + 1) & mask;
        hk[h] = key; hv[h] = v;
    }
    void build(const vector<std::u32string>& keys) {
        kids.emplace_back(); out.push_back(0);
        size_t total = 1; for (auto& k : keys) total += k.size();
        size_t cap = 1; while (cap < total * 2) cap <<= 1;
        mask = cap - 1; shift = 64 - (int)std::log2((double)cap); hk.assign(cap, ~0ull); hv.assign(cap, 0);
        for (uint32_t pid = 0; pid < keys.size(); pid++) {
            uint32_t n = 0;
            for (char32_t c : keys[pid]) {
                uint32_t x = get(n, c);
                if (!x) { x = (uint32_t)kids.size(); kids.emplace_back(); out.push_back(0); put(n, c, x); kids[n].push_back({c, x}); }
                n = x;
            }
            out[n] = pid + 1;
        }
        fail.assign(kids.size(), 0); dict.assign(kids.size(), 0);
        std::queue<uint32_t> q;
        for (auto& [c, x] : kids[0]) q.push(x);
        while (!q.empty()) {
            uint32_t n = q.front(); q.pop();
            for (auto& [c, x] : kids[n]) {
                uint32_t f = fail[n];
                while (f && !get(f, c)) f = fail[f];
                uint32_t g = get(f, c);
                fail[x] = (g && g != x) ? g : 0;
                dict[x] = out[fail[x]] ? fail[x] : dict[fail[x]];
                q.push(x);
            }
        }
        kids.clear(); kids.shrink_to_fit();
    }
};
struct Dict { AC ac; vector<uint32_t> klen; vector<vector<std::tuple<int, int, std::u32string>>> ents;
              vector<std::pair<std::u32string, int>> ctx; vector<bool> ctx_sk; };

static char32_t trans(char32_t c) {
    switch (c) { case U'\n': case U'\r': case U'\t': case 0x0b: case 0x0c: case 0xa0: case 0x2009: case 0x202f: case 0x2007: case 0x200a: return U' ';
                 case 0x2019: case 0x2018: return U'\''; case 0x2010: case 0x2011: return U'-'; default: return c; }
}
static vector<char32_t> LOWER(65536); static vector<unsigned char> ALNUM(65536);
static char32_t low1(char32_t c) { return c < 0x10000 ? LOWER[c] : c; }
static bool is_word(char32_t c) { return c == U'_' || (c < 0x10000 && ALNUM[c]); }
static bool ctx_guard(char32_t c) { return is_word(c) || c == U'&' || c == U'+' || c == U'#' || c == U'\'' || c == U'-'; }

static vector<int> extract(const Dict& d, const std::u32string& oc) {
    std::u32string nc(oc.size(), 0);
    for (size_t i = 0; i < oc.size(); i++) nc[i] = trans(low1(oc[i]));
    size_t n = nc.size();
    struct C { uint32_t s; int nl; int sid; int mode; bool operator<(const C& o) const { return std::tie(s, nl, sid, mode) < std::tie(o.s, o.nl, o.sid, o.mode); } };
    vector<C> cands;
    uint32_t node = 0;
    for (size_t i = 0; i < n; i++) {
        char32_t c = nc[i];
        uint32_t x;
        while (node && !(x = d.ac.get(node, c))) node = d.ac.fail[node];
        node = d.ac.get(node, c);
        for (uint32_t t = d.ac.out[node] ? node : d.ac.dict[node]; t; t = d.ac.dict[t]) {
            uint32_t pid = d.ac.out[t] - 1;
            size_t e = i + 1, len = d.klen[pid], s = e - len;
            if ((s > 0 && is_word(nc[s - 1])) || (e < n && is_word(nc[e]))) continue;
            for (auto& [sid, mode, raw] : d.ents[pid])
                if (mode == 0 || oc.compare(s, len, raw) == 0) { cands.push_back({(uint32_t)s, -(int)len, sid, mode}); break; }
        }
    }
    for (size_t i = 0; i < oc.size();) {
        if (i == 0 || !ctx_guard(oc[i - 1])) {
            bool hit = false;
            for (auto& [raw, sid] : d.ctx) {
                size_t e = i + raw.size();
                if (e <= oc.size() && oc.compare(i, raw.size(), raw) == 0 && (e == oc.size() || !ctx_guard(oc[e]))) {
                    cands.push_back({(uint32_t)i, -(int)raw.size(), sid, 2}); i += raw.size(); hit = true; break;
                }
            }
            if (hit) continue;
        }
        i++;
    }
    if (cands.empty()) return {};
    std::sort(cands.begin(), cands.end());
    vector<C> o; long long last = -1;
    for (auto& c : cands) if ((long long)c.s >= last) { last = (long long)c.s - c.nl; o.push_back(c); }
    bool anyctx = false; for (auto& h : o) if (h.mode == 2) anyctx = true;
    vector<int> ids;
    if (anyctx) {
        vector<uint32_t> an; for (auto& h : o) if (h.mode != 2 && d.ctx_sk[h.sid]) an.push_back(h.s);
        std::sort(an.begin(), an.end());
        for (auto& h : o) {
            if (h.mode == 2) {
                auto it = std::lower_bound(an.begin(), an.end(), (long long)h.s - 80, [](uint32_t a, long long v) { return (long long)a < v; });
                if (it == an.end() || (long long)*it > (long long)h.s + 80) continue;
            }
            ids.push_back(h.sid);
        }
    } else for (auto& h : o) ids.push_back(h.sid);
    std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

// minimal JSON reader for the exported dictionary (arrays, strings, ints only)
struct J { const char* p; const char* e;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',' || *p == ':')) p++; }
    std::string str() { ws(); p++; std::string s; while (*p != '"') { if (*p == '\\') { p++; char c = *p++;
            if (c == 'n') s += '\n'; else if (c == 't') s += '\t'; else if (c == 'r') s += '\r'; else if (c == 'b') s += '\b'; else if (c == 'f') s += '\f';
            else if (c == 'u') { unsigned v = std::stoul(std::string(p, 4), nullptr, 16); p += 4;
                if (v >= 0xD800 && v < 0xDC00 && p[0] == '\\' && p[1] == 'u') { unsigned lo = std::stoul(std::string(p + 2, 4), nullptr, 16); p += 6; v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00); }
                char32_t cp = v; char b[4]; int l;
                if (cp < 0x80) { b[0] = (char)cp; l = 1; } else if (cp < 0x800) { b[0] = (char)(0xC0 | cp >> 6); b[1] = (char)(0x80 | (cp & 63)); l = 2; }
                else if (cp < 0x10000) { b[0] = (char)(0xE0 | cp >> 12); b[1] = (char)(0x80 | ((cp >> 6) & 63)); b[2] = (char)(0x80 | (cp & 63)); l = 3; }
                else { b[0] = (char)(0xF0 | cp >> 18); b[1] = (char)(0x80 | ((cp >> 12) & 63)); b[2] = (char)(0x80 | ((cp >> 6) & 63)); b[3] = (char)(0x80 | (cp & 63)); l = 4; }
                s.append(b, l); }
            else s += c; } else s += *p++; } p++; return s; }
    long long num() { ws(); char* q; long long v = strtoll(p, &q, 10); p = q; return v; }
    bool open() { ws(); if (*p == '[') { p++; return true; } return false; }
    bool close() { ws(); if (*p == ']') { p++; return true; } return false; }
    void key(const char* k) { std::string kk = std::string("\"") + k + "\""; p = strstr(p, kk.c_str()) + kk.size(); }
};

API void* cp_load_dict(const char* path) {
    std::ifstream f(path, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); std::string s = ss.str();
    auto* d = new Dict(); J j{s.data(), s.data() + s.size()};
    j.key("sids"); j.open(); int nsk = 0; while (!j.close()) { j.str(); nsk++; }
    j.key("keys"); j.open(); vector<std::u32string> keys;
    while (!j.close()) { std::string k = j.str(); keys.push_back(to_u32(k.data(), k.size())); }
    j.key("entries"); j.open();
    while (!j.close()) { j.open(); vector<std::tuple<int, int, std::u32string>> es;
        while (!j.close()) { j.open(); int sid = (int)j.num(); int md = (int)j.num(); std::string raw = j.str(); j.close();
            es.push_back({sid, md, to_u32(raw.data(), raw.size())}); }
        d->ents.push_back(es); }
    j.key("ctx"); j.open();
    while (!j.close()) { j.open(); std::string raw = j.str(); int sid = (int)j.num(); j.close(); d->ctx.push_back({to_u32(raw.data(), raw.size()), sid}); }
    d->ctx_sk.assign(nsk, false);
    j.key("ctx_skills"); j.open(); while (!j.close()) d->ctx_sk[j.num()] = true;
    j.key("lower"); j.open(); for (int i = 0; !j.close(); i++) LOWER[i] = (char32_t)j.num();
    j.key("alnum"); j.open(); for (int i = 0; !j.close(); i++) ALNUM[i] = (unsigned char)j.num();
    for (auto& k : keys) d->klen.push_back((uint32_t)k.size());
    d->ac.build(keys);
    return d;
}

template <class F> static void par_for(long long n, int threads, F f) {
    std::atomic<long long> next(0); vector<std::thread> ts;
    for (int t = 0; t < std::max(1, threads); t++) ts.emplace_back([&]() {
        for (long long i; (i = next.fetch_add(16)) < n;) for (long long k = i; k < std::min(n, i + 16); k++) f(k); });
    for (auto& t : ts) t.join();
}

API void cp_parse_batch(void* dp, const char* buf, const long long* offs, long long n, int threads, int mode, int cap,
                        float* oy, signed char* os, signed char* ol, int* on, int* ok) {
    const Dict& d = *(Dict*)dp;
    par_for(n, threads, [&](long long i) {
        const char* s = buf + offs[i]; int len = (int)(offs[i + 1] - offs[i]);
        oy[i] = NAN; os[i] = -1; ol[i] = -1;
        if (mode & 1) {
            Resume r = parse(to_w(s, len)); double y = 0; bool hy = exp_years(r, y);
            int st = stage_of(r, hy, y);
            oy[i] = hy ? (float)y : NAN; os[i] = (signed char)st; ol[i] = (signed char)level_of(r, st, hy, y);
        }
        on[i] = 0;
        if (mode & 2) {
            auto ids = extract(d, to_u32(s, len)); on[i] = (int)ids.size();
            for (int j = 0; j < (int)ids.size() && j < cap; j++) ok[i * cap + j] = ids[j];
        }
    });
}

API void cp_score(long long n_groups, const long long* sl, const long long* gptr, const int* gmem,
                  const long long* jptr, const int* jidx, const short* jage, const float* jexp, const signed char* jlvl,
                  const float* jpay, const float* jnnz, long long n_jobs, const long long* uptr, const int* uidx,
                  const signed char* ulvl, const float* uyrs, long long n_users, long long n_skills, const float* w,
                  int k, int threads, int* out_idx, float* out_sc) {
    float ws = w[0], wp = w[1], wf = w[2], wl = w[3], pay_ref = w[4];
    std::atomic<long long> next(0); vector<std::thread> ts;
    for (int t = 0; t < std::max(1, threads); t++) ts.emplace_back([&]() {
        vector<int> head(n_skills, -1), nxt; vector<unsigned> pm, cnt; vector<int> touched;
        using It = std::pair<float, int>;
        auto cmp = [](const It& a, const It& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
        for (long long g; (g = next.fetch_add(1)) < n_groups;) {
            const int* mem = gmem + gptr[g]; int m = (int)(gptr[g + 1] - gptr[g]);
            if (!m) continue;
            nxt.clear(); pm.clear(); touched.clear();
            for (int mi = 0; mi < m; mi++) { int u = mem[mi];
                for (long long q = uptr[u]; q < uptr[u + 1]; q++) { int s = uidx[q];
                    if (head[s] < 0) touched.push_back(s);
                    nxt.push_back(head[s]); pm.push_back(mi); head[s] = (int)pm.size() - 1; } }
            cnt.assign(m, 0);
            int lo = 1 << 30, hi = -(1 << 30); float ymax = -1e30f;
            for (int mi = 0; mi < m; mi++) { lo = std::min(lo, (int)ulvl[mem[mi]]); hi = std::max(hi, (int)ulvl[mem[mi]]); ymax = std::max(ymax, uyrs[mem[mi]]); }
            vector<vector<It>> heaps(m);
            for (int r = 0; r < 2; r++) for (long long j = sl[4 * g + 2 * r]; j < sl[4 * g + 2 * r + 1]; j++) {
                int jl = jlvl[j];
                if (jage[j] > 30 || !(jexp[j] <= ymax + 1.0f) || !(jl < 0 || (jl >= lo - 1 && jl <= hi + 1))) continue;
                for (long long q = jptr[j]; q < jptr[j + 1]; q++) for (int p = head[jidx[q]]; p >= 0; p = nxt[p]) cnt[pm[p]]++;
                float pay = jpay[j] / pay_ref; if (std::isnan(pay)) pay = 0;
                float base = wp * pay + wf * std::exp(-(float)jage[j] / 14.0f), inv = 1.0f / std::sqrt(std::max(jnnz[j], 1.0f));
                for (int mi = 0; mi < m; mi++) {
                    int u = mem[mi]; unsigned c = cnt[mi]; cnt[mi] = 0;
                    if (!(jexp[j] <= uyrs[u] + 1.0f)) continue;
                    float lp = jl >= 0 ? wl * (float)std::abs(jl - (int)ulvl[u]) : 0.0f;
                    float s = ws * c * inv + base - lp;
                    auto& h = heaps[mi];
                    if ((int)h.size() < k) { h.push_back({s, (int)j}); std::push_heap(h.begin(), h.end(), cmp); }
                    else if (s > h.front().first) { std::pop_heap(h.begin(), h.end(), cmp); h.back() = {s, (int)j}; std::push_heap(h.begin(), h.end(), cmp); }
                }
            }
            for (int s : touched) head[s] = -1;
            for (int mi = 0; mi < m; mi++) {
                auto& h = heaps[mi]; std::sort(h.begin(), h.end(), cmp);
                long long slot = gptr[g] + mi;
                for (int t = 0; t < k; t++) { out_idx[slot * k + t] = t < (int)h.size() ? h[t].second : -1;
                                              out_sc[slot * k + t] = t < (int)h.size() ? h[t].first : -INFINITY; }
            }
        }
    });
    for (auto& t : ts) t.join();
}
