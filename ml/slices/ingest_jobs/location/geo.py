"""Gazetteer for C3: countries (ISO2/ISO3/names/local names), admin regions, major cities, world regions.

Everything here is pure data + a few pure functions; no I/O.
`parse_location(text, source)` returns the countries, explicit regions and work-mode cues found in a location string.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import ahocorasick

# ISO2 ISO3 Name|alias|alias...   (aliases are matched case-insensitively, as whole words)
_COUNTRIES = """
AF AFG Afghanistan
AX ALA Aland Islands|Åland Islands
AL ALB Albania|Shqipëri
DZ DZA Algeria
AS ASM American Samoa
AD AND Andorra
AO AGO Angola
AI AIA Anguilla
AQ ATA Antarctica
AG ATG Antigua and Barbuda
AR ARG Argentina
AM ARM Armenia
AW ABW Aruba
AU AUS Australia
AT AUT Austria|Österreich|Oesterreich|Autriche
AZ AZE Azerbaijan
BS BHS Bahamas|The Bahamas
BH BHR Bahrain
BD BGD Bangladesh
BB BRB Barbados
BY BLR Belarus|Беларусь
BE BEL Belgium|Belgique|België|Belgien
BZ BLZ Belize
BJ BEN Benin
BM BMU Bermuda
BT BTN Bhutan
BO BOL Bolivia
BQ BES Bonaire, Sint Eustatius and Saba|Caribbean Netherlands|Bonaire
BA BIH Bosnia and Herzegovina|Bosnia & Herzegovina|Bosnia
BW BWA Botswana
BV BVT Bouvet Island
BR BRA Brazil|Brasil
IO IOT British Indian Ocean Territory
VG VGB British Virgin Islands|Virgin Islands, British
BN BRN Brunei|Brunei Darussalam
BG BGR Bulgaria|България
BF BFA Burkina Faso
BI BDI Burundi
CV CPV Cape Verde|Cabo Verde
KH KHM Cambodia
CM CMR Cameroon
CA CAN Canada
KY CYM Cayman Islands
CF CAF Central African Republic
TD TCD Chad
CL CHL Chile
CN CHN China|PRC|Mainland China|中国
CX CXR Christmas Island
CC CCK Cocos (Keeling) Islands|Cocos Islands
CO COL Colombia
KM COM Comoros
CG COG Congo|Republic of the Congo|Congo-Brazzaville
CD COD Democratic Republic of the Congo|DR Congo|DRC|Congo (DRC)|Congo, Democratic Republic|Congo-Kinshasa
CK COK Cook Islands
CR CRI Costa Rica
CI CIV Côte d'Ivoire|Cote d'Ivoire|Ivory Coast
HR HRV Croatia|Hrvatska
CU CUB Cuba
CW CUW Curaçao|Curacao
CY CYP Cyprus
CZ CZE Czech Republic|Czechia|Česká republika|Česko|Tschechien
DK DNK Denmark|Danmark|Dänemark
DJ DJI Djibouti
DM DMA Dominica
DO DOM Dominican Republic|República Dominicana
EC ECU Ecuador
EG EGY Egypt
SV SLV El Salvador
GQ GNQ Equatorial Guinea
ER ERI Eritrea
EE EST Estonia|Eesti
SZ SWZ Eswatini|Swaziland
ET ETH Ethiopia
FK FLK Falkland Islands|Falkland Islands (Malvinas)
FO FRO Faroe Islands
FJ FJI Fiji
FI FIN Finland|Suomi
FR FRA France
GF GUF French Guiana
PF PYF French Polynesia
TF ATF French Southern Territories
GA GAB Gabon
GM GMB Gambia|The Gambia
GE GEO Georgia
DE DEU Germany|Deutschland|Allemagne|Alemania|Germania
GH GHA Ghana
GI GIB Gibraltar
GR GRC Greece|Hellas|Ελλάδα
GL GRL Greenland
GD GRD Grenada
GP GLP Guadeloupe
GU GUM Guam
GT GTM Guatemala
GG GGY Guernsey
GN GIN Guinea
GW GNB Guinea-Bissau
GY GUY Guyana
HT HTI Haiti
HM HMD Heard Island and McDonald Islands
VA VAT Holy See|Vatican|Vatican City
HN HND Honduras
HK HKG Hong Kong|Hong Kong SAR|香港
HU HUN Hungary|Magyarország
IS ISL Iceland|Ísland
IN IND India|Bharat|भारत
ID IDN Indonesia
IR IRN Iran|Islamic Republic of Iran
IQ IRQ Iraq
IE IRL Ireland|Republic of Ireland|Éire
IM IMN Isle of Man
IL ISR Israel
IT ITA Italy|Italia|Italien
JM JAM Jamaica
JP JPN Japan|日本
JE JEY Jersey
JO JOR Jordan
KZ KAZ Kazakhstan|Казахстан
KE KEN Kenya
KI KIR Kiribati
KP PRK North Korea
KR KOR South Korea|Korea|Republic of Korea|Korea, Republic of|대한민국|한국
XK XKX Kosovo
KW KWT Kuwait
KG KGZ Kyrgyzstan
LA LAO Laos|Lao People's Democratic Republic
LV LVA Latvia|Latvija
LB LBN Lebanon
LS LSO Lesotho
LR LBR Liberia
LY LBY Libya
LI LIE Liechtenstein
LT LTU Lithuania|Lietuva
LU LUX Luxembourg|Luxemburg
MO MAC Macao|Macau
MG MDG Madagascar
MW MWI Malawi
MY MYS Malaysia
MV MDV Maldives
ML MLI Mali
MT MLT Malta
MH MHL Marshall Islands
MQ MTQ Martinique
MR MRT Mauritania
MU MUS Mauritius
YT MYT Mayotte
MX MEX Mexico|México
FM FSM Micronesia
MD MDA Moldova|Republic of Moldova
MC MCO Monaco
MN MNG Mongolia
ME MNE Montenegro
MS MSR Montserrat
MA MAR Morocco|Maroc
MZ MOZ Mozambique
MM MMR Myanmar|Burma
NA NAM Namibia
NR NRU Nauru
NP NPL Nepal
NL NLD Netherlands|The Netherlands|Nederland|Holland|Niederlande|Pays-Bas
NC NCL New Caledonia
NZ NZL New Zealand|Aotearoa
NI NIC Nicaragua
NE NER Niger
NG NGA Nigeria
NU NIU Niue
NF NFK Norfolk Island
MK MKD North Macedonia|Macedonia
MP MNP Northern Mariana Islands
NO NOR Norway|Norge|Norwegen
OM OMN Oman
PK PAK Pakistan
PW PLW Palau
PS PSE Palestine|Palestinian Territories|State of Palestine
PA PAN Panama|Panamá
PG PNG Papua New Guinea
PY PRY Paraguay
PE PER Peru|Perú
PH PHL Philippines
PN PCN Pitcairn|Pitcairn Islands
PL POL Poland|Polska|Polen
PT PRT Portugal
PR PRI Puerto Rico
QA QAT Qatar
RE REU Réunion|Reunion
RO ROU Romania|România|Rumänien
RU RUS Russia|Russian Federation|Россия|Российская Федерация
RW RWA Rwanda
BL BLM Saint Barthélemy|Saint Barthelemy
SH SHN Saint Helena
KN KNA Saint Kitts and Nevis
LC LCA Saint Lucia
MF MAF Saint Martin|Saint Martin (French part)
PM SPM Saint Pierre and Miquelon
VC VCT Saint Vincent and the Grenadines
WS WSM Samoa
SM SMR San Marino
ST STP Sao Tome and Principe|São Tomé and Príncipe
SA SAU Saudi Arabia|Kingdom of Saudi Arabia|KSA
SN SEN Senegal
RS SRB Serbia|Srbija|Србија
SC SYC Seychelles
SL SLE Sierra Leone
SG SGP Singapore
SX SXM Sint Maarten|Sint Maarten (Dutch part)
SK SVK Slovakia|Slovensko|Slovak Republic|Slowakei
SI SVN Slovenia|Slovenija
SB SLB Solomon Islands
SO SOM Somalia
ZA ZAF South Africa
GS SGS South Georgia and the South Sandwich Islands|South Georgia
SS SSD South Sudan
ES ESP Spain|España|Espana|Spanien|Espagne
LK LKA Sri Lanka
SD SDN Sudan
SR SUR Suriname
SJ SJM Svalbard and Jan Mayen
SE SWE Sweden|Sverige|Schweden|Suède
CH CHE Switzerland|Schweiz|Suisse|Svizzera|Suiza
SY SYR Syria|Syrian Arab Republic
TW TWN Taiwan|台灣|台湾
TJ TJK Tajikistan
TZ TZA Tanzania|United Republic of Tanzania
TH THA Thailand
TL TLS Timor-Leste|East Timor
TG TGO Togo
TK TKL Tokelau
TO TON Tonga
TT TTO Trinidad and Tobago|Trinidad & Tobago
TN TUN Tunisia
TR TUR Turkey|Türkiye|Turkiye
TM TKM Turkmenistan
TC TCA Turks and Caicos Islands|Turks and Caicos
TV TUV Tuvalu
UG UGA Uganda
UA UKR Ukraine|Україна|Украина
AE ARE United Arab Emirates|UAE|U.A.E.|Emirates|Dubai|Abu Dhabi
GB GBR United Kingdom|UK|U.K.|Great Britain|Britain|England|Scotland|Wales|Northern Ireland|Royaume-Uni|Vereinigtes Königreich
US USA United States|United States of America|USA|U.S.A.|U.S.|US|America|Estados Unidos|États-Unis|Etats-Unis|Vereinigte Staaten
UM UMI United States Minor Outlying Islands|U.S. Minor Outlying Islands
VI VIR U.S. Virgin Islands|US Virgin Islands|Virgin Islands, U.S.
UY URY Uruguay
UZ UZB Uzbekistan
VU VUT Vanuatu
VE VEN Venezuela
VN VNM Vietnam|Viet Nam|Việt Nam
WF WLF Wallis and Futuna
EH ESH Western Sahara
YE YEM Yemen
ZM ZMB Zambia
ZW ZWE Zimbabwe
"""

COUNTRY_NAME: dict[str, str] = {}
ISO3_TO_2: dict[str, str] = {}
_ALIASES: dict[str, str] = {}          # lower alias -> ISO2
for _line in _COUNTRIES.strip().splitlines():
    _iso2, _iso3, _names = _line.split(" ", 2)
    _names = _names.split("|")
    COUNTRY_NAME[_iso2] = _names[0]
    ISO3_TO_2[_iso3] = _iso2
    for _n in _names:
        _ALIASES[_n.lower()] = _iso2
ISO2 = set(COUNTRY_NAME)

# ---------------------------------------------------------------- regions
EU = set("AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split())
EUROPE = EU | set("GB CH NO IS LI AL BA ME MK RS XK UA MD BY GE AM AZ AD MC SM VA GI GG JE IM FO AX TR RU".split())
NA = {"US", "CA"}
LATAM = set("MX GT BZ SV HN NI CR PA CU DO HT JM PR BS BB TT AG DM GD KN LC VC AW CW BQ SX KY TC VG VI AI MS BM GP MQ "
            "BL MF CO VE EC PE BO CL AR UY PY BR GY SR GF FK".split())
MENA = set("DZ BH EG IR IQ IL JO KW LB LY MA OM PS QA SA SY TN AE YE EH".split())
AFRICA = set("DZ AO BJ BW BF BI CV CM CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY MG MW ML MR MU YT MA "
             "MZ NA NE NG RE RW SH ST SN SC SL SO ZA SS SD TZ TG TN UG EH ZM ZW".split())
APAC = set("AU NZ CN HK MO TW JP KR KP MN SG MY ID TH VN PH KH LA MM BN TL IN PK BD LK NP BT MV PG FJ SB VU NC PF WS TO "
           "KI TV NR PW FM MH GU MP AS CK NU TK WF NF CX CC KZ KG TJ TM UZ".split())
REGION_COUNTRIES: dict[str, set[str]] = {
    "EU": EU, "EUROPE": EUROPE, "NA": NA, "LATAM": LATAM, "AMERICAS": NA | LATAM, "MENA": MENA, "AFRICA": AFRICA,
    "APAC": APAC, "EMEA": EUROPE | MENA | AFRICA, "GLOBAL": set(ISO2),
}
REGIONS = list(REGION_COUNTRIES)        # vocabulary
# regions a country belongs to (descriptive; GLOBAL and the unions AMERICAS/EMEA left out)
_BASE_REGIONS = ["EU", "EUROPE", "NA", "LATAM", "MENA", "AFRICA", "APAC"]


def regions_of(iso2: str) -> list[str]:
    return [r for r in _BASE_REGIONS if iso2 in REGION_COUNTRIES[r]]


# explicit region phrases (lowercase) -> region code, or list of countries for sub-regions
_REGION_ALIASES: dict[str, str | list[str]] = {
    "emea": "EMEA", "europe": "EUROPE", "european union": "EU", "eu": "EU", "eea": "EU", "european economic area": "EU",
    "western europe": "EUROPE", "eastern europe": "EUROPE", "central europe": "EUROPE", "europa": "EUROPE",
    "cet": "EUROPE", "cest": "EUROPE", "europe/african time zones": "EMEA",
    "apac": "APAC", "asia pacific": "APAC", "asia-pacific": "APAC", "asia": "APAC", "southeast asia": "APAC",
    "south east asia": "APAC", "sea": "APAC", "oceania": "APAC", "anz": ["AU", "NZ"], "australia/nz": ["AU", "NZ"],
    "latam": "LATAM", "latin america": "LATAM", "south america": "LATAM", "central america": "LATAM", "lat am": "LATAM",
    "caribbean": "LATAM", "americas": "AMERICAS", "the americas": "AMERICAS",
    "north america": "NA", "na": "NA", "amer": "AMERICAS", "noram": "NA",
    "mena": "MENA", "middle east": "MENA", "gcc": ["AE", "SA", "QA", "KW", "BH", "OM"], "gulf": ["AE", "SA", "QA", "KW", "BH", "OM"],
    "africa": "AFRICA", "sub-saharan africa": "AFRICA", "east africa": "AFRICA", "west africa": "AFRICA",
    "dach": ["DE", "AT", "CH"], "benelux": ["BE", "NL", "LU"], "nordics": ["SE", "NO", "DK", "FI", "IS"],
    "nordic": ["SE", "NO", "DK", "FI", "IS"], "scandinavia": ["SE", "NO", "DK"], "baltics": ["EE", "LV", "LT"],
    "uk&i": ["GB", "IE"], "ukg": [],
    "worldwide": "GLOBAL", "anywhere": "GLOBAL", "global": "GLOBAL", "anywhere in the world": "GLOBAL",
    "international": "GLOBAL", "earth": "GLOBAL", "planet earth": "GLOBAL", "all countries": "GLOBAL",
    "multiple countries": "GLOBAL", "any location": "GLOBAL", "location independent": "GLOBAL", "weltweit": "GLOBAL",
}
# uppercase-only short region tokens (avoid matching the English words "sea", "na", "eu" in lowercase prose)
_REGION_UPPER_ONLY = {"sea", "na", "eu", "eea", "amer", "anz", "cet", "cest", "gcc"}

# ---------------------------------------------------------------- admin regions -> country
US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine",
    "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}
CA_PROV = {"ON": "Ontario", "QC": "Quebec", "BC": "British Columbia", "AB": "Alberta", "MB": "Manitoba",
           "SK": "Saskatchewan", "NS": "Nova Scotia", "NB": "New Brunswick", "NL": "Newfoundland and Labrador",
           "PE": "Prince Edward Island"}
_ADMIN = {  # lowercase full names of first-level regions that identify a country unambiguously
    "US": [v.lower() for k, v in US_STATES.items() if k != "GA"] + ["washington dc", "washington d.c.", "d.c.",
           "bay area", "san francisco bay area", "silicon valley", "new york city", "nyc"],
    "CA": [v.lower() for v in CA_PROV.values()] + ["québec"],
    "IN": ["karnataka", "maharashtra", "telangana", "tamil nadu", "uttar pradesh", "haryana", "gujarat", "kerala",
           "west bengal", "andhra pradesh", "rajasthan", "madhya pradesh", "odisha", "orissa", "bihar", "goa",
           "delhi ncr", "ncr", "new delhi", "jharkhand", "chhattisgarh", "uttarakhand", "assam", "himachal pradesh",
           "jammu", "chandigarh", "puducherry", "pondicherry"],
    "AU": ["new south wales", "queensland", "western australia", "south australia", "tasmania",
           "australian capital territory", "northern territory"],
    "DE": ["bayern", "bavaria", "baden-württemberg", "baden-wurttemberg", "nordrhein-westfalen", "north rhine-westphalia",
           "hessen", "niedersachsen", "lower saxony", "sachsen", "saxony", "thüringen", "brandenburg", "rheinland-pfalz",
           "schleswig-holstein", "mecklenburg-vorpommern", "sachsen-anhalt", "saarland"],
    "GB": ["greater london", "west midlands", "greater manchester", "west yorkshire", "south yorkshire", "merseyside"],
    "CN": ["guangdong", "zhejiang", "jiangsu", "shandong", "sichuan"],
    "BR": ["são paulo", "sao paulo", "rio de janeiro", "minas gerais", "paraná", "santa catarina", "rio grande do sul",
           "distrito federal", "bahia", "pernambuco", "goiás", "mato grosso", "espírito santo", "ceará"],
    "FR": ["île-de-france", "ile-de-france", "île de france", "auvergne-rhône-alpes", "occitanie",
           "provence-alpes-côte d'azur", "nouvelle-aquitaine", "hauts-de-france", "bretagne", "pays de la loire", "grand est"],
    "ES": ["cataluña", "catalonia", "catalunya", "andalucía", "andalusia", "comunidad de madrid", "comunidad valenciana"],
    "PH": ["metro manila", "ncr philippines", "cebu"],
    "MX": ["ciudad de méxico", "cdmx", "jalisco", "nuevo león", "nuevo leon"],
}
# major cities (lowercase) -> ISO2; used only when the string names no country
_CITIES = {
    "IN": "bengaluru bangalore benguluru bengalore mumbai bombay pune hyderabad hyderābād chennai madras delhi gurgaon gurugram noida kolkata "
          "calcutta ahmedabad indore jaipur kochi cochin coimbatore chandigarh lucknow nagpur thiruvananthapuram trivandrum "
          "bhubaneswar vadodara mysuru mysore visakhapatnam surat mangalore mangaluru vijayawada bhopal patna ranchi "
          "guwahati dehradun ludhiana nashik aurangabad madurai trichy tiruchirappalli raipur jamshedpur faridabad "
          "ghaziabad thane navi_mumbai greater_noida secunderabad hosur kozhikode calicut",
    "GB": "london manchester birmingham edinburgh glasgow bristol leeds liverpool sheffield newcastle nottingham "
          "cardiff belfast oxford reading brighton southampton leicester coventry aberdeen milton_keynes",
    "DE": "berlin munich münchen munchen hamburg frankfurt köln cologne stuttgart düsseldorf dusseldorf leipzig dresden "
          "hannover nürnberg nuremberg bremen essen dortmund bonn mannheim karlsruhe heidelberg augsburg wiesbaden",
    "FR": "paris lyon marseille toulouse nice nantes bordeaux lille strasbourg montpellier rennes grenoble",
    "NL": "amsterdam rotterdam utrecht eindhoven the_hague den_haag groningen delft leiden",
    "BE": "brussels bruxelles brussel antwerp antwerpen ghent gent leuven liège",
    "ES": "madrid barcelona valencia seville sevilla málaga malaga bilbao zaragoza",
    "IT": "milan milano rome roma turin torino naples napoli bologna florence firenze genoa genova",
    "PT": "lisbon lisboa porto braga coimbra",
    "IE": "dublin cork galway limerick",
    "CH": "zurich zürich geneva genève genf basel lausanne bern",
    "AT": "vienna wien graz linz salzburg innsbruck",
    "PL": "warsaw warszawa kraków krakow wrocław wroclaw gdańsk gdansk poznań poznan łódź lodz katowice",
    "CZ": "prague praha brno ostrava",
    "HU": "budapest",
    "RO": "bucharest bucurești bucuresti cluj-napoca cluj iași iasi timișoara timisoara",
    "BG": "sofia plovdiv varna",
    "GR": "athens thessaloniki",
    "SE": "stockholm gothenburg göteborg malmö malmo uppsala",
    "NO": "oslo bergen trondheim stavanger",
    "DK": "copenhagen københavn aarhus",
    "FI": "helsinki espoo tampere oulu",
    "EE": "tallinn tartu", "LV": "riga", "LT": "vilnius kaunas", "SK": "bratislava košice kosice",
    "SI": "ljubljana", "HR": "zagreb split", "RS": "belgrade beograd novi_sad", "UA": "kyiv kiev lviv kharkiv odesa dnipro",
    "TR": "istanbul ankara izmir", "IL": "tel_aviv jerusalem haifa herzliya", "CY": "limassol nicosia larnaca",
    "MT": "valletta", "LU": "luxembourg_city",
    "AE": "dubai abu_dhabi sharjah", "SA": "riyadh jeddah dammam", "QA": "doha", "EG": "cairo alexandria",
    "MA": "casablanca rabat", "KE": "nairobi", "NG": "lagos abuja", "ZA": "johannesburg cape_town durban pretoria",
    "GH": "accra",
    "SG": "singapore", "HK": "hong_kong", "JP": "tokyo osaka kyoto yokohama nagoya fukuoka", "KR": "seoul busan pangyo",
    "CN": "beijing shanghai shenzhen guangzhou hangzhou chengdu nanjing wuhan suzhou",
    "TW": "taipei hsinchu", "MY": "kuala_lumpur penang cyberjaya", "ID": "jakarta bandung surabaya",
    "TH": "bangkok", "VN": "hanoi ho_chi_minh_city ho_chi_minh saigon da_nang", "PH": "manila makati taguig pasig cebu_city quezon_city",
    "PK": "karachi lahore islamabad", "BD": "dhaka", "LK": "colombo", "NP": "kathmandu",
    "AU": "sydney melbourne brisbane perth adelaide canberra", "NZ": "auckland wellington christchurch",
    "US": "new_york san_francisco los_angeles chicago seattle boston austin houston dallas denver atlanta miami "
          "philadelphia phoenix san_diego san_jose portland minneapolis detroit pittsburgh nashville charlotte "
          "raleigh baltimore salt_lake_city las_vegas sacramento columbus indianapolis cleveland cincinnati "
          "kansas_city st._louis tampa orlando palo_alto mountain_view menlo_park sunnyvale cupertino redmond "
          "cambridge_ma brooklyn manhattan jersey_city boulder ann_arbor durham",
    "CA": "toronto vancouver montreal montréal calgary ottawa edmonton waterloo winnipeg mississauga",
    "MX": "mexico_city guadalajara monterrey", "BR": "rio florianópolis florianopolis belo_horizonte curitiba porto_alegre brasília brasilia campinas recife",
    "AR": "buenos_aires córdoba cordoba", "CL": "santiago", "CO": "bogotá bogota medellín medellin cali",
    "PE": "lima", "UY": "montevideo", "CR": "san_josé_costa_rica",
}
_CITY_TO = {c.replace("_", " "): iso for iso, s in _CITIES.items() for c in s.split()}

# --------------------------------------------------------------- automaton
_MODE_WORDS = {
    "remote": "remote", "fully remote": "remote", "100% remote": "remote", "remote-first": "remote", "remote first": "remote",
    "work from home": "remote", "wfh": "remote", "homeoffice": "remote", "home office": "remote", "home-office": "remote",
    "telecommute": "remote", "virtual": "remote", "distributed": "remote", "remote job": "remote", "remoto": "remote",
    "télétravail": "remote", "teletrabajo": "remote", "thuiswerk": "remote", "telework": "remote",
    "remote only": "remote", "remote-only": "remote", "work from anywhere": "remote", "anywhere": "remote", "удаленно": "remote", "удалённо": "remote", "リモート": "remote",
    "hybrid": "hybrid", "hybride": "hybrid", "híbrido": "hybrid", "hibrido": "hybrid", "ibrido": "hybrid", "flexible": "hybrid",
    "office - flexible": "hybrid", "office flex": "hybrid", "partially remote": "hybrid",
    "on-site": "onsite", "onsite": "onsite", "on site": "onsite", "in-office": "onsite", "in office": "onsite",
    "office": "onsite", "presencial": "onsite", "site based": "onsite", "office-based": "onsite",
}
_KIND_PRIO = {"country": 3, "admin": 2, "region": 2, "city": 1, "mode": 0}


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s)


@lru_cache(maxsize=1)
def _automaton():
    A = ahocorasick.Automaton()
    entries: dict[str, list] = {}

    def add(key, kind, val):
        entries.setdefault(key, []).append((kind, val))

    for a, iso in _ALIASES.items():
        if a in ("us", "uk"):
            continue                                        # handled case-sensitively / guarded below
        add(a, "country", iso)
    for iso, names in _ADMIN.items():
        for n in names:
            add(n, "admin", iso)
    for a, reg in _REGION_ALIASES.items():
        if a not in _REGION_UPPER_ONLY:
            add(a, "region", reg)
    for c, iso in _CITY_TO.items():
        add(c, "city", iso)
    for w, m in _MODE_WORDS.items():
        add(w, "mode", m)
    for k, v in entries.items():
        A.add_word(k, (k, v))
    A.make_automaton()
    return A


_WORDCH = re.compile(r"\w", re.UNICODE)


def _is_cjk(ch: str) -> bool:
    return "぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" or "가" <= ch <= "힯"


def _scan(text: str):
    """Longest, non-overlapping, word-bounded alias hits: list of (start, end, key, [(kind, val), ...])."""
    low = text.lower()
    if len(low) != len(text):                              # e.g. "İ" lowercases to 2 chars; keep offsets aligned
        low = "".join(c if len(c.lower()) != 1 else c.lower() for c in text)
    hits = []
    for end, (key, vals) in _automaton().iter(low):
        start = end - len(key) + 1
        if not _is_cjk(key[0]):
            if start > 0 and _WORDCH.match(low[start - 1]):
                continue
            if end + 1 < len(low) and _WORDCH.match(low[end + 1]):
                continue
        hits.append((start, end + 1, key, vals))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out, last = [], -1
    for h in hits:
        if h[0] >= last:
            out.append(h)
            last = h[1]
    return out


_TOKEN_UP = re.compile(r"(?<![A-Za-z])([A-Z]{2,3})(?![A-Za-z])")
_JP = re.compile(r"[぀-ヿ]|[都道府県]$|[都道府県][,、\s]|東京|大阪")
_KR = re.compile(r"[가-힯]")
_RU = re.compile(r"(?i)област|край|республик|москва|санкт|округ|г\.\s")
_US_LIKE = set(US_STATES)
# 2-letter codes that are both a US state and a country (state wins unless the city says otherwise)
_AMBIG = _US_LIKE & ISO2
_GUARDED_UPPER = {"US": "US", "UK": "GB", "USA": "US", "UAE": "AE", "KSA": "SA", "PRC": "CN", "DRC": "CD", "EU": "EU",
                  "EEA": "EU", "NA": "NA", "SEA": "APAC", "AMER": "AMERICAS", "ANZ": None, "CET": "EUROPE",
                  "CEST": "EUROPE", "GCC": None, "NSW": "AU", "ENG": "GB"}
_EURES = re.compile(r"^([A-Z]{2}):")
_SEG = re.compile(r"\s*[;|]\s*")
_IN_STATE_CODES = set("KA MH TN TG TS AP UP MP WB GJ RJ KL DL HR PB OR OD BR JH CT CG UK UT HP AS GA JK".split())
SOURCE_COUNTRY = {"cutshort": "IN", "naukri": "IN", "darwinbox": "IN", "hrmos": "JP", "trudvsem": "RU", "gupy": "BR"}
_SRC_DEFAULT_CC = SOURCE_COUNTRY       # single-country sources


def parse_location(text: str | None, source: str | None = None, codes: bool = True) -> dict:
    """Parse one location string.

    Returns dict(countries=[ISO2...], regions=[REGION...], modes=set(...), worldwide_list=bool).
    `regions` are only regions written explicitly in the string (APAC, Europe, LATAM, Worldwide...).
    """
    res = {"countries": [], "regions": [], "modes": set()}
    if not text or not text.strip():
        return res
    t = _norm(text).replace('","', "; ").replace(" ", " ")
    segs = [x for x in _SEG.split(t) if x.strip()]
    if len(segs) > 1:                       # "Austin, TX | Lisbon, Portugal": parse each place on its own
        for seg in segs:
            p = parse_location(seg, source, codes)
            res["countries"] += [c for c in p["countries"] if c not in res["countries"]]
            res["regions"] += [r for r in p["regions"] if r not in res["regions"]]
            res["modes"] |= p["modes"]
        return res
    m = _EURES.match(t)
    if m and m.group(1) in ISO2:            # EURES "DE:DE244" / "FI:" -> the prefix is the country
        res["countries"] = [m.group(1)]
        return res
    countries: list[str] = []
    regions: list[str] = []
    cities: list[str] = []

    def add_c(c):
        if c and c not in countries:
            countries.append(c)

    def add_r(r):
        if isinstance(r, list):
            for c in r:
                add_c(c)
        elif r and r not in regions:
            regions.append(r)

    hits = _scan(t)
    covered = [False] * len(t)
    georgia = 0
    for s, e, key, vals in hits:
        kinds = {k for k, _ in vals}
        for i in range(s, e):
            covered[i] = True
        best = max(vals, key=lambda kv: _KIND_PRIO[kv[0]])
        kind, val = best
        if kind == "country":
            if key == "georgia":
                georgia += 1
                continue
            add_c(val)
        elif kind == "admin":
            add_c(val)
        elif kind == "region":
            add_r(val)
        elif kind == "city":
            cities.append(val)
        if "mode" in kinds:
            res["modes"].add(dict(vals)["mode"])

    # uppercase tokens: ISO3, ISO2, US states, guarded abbreviations
    toks = [(m.start(), m.group(1)) for m in _TOKEN_UP.finditer(t)] if codes else []   # codes=False: free text (titles)
    for pos, tok in toks:
        if covered[pos]:
            continue
        if tok in _GUARDED_UPPER:
            v = _GUARDED_UPPER[tok]
            if v in ISO2:
                add_c(v)
            elif v:
                add_r(v)
            continue
        if len(tok) == 3 and tok in ISO3_TO_2:
            add_c(ISO3_TO_2[tok])
    # EURES style "NL:NL221" / workday "IND-KA-..." handled above; now 2-letter codes
    two = [(pos, tok) for pos, tok in toks if len(tok) == 2 and not covered[pos] and tok not in _GUARDED_UPPER]
    if two:
        src_cc = _SRC_DEFAULT_CC.get(source or "")
        for pos, tok in two:
            prefix = t[max(0, pos - 1):pos]
            if tok in _IN_STATE_CODES and ("IN" in cities or "IN" in countries or src_cc == "IN"):
                add_c("IN")                     # "Chennai, TN", "Indore, MP", "Gurugram, HR"
            elif tok in _AMBIG:
                # "Hamburg, DE", "Hyderabad, IN": a known city of that country beats the US state reading;
                # otherwise "Oxford, NC" / "Paris, TN" is a US town
                if tok in cities or src_cc == tok or tok in countries:
                    add_c(tok)
                elif not countries:
                    add_c(src_cc if (src_cc and src_cc != "US" and not cities) else "US")
            elif tok in _US_LIKE:
                if not countries:
                    add_c("US")
            elif tok in ISO2:
                if tok in ("NA",):
                    continue
                suffix = t[pos + 2:].lstrip()[:1]
                # a country code ends its segment ("Paris, FR", "Graz (AT)"); a mid-segment code is an
                # admin region ("Bretten, BW, Germany" is Baden-Wuerttemberg, not Botswana)
                # and a known city outranks a clashing code ("Recife, PE" is Pernambuco, not Peru)
                if cities and tok not in cities:
                    continue
                if prefix in (",", " ", "(", ":", "-", "/", "") and suffix in ("", ";", ")", "|", "/", "]", "-"):
                    add_c(tok)
            elif tok in CA_PROV and not countries:
                add_c("CA")
    # "Lebanon, PA" / "Mexico, MO": trailing US state code after a bare country name -> US town
    parts = [p.strip() for p in t.split(",")]
    if len(parts) == 2 and parts[1] in _US_LIKE and parts[0].lower() in _ALIASES and _ALIASES[parts[0].lower()] != parts[1]:
        countries[:] = ["US"]
    if georgia:
        # Georgia the country only inside a list of countries (Himalayas); otherwise the US state
        add_c("GE" if len(countries) >= 2 else "US")
    if not countries and cities:
        for c in cities:
            add_c(c)
    if not countries:
        if _JP.search(t):
            add_c("JP")
        elif _KR.search(t):
            add_c("KR")
        elif _RU.search(t):
            add_c("RU")
    if "GLOBAL" in regions and (countries or len(regions) > 1) and re.search(r"(?i)anywhere (with)?in|remote (with)?in", t):
        regions.remove("GLOBAL")            # "Anywhere in France/Latin America" is scoped, not worldwide
    res["countries"] = countries
    res["regions"] = regions
    return res


_COUNTRY_COL = {**{k: v for k, v in _ALIASES.items()}, "uk": "GB", "usa": "US", "us": "US", "uae": "AE",
                "south korea": "KR", "korea": "KR"}


def norm_country_field(v: str | None) -> list[str]:
    """Normalize the corpus `country` column: 'DE', 'usa', 'IND', 'CH,US', 'united arab emirates' -> ISO2 list."""
    if not v:
        return []
    out = []
    for part in re.split(r"[,;/|]", v):
        p = part.strip()
        if not p:
            continue
        up = p.upper()
        c = None
        if len(up) == 2 and up in ISO2:
            c = "GB" if up == "UK" else up
        elif up == "UK":
            c = "GB"
        elif len(up) == 3 and up in ISO3_TO_2:
            c = ISO3_TO_2[up]
        else:
            c = _COUNTRY_COL.get(p.lower())
        if c and c not in out:
            out.append(c)
    return out
