"""Every ISO 3166 country: alpha-2, alpha-3, English name and common local names. Copied from the location slice's
gazetteer (ml/slices/ingest_jobs/location/geo.py; slices do not import each other). User-side country input
(setup, chat, profiles) is read against this table, so no country a user can name drops the location filter."""

# ISO2 ISO3 Name|alias|alias...
_TABLE = """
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

ISO2_NAME: dict[str, str] = {}
ISO3_TO_2: dict[str, str] = {}
NAME_TO_2: dict[str, str] = {}
for _line in _TABLE.strip().splitlines():
    _iso2, _iso3, _names = _line.split(" ", 2)
    _names = _names.split("|")
    ISO2_NAME[_iso2] = _names[0]
    ISO3_TO_2[_iso3] = _iso2
    for _n in _names:
        NAME_TO_2.setdefault(_n.lower(), _iso2)
