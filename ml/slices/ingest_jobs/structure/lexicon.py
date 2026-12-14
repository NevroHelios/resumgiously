"""Multilingual header lexicon for C2 section splitting.

Each section maps to regex fragments (matched case-insensitively). Order of SECTION_ORDER matters: at one text
position the first group that matches wins, so specific phrases ("about the role", "about you") sit in groups that
come before the generic "about <company>" group.

STRICT phrases are generic words ("experience", "profile", "skills", 給与 ...) that are only headers when they stand
alone on a line, end in a colon, or are bold; they never count as glued inline headers.
"""

# ----------------------------------------------------------------------------------------------------------------
# Latin / Cyrillic phrases (word-bounded)
# ----------------------------------------------------------------------------------------------------------------
NICE = [
    # en
    r"nice[- ]to[- ]haves?", r"nice[- ]to[- ]have (?:skills|qualifications|requirements)", r"bonus(?: points)?",
    r"preferred(?: \w+){0,2}? (?:qualifications?|skills?|experience|requirements|criteria|knowledge)",
    r"(?:desired|desirable|additional|preferred) (?:qualifications?|skills?|experience|requirements|criteria|knowledge)(?: (?:and|&) (?:experience|skills|qualifications))?",
    r"desirable", r"good[- ]to[- ]have(?: skills?)?", r"pluses", r"extra credit", r"even better if(?: you have)?",
    r"what sets you apart", r"it'?s a plus(?: if)?", r"would be (?:a plus|great|nice)", r"brownie points",
    r"(?:bonus|preferred) if you have", r"you might also have", r"ideally(?:,)? you(?: also)? have",
    # de
    r"wünschenswert", r"von vorteil(?: sind| ist| wäre)?", r"idealerweise(?: bringst du| bringen sie)?(?: mit)?",
    r"pluspunkte", r"nice to have", r"das wäre (?:toll|schön|super|ein plus)", r"wünschenswerte (?:kenntnisse|qualifikationen)",
    # fr / es / pt / it / nl / pl / nordic / cs / ru
    r"(?:les )?atouts", r"(?:serait|seraient|sera) (?:un|des) plus", r"compétences souhaitées", r"souhaité",
    r"se valorará", r"valorable", r"deseable", r"diferenciais?", r"desejável(?:eis)?", r"será um diferencial",
    r"titolo preferenziale", r"costituisce(?:ranno)? titolo preferenziale", r"gradit[oaie]",
    r"(?:is )?een pr[eé]", r"pluspunten",
    r"mile widziane", r"dodatkowym? atut(?:em|y)?",
    r"meriterande", r"det är meriterande", r"ønskelig", r"ønskede kvalifikasjoner", r"det er en fordel", r"eduksi",
    r"katsotaan eduksi", r"výhodou", r"je výhodou", r"bude výhodou",
    r"будет плюсом", r"будет преимуществом", r"желательно", r"приветствуется", r"плюсом будет", r"преимуществом будет",
]

RESP = [
    # en
    r"(?:key |main |primary |core |principal |major |general |specific |essential |your |the |job |role |position |daily |day[- ]to[- ]day |additional |other |supervisory |major )?(?:responsibilities|duties)(?: (?:and|&) (?:responsibilities|duties|accountabilities))?(?: include)?",
    r"roles? (?:and|&) responsibilities", r"duties (?:and|&) responsibilities", r"responsibilities (?:and|&) duties",
    r"essential (?:job )?functions", r"essential duties", r"(?:key )?accountabilities", r"job functions",
    r"what you(?:'|’)?ll (?:do|be doing|own|work on|achieve|accomplish|sell|build)", r"what you will (?:do|be doing|own|work on|achieve)",
    r"what you(?:'|’)?ll be doing in (?:the|this) role", r"what you(?:'|’)?ll do as an? [\w ]{2,40}",
    r"in this role,? you(?: will|(?:'|’)ll)", r"as an? [\w ]{2,40}, you(?: will|(?:'|’)ll)", r"you will", r"your (?:role|mission|tasks|impact|day[- ]to[- ]day)",
    r"about (?:the|this) (?:role|job|position|opportunity|team you(?:'|’)ll join)", r"the (?:role|job|position|opportunity)", r"role (?:overview|summary|description|purpose)",
    r"position (?:overview|summary|description|purpose)", r"job (?:summary|purpose|overview|duties|responsibilities)",
    r"a (?:day|week) in the life", r"how you(?:'|’)?ll make an impact", r"what success looks like", r"the work",
    r"what the (?:job|role) involves", r"(?:main )?tasks", r"scope of (?:the )?(?:role|work)", r"what we need you to do",
    # de
    r"(?:deine|ihre|unsere|die) aufgaben(?:gebiete?|bereiche?)?", r"aufgaben(?:gebiete?|bereiche?|beschreibung)?", r"(?:ihr|dein) aufgabengebiet",
    r"(?:deine|ihre)? ?tätigkeiten", r"tätigkeitsbeschreibung", r"(?:das|was) erwartet (?:dich|sie)", r"deine rolle", r"ihre rolle",
    r"was du bewegst", r"was sie bewegen", r"dein job", r"ihr job", r"deine mission", r"stellenbeschreibung", r"was du tun wirst",
    r"deine verantwortung", r"ihre verantwortung", r"(?:was sind )?(?:ihre |deine )?aufgabenschwerpunkte",
    r"(?:ihre |deine )?hauptaufgaben", r"was sind (?:ihre|deine) aufgaben", r"was dich bei uns erwartet", r"was sie bei uns erwartet",
    # fr
    r"(?:vos |les |principales )?missions?(?: principales)?", r"vos responsabilités", r"responsabilités", r"(?:vos )?tâches",
    r"description du poste", r"(?:le|votre) poste", r"(?:vos )?activités(?: principales)?", r"ce que vous ferez", r"votre rôle",
    r"descriptif du poste",
    # es / pt / it
    r"(?:tus |sus )?funciones(?: principales| del puesto)?", r"(?:principales )?responsabilidades(?: e atribuições| y funciones| del puesto)?",
    r"tareas(?: principales)?", r"qué harás", r"descripción del puesto", r"tu misión", r"atribuições", r"(?:principais )?atividades",
    r"o que você (?:vai|irá) fazer", r"suas responsabilidades", r"descrição da vaga", r"mansioni", r"principali responsabilità",
    r"responsabilità", r"compiti", r"attività principali",
    # nl
    r"wat ga (?:je|jij) doen", r"(?:jouw )?takenpakket", r"jobomschrijving", r"zo ziet je (?:dag|job) er ?uit", r"dit ga je doen",
    r"jouw uitdagingen", r"jouw rol", r"(?:jouw |je )?taken", r"functieomschrijving", r"de functie", r"(?:jouw )?verantwoordelijkheden",
    r"werkzaamheden", r"wat je gaat doen", r"over de functie",
    # pl / nordic / fi / cs / sk
    r"zakres (?:obowiązków|zadań|odpowiedzialności)", r"obowiązki", r"twoje zadania", r"zadania",
    r"(?:dina )?arbetsuppgifter", r"om tjänsten", r"om rollen", r"ansvarsområden", r"arbeidsoppgaver", r"ansvar og arbeidsoppgaver",
    r"om stillingen", r"arbejdsopgaver", r"dine opgaver", r"om jobbet", r"tehtävät", r"työtehtävät", r"tehtävään kuuluu",
    r"(?:pracovní )?náplň práce", r"pracovní náplň", r"popis (?:pozice|práce|pracovnej pozície)", r"zodpovednosti", r"náplň práce",
    # ru / bg / hu / ro / hr / baltic / sl
    r"(?:должностные )?обязанности", r"функционал", r"задачи", r"чем (?:предстоит|нужно будет) заниматься", r"что нужно делать",
    r"отговорности", r"задължения", r"(?:főbb )?feladatok", r"responsabilități", r"atribuții", r"opis (?:posla|radnog mjesta)",
    r"pareigos", r"funkcijos", r"tööülesanded", r"pienākumi", r"naloge", r"opis del",
]

REQ = [
    # en
    r"(?:basic |minimum |required |key |essential |job |candidate |other |additional |technical |core |must[- ]have |professional |general |mandatory |position |role |educational |education |the )?(?:requirements?|qualifications?)(?: (?:and|&) (?:experience|skills|qualifications|requirements|education))?(?: required)?",
    r"(?:required|key|essential|technical|core|mandatory) (?:skills?|experience|competencies|knowledge)(?: (?:and|&) (?:experience|qualifications|abilities|knowledge))?",
    r"skills?(?:,)? (?:and|&) (?:experience|qualifications|requirements|abilities|competencies)", r"skills required", r"experience required",
    r"experience (?:and|&) (?:qualifications|skills|education)", r"education(?:,)? (?:and|&) (?:experience|training|qualifications)",
    r"knowledge,? skills,? (?:and|&) abilities", r"skills,? knowledge,? (?:and|&) abilities", r"ksas?",
    r"what you(?:'|’)?ll (?:bring|need)(?: to succeed)?", r"what you (?:will )?(?:bring|need)(?: to succeed)?", r"what you (?:have|bring to the table)",
    r"what we(?:'|’)?re looking for", r"what we are looking for", r"what we look for", r"who you are", r"about you",
    r"who we(?:'|’)?re looking for", r"who we are looking for", r"(?:the )?ideal candidate(?: profile)?", r"(?:preferred |desired )?candidate profile",
    r"your (?:profile|background|skills|experience|qualifications)", r"you have", r"you are", r"you(?:'|’)?ll have", r"you bring",
    r"must[- ]haves?", r"must have skills?", r"must haves", r"(?:key )?competenc(?:ies|y)", r"eligibility(?: criteria)?",
    r"what it takes", r"is this you\??", r"are you\?", r"requirements & qualifications", r"desired profile",
    r"(?:qualifications|skills) (?:you(?:'|’)?ll )?need", r"to be successful(?: in this role)?(?:,)? you(?: will)?(?: need| have)?",
    # de
    r"(?:unsere |ihre |deine )?anforderungen(?:sprofil)?", r"anforderungsprofil", r"(?:ihr|dein) profil", r"(?:das|was) (?:bringst du|bringen sie) mit",
    r"was du mitbringst", r"was sie mitbringen", r"(?:ihre |deine )?voraussetzungen", r"(?:ihre |deine |erforderliche )?qualifikation(?:en)?",
    r"das zeichnet (?:dich|sie) aus", r"was wir (?:von (?:dir|ihnen) )?erwarten", r"wir erwarten", r"das solltest du mitbringen",
    r"(?:du|sie) bringst? mit", r"sie bringen mit", r"das bringst du mit", r"das bringen sie mit", r"ihr know[- ]how", r"dein know[- ]how",
    r"was (?:dich|sie) auszeichnet", r"was erwarten wir(?: von (?:dir|ihnen))?", r"damit überzeugst du(?: uns)?", r"damit überzeugen sie(?: uns)?", r"das brauchen wir von dir",
    # fr
    r"profil recherché", r"(?:votre )?profil(?: souhaité| requis| du candidat)?", r"compétences(?: requises| attendues)?", r"exigences(?: du poste)?",
    r"prérequis", r"ce que nous recherchons", r"qui êtes[- ]vous", r"formation(?: et expérience)?", r"savoir[- ]être", r"savoir[- ]faire",
    r"qualifications requises",
    # es / pt / it
    r"requisitos(?: mínimos| del puesto| e qualificações| necessários)?", r"perfil(?: requerido| buscado| del candidato| deseado| do candidato)?",
    r"qué buscamos", r"se requieren?", r"requerimos", r"buscamos", r"requerimientos", r"qué necesitas", r"conocimientos(?: requeridos)?", r"experiencia requerida",
    r"qualificações", r"o que buscamos", r"o que esperamos de você", r"o que procuramos", r"conhecimentos",
    r"requisiti(?: richiesti)?", r"profilo(?: ricercato| richiesto)?", r"competenze(?: richieste)?",
    # nl
    r"(?:jouw |je )?profiel", r"wie zoeken (?:we|wij)", r"wat verwachten (?:we|wij) van (?:jou|je)", r"dit ben jij",
    r"dit heb je nodig(?: voor de job)?", r"wat je meebrengt", r"dit breng je mee", r"heb je ervaring nodig",
    r"persoonsgebonden competenties", r"functie-?eisen", r"wat vragen wij(?: van jou)?", r"wat wij vragen", r"wie ben (?:jij|je)",
    r"wat breng (?:je|jij) mee", r"(?:de )?eisen", r"vereisten", r"wat neem (?:je|jij) mee", r"wij vragen",
    # pl / nordic / fi / cs / sk
    r"(?:nasze )?wymagania", r"oczekujemy", r"oczekiwania", r"kwalifikacje", r"twój profil", r"czego oczekujemy",
    r"kvalifikationer", r"(?:vi söker dig som|om dig|vem är du|din profil|vi tror att du)", r"krav", r"kvalifikasjoner", r"dine kvalifikationer",
    r"vi ser etter", r"vi søger", r"vi forventer", r"vaatimukset", r"edellytämme", r"odotamme sinulta", r"pätevyysvaatimukset",
    r"požadavky(?: na uchazeče)?", r"požadujeme", r"požiadavky(?: na uchádzača)?", r"očakávame", r"kvalifikační předpoklady",
    # ru / bg / hu / ro / hr / baltic / sl
    r"требования(?: к кандидату| к соискателю)?", r"мы ожидаем", r"что мы ждем(?: от (?:вас|тебя))?", r"квалификационные требования",
    r"ожидаем от (?:вас|тебя)", r"мы ждем от (?:вас|тебя)", r"изисквания", r"elvárások", r"követelmények", r"cerin[țţt]e",
    r"uvjeti", r"zahtjevi", r"reikalavimai", r"prasības", r"nõuded", r"nõudmised", r"ootused", r"zahteve", r"pogoji",
]

BEN = [
    # en
    r"(?:our |employee |key |additional )?benefits(?: (?:and|&) perks| package| include)?", r"perks(?: (?:and|&) benefits)?", r"what we offer(?: you)?",
    r"we offer", r"our offer", r"why join us\??", r"why (?:work|join) (?:with|for|at)? ?us\??", r"(?:compensation|salary|pay|rewards?)(?:,)? (?:and|&) benefits",
    r"(?:total )?rewards", r"what(?:'|’)?s in it for you\??", r"what you(?:'|’)?ll get", r"what you get", r"why you(?:'|’)?ll love (?:working )?(?:here|it here|us)",
    r"how we(?:'|’)?ll support you", r"what we can offer(?: you)?", r"what we provide",
    # de
    r"wir bieten(?: dir| ihnen)?", r"(?:das|was) bieten wir(?: dir| ihnen)?", r"(?:unser|ihr|dein) angebot", r"deine vorteile", r"ihre vorteile",
    r"warum wir\??", r"darauf kannst du dich freuen", r"darauf können sie sich freuen", r"was wir (?:dir|ihnen) bieten", r"unsere benefits",
    r"(?:das|was) erwartet (?:dich|sie) bei uns", r"wir bieten dir", r"deine benefits", r"ihre benefits",
    # fr / es / pt / it
    r"nous offrons", r"ce que nous (?:offrons|proposons)", r"(?:nos )?avantages", r"pourquoi nous rejoindre\s?\??", r"nous vous offrons", r"nous proposons",
    r"(?:te |le )?ofrecemos", r"se ofrece", r"das angebot", r"qué ofrecemos", r"(?:nuestros )?beneficios", r"lo que ofrecemos", r"benefícios", r"oferecemos", r"o que oferecemos",
    r"offriamo", r"cosa offriamo", r"(?:i nostri )?benefit",
    # nl / pl / nordic / fi / cs
    r"wat bieden (?:wij|we)(?: jou)?", r"dit bieden (?:wij|we)(?: jou)?", r"wij bieden(?: jou)?", r"arbeidsvoorwaarden", r"ons aanbod", r"wat wij bieden", r"wat krijg (?:je|jij)(?: van ons)?",
    r"oferujemy", r"co oferujemy", r"benefity", r"vi erbjuder", r"förmåner", r"vi tilbyr", r"vi tilbyder", r"tarjoamme", r"nabízíme", r"co nabízíme",
    r"ponúkame",
    # ru / others
    r"условия(?: работы)?", r"мы предлагаем", r"что мы предлагаем", r"предлагаем", r"предлагаме", r"kínálunk", r"oferim", r"nudimo",
    r"siūlome", r"piedāvājam", r"pakume", r"nudimo vam",
]

ABOUT = [
    # en
    r"about us", r"about (?:the |our )?(?:company|team|organi[sz]ation|business|employer|client|department|group|unit)", r"who we are",
    r"our (?:company|mission|story|values|culture|team|vision|purpose)", r"company (?:description|overview|profile|information|background|summary)",
    r"who are we\??", r"the (?:company|team|organi[sz]ation)", r"(?:about|meet) (?:\w+ ?){1,3}",  # "About ShipHawk" (strict)
    # de
    r"über uns", r"wer wir sind", r"wir über uns", r"(?:unser )?unternehmen(?:sprofil|sbeschreibung)?", r"das sind wir",
    r"über (?:das unternehmen|die firma)", r"wer sind wir\??",
    # fr / es / pt / it / nl / pl / nordic / cs / ru
    r"qui sommes[- ]nous\s?\??", r"à propos(?: de nous)?", r"l(?:'|’)entreprise", r"présentation de l(?:'|’)entreprise", r"notre société",
    r"sobre nosotros", r"quiénes somos", r"la empresa", r"acerca de nosotros", r"sobre nós", r"quem somos", r"sobre a empresa",
    r"chi siamo", r"l(?:'|’)azienda", r"over ons", r"bedrijfsomschrijving", r"wie zijn wij\??", r"het bedrijf", r"over de organisatie", r"o nas", r"o firmie",
    r"om oss", r"om företaget", r"om arbetsgivaren", r"om arbeidsgiveren", r"om bedriften", r"om os", r"om virksomheden",
    r"o nás", r"o společnosti", r"o spoločnosti", r"о компании", r"о нас", r"за нас", r"за компанията",
]

OTHER = [
    r"how to apply", r"application process", r"(?:equal (?:employment )?opportunity|eeo)(?: employer| statement)?", r"additional information",
    r"(?:job )?description", r"overview", r"summary", r"location", r"contact(?: us)?", r"disclaimer", r"interview process",
    r"physical (?:requirements|demands)", r"work(?:ing)? (?:environment|conditions)", r"schedule", r"salary(?: range)?", r"pay(?: range)?",
    r"compensation(?: range)?", r"pay transparency", r"apply now", r"next steps", r"privacy (?:notice|statement)", r"job details",
    r"kontakt", r"bewerbung", r"so bewirbst du dich", r"ansprechpartner(?:in)?", r"zusätzliche informationen", r"sonstiges", r"standort",
    r"informations (?:supplémentaires|complémentaires)", r"informações adicionais", r"información adicional", r"contacto",
    r"sposób aplikowania", r"kontaktní osoba", r"контакты", r"контактная информация",
]

# Phrases that are only headers when alone on a line / followed by ':' / bold (generic words).
STRICT = {
    r"(?:about|meet) (?:\w+ ?){1,3}", r"you will", r"you have", r"you are", r"you bring", r"you(?:'|’)?ll have", r"the work",
    r"(?:main )?tasks", r"(?:key )?competenc(?:ies|y)", r"ksas?", r"buscamos", r"krav", r"задачи", r"предлагаем", r"(?:the )?(?:role|job|position|opportunity)",
    r"the (?:role|job|position|opportunity)", r"(?:job )?description", r"overview", r"summary", r"location", r"schedule", r"salary(?: range)?",
    r"pay(?: range)?", r"compensation(?: range)?", r"(?:votre )?profil(?: souhaité| requis| du candidat)?", r"(?:jouw |je )?profiel",
    r"perfil(?: requerido| buscado| del candidato| deseado| do candidato)?", r"profilo(?: ricercato| richiesto)?", r"formation(?: et expérience)?",
    r"compétences(?: requises| attendues)?", r"conocimientos(?: requeridos)?", r"conhecimentos", r"competenze(?: richieste)?",
    r"(?:de )?eisen", r"zadania", r"(?:principais )?atividades", r"(?:vos )?activités(?: principales)?", r"the (?:company|team|organi[sz]ation)",
    r"(?:unser )?unternehmen(?:sprofil|sbeschreibung)?", r"la empresa", r"het bedrijf", r"desirable", r"souhaité", r"deseable",
    r"diferenciais?", r"gradit[oaie]", r"(?:is )?een pr[eé]", r"výhodou", r"желательно", r"приветствуется", r"plus", r"uvjeti", r"pogoji",
    r"(?:deine|ihre)? ?tätigkeiten", r"aufgaben(?:gebiete?|bereiche?|beschreibung)?", r"(?:tus |sus )?funciones(?: principales| del puesto)?",
    r"(?:vos |les |principales )?missions?(?: principales)?", r"compiti", r"kontakt", r"bewerbung", r"standort", r"contacto", r"(?:nos )?avantages",
    r"benefity", r"(?:i nostri )?benefit", r"(?:our |employee |key |additional )?benefits(?: (?:and|&) perks| package| include)?",
    r"perks(?: (?:and|&) benefits)?", r"(?:total )?rewards", r"tareas(?: principales)?", r"(?:jouw |je )?taken", r"krav",
    r"(?:ihre |deine |erforderliche )?qualifikation(?:en)?", r"(?:ihre |deine )?voraussetzungen", r"funkcijos", r"naloge",
    r"(?:basic |minimum |required |key |essential |job |candidate |other |additional |technical |core |must[- ]have |professional |general |mandatory |position |role |educational |education |the )?(?:requirements?|qualifications?)(?: (?:and|&) (?:experience|skills|qualifications|requirements|education))?(?: required)?",
    r"(?:key |main |primary |core |principal |major |general |specific |essential |your |the |job |role |position |daily |day[- ]to[- ]day |additional |other |supervisory |major )?(?:responsibilities|duties)(?: (?:and|&) (?:responsibilities|duties|accountabilities))?(?: include)?",
    r"условия(?: работы)?", r"(?:должностные )?обязанности", r"требования(?: к кандидату| к соискателю)?",
    r"(?:required|key|essential|technical|core|mandatory) (?:skills?|experience|competencies|knowledge)(?: (?:and|&) (?:experience|qualifications|abilities|knowledge))?",
    r"skills", r"experience", r"education", r"preferred", r"required", r"(?:key )?skills", r"must have", r"desired",
}
# generic single-word headers (strict only)
REQ += [r"skills", r"experience", r"education", r"required", r"(?:key )?skills"]
NICE += [r"preferred", r"desired", r"plus"]

# ----------------------------------------------------------------------------------------------------------------
# Japanese / CJK phrases (no word boundaries; always strict: line start, brackets or followed by a colon)
# ----------------------------------------------------------------------------------------------------------------
CJK = {
    "nice_to_have": ["歓迎要件", "歓迎条件", "歓迎スキル(?:・経験)?", "歓迎(?:（want）|\\(want\\))?", "尚可", "あれば尚可", "優遇", "加点", "歓迎する経験"],
    "requirements": ["応募資格", "必須要件", "必須条件", "必須スキル(?:・経験)?", "応募要件", "応募条件", "求める人物像", "求める人材",
                     "必須(?:（must）|\\(must\\))?", "求めるスキル", "対象となる方", "募集要件", "必要な(?:スキル|経験)", "資格", "求める経験",
                     "任职要求", "岗位要求", "任职资格"],
    "responsibilities": ["業務内容", "仕事内容", "職務内容", "具体的な業務内容", "主な業務内容", "具体的な仕事内容", "業務詳細", "業務概要",
                         "担当業務", "職務概要", "ミッション", "お任せする業務", "岗位职责", "工作内容", "职位描述"],
    "benefits": ["福利厚生", "待遇・福利厚生", "給与", "待遇", "休日・休暇", "休日休暇", "勤務時間", "諸手当", "想定年収", "給与・待遇", "賞与",
                 "年収", "待遇・条件", "福利待遇"],
    "about": ["会社情報", "会社概要", "事業内容", "会社紹介", "企業概要", "私たちについて", "事業概要", "企業情報", "公司介绍"],
    "other": ["選考フロー", "選考プロセス", "選考方法", "選考の流れ", "勤務地", "その他", "備考", "応募方法", "募集背景", "採用背景"],
}

SECTION_ORDER = ["nice_to_have", "responsibilities", "requirements", "benefits", "about", "other"]
LATIN = {"nice_to_have": NICE, "responsibilities": RESP, "requirements": REQ, "benefits": BEN, "about": ABOUT, "other": OTHER}

# Words that turn a requirements-looking header line into nice_to_have ("Preferred Qualifications", "Qualifications (bonus)")
NICE_HINT = (r"prefer|nice|bonus|desir|\bplus\b|good to have|wünschenswert|vorteil|atout|valorar|valorable|desejáve|diferencia|"
             r"meriterande|výhodou|плюс|преимуществ|желательн|歓迎|尚可|\bpré\b|mile widziane|ønskel|fordel|eduksi|optional|ideally|idealerweise")

# Emphasis cues for must-have weighting (window around a skill hit).
EMPH_STRONG = (r"\bmust\b|\brequired\b|\brequire[sd]?\b|\bstrong\b|\bessential\b|\bmandatory\b|\bproven\b|\bexpert\b|\bdeep\b|"
               r"\bexcellent\b|\bsolid\b|\bextensive\b|\bmust-have\b|zwingend|erforderlich|vorausgesetzt|fundierte|sehr gute|"
               r"obligatoire|exigé|indispensable|imprescindible|obligatorio|obrigatório|imprescindível|obbligatori|vereist|"
               r"wymagan|obowiązkow|krav|ska ha|kräver|vyžadujeme|nutn|обязательн|необходим|必須|必要")
EMPH_WEAK = (r"\bpreferred\b|\bpreferably\b|\bplus\b|\bbonus\b|\bnice\b|\bideally\b|\bdesirable\b|\bdesired\b|\bfamiliarity\b|"
             r"\bexposure\b|\badvantage\b|\bbeneficial\b|wünschenswert|von vorteil|idealerweise|wäre schön|atout|apprécié|souhait|"
             r"valorará|valorable|deseable|desejáve|diferencial|gradit|preferenziale|\bpré\b|mile widzian|atut|meriterande|"
             r"ønskelig|fordel|eduksi|výhodou|плюс|преимуществ|желательн|приветств|歓迎|尚可|優遇")
