"""C13 cue lexicons: EN + Hinglish (romanised Hindi) + German basics. One regex per cue family.

Each family is a list of patterns joined into one case-insensitive regex. "Self-negating" reason cues already say no on
their own ("too far", "only remote", "unpaid", "overqualified"); plain reason words ("salary", "remote", "sales")
only count as a reason when the reply also carries a negation cue.
"""
import re


def rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in parts), re.I)


# ---------------------------------------------------------------- intents
MORE = rx(r"\bmore\b[\w\s/-]{0,30}\blike (this|these|that)\b", r"\bmore (of )?(these|this|such)\b", r"\bsimilar\b",
          r"\baise (hi )?aur\b", r"\bisi tarah\b", r"\bese aur\b", r"\bmehr davon\b", r"\bmehr (solche|davon)\b",
          r"\bähnlich\w*\b", r"\bmore like\b")
STOP = rx(r"\bstop\b", r"\bunsubscribe\b", r"\bpause\b", r"\bpausier\w*\b", r"\b(don'?t|do not) send\b",
          r"\bstop sending\b", r"\bno more (jobs|messages|matches)\b", r"\b(got|found|accepted) (a|an|the) (job|offer)\b",
          r"\bband karo\b", r"\bmat bhejo\b", r"\bmat bhejna\b", r"\bbhejna band\b",
          r"\bkeine nachrichten\b", r"\babmelden\b", r"\baufhören\b", r"\bhör auf\b", r"\bbis (januar|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember)\b",
          r"\btake a break\b", r"\bon (a )?break\b", r"\bon vacation\b")
APPLY = rx(r"\bappl(y|ied|ying|ication)\b", r"\bapply kar\w*\b", r"\bbewerb\w*\b", r"\bbeworben\b",
           r"\bsubmitted\b", r"\bsent my (cv|resume)\b", r"\bcv bhej\w*\b")
APPLY_NEG = rx(r"\b(not|won'?t|wont|never|don'?t) (be )?appl", r"\bapply nahi\b", r"\bnicht bewerb")
LIKE = rx(r"\blik(e|ed)\b", r"\blove\b", r"\bgreat\b", r"\bnice\b", r"\bcool\b", r"\bawesome\b", r"\bperfect\b",
          r"\bgood\b", r"\binterested\b", r"\binteresting\b", r"\bexactly what\b", r"\bsounds good\b", r"\bamazing\b",
          r"👍|❤|♥|🔥|😍|🙌|💯", r"\bac+h+a\b", r"\bacha\b", r"\bbadhiya\b", r"\bbadiya\b", r"\bsahi\b", r"\bmast\b",
          r"\bhaan\b", r"\bpasand\b", r"\bgefällt\b", r"\bsuper\b", r"\btoll\b", r"\binteressant\b", r"\bklingt gut\b",
          r"\bspannend\b", r"\bklasse\b", r"\bgenial\b")
NEG = rx(r"\bnot\b", r"\bno\b", r"\bnah\b", r"\bnope\b", r"\bskip\b", r"\bpass\b", r"\bnever\b", r"\b\w+n't\b",
         r"\b(dont|cant|wont|isnt|doesnt|didnt|aint)\b",
         r"\bhate\b", r"\btoxic\b", r"\bwrong\b", r"\bno way\b", r"\bno thanks\b", r"\bbelow\b", r"\btoo\b",
         r"👎|🙅|❌", r"\bnahi+n?\b", r"\bnahee\b", r"\bna\b", r"\bmat\b", r"\bkabhi nahi\b", r"\bkam\b",
         r"\bkharab\b", r"\bbekaar\b", r"\bkaun karega\b", r"\bnein\b", r"\bnicht\b", r"\bkein\w*\b", r"\bzu\b",
         r"\bniemals\b", r"\brejected me\b")
QWORD_START = rx(r"^(what|whats|what's|how|when|where|which|who|why|is|are|do|does|did|can|could|will|would|kya|kitna|"
                 r"kitni|kab|kahan|kaise|kaun|wie|was|wo|wann|welche\w*|ist|gibt|hat|kann)\b")
QWORD_HI_END = rx(r"\b(kya|kitna|kitni|kab|kahan|kaise)\s*\??$")

# ---------------------------------------------------------------- reasons (selfneg: says no by itself)
COMPANY_SELF = rx(r"\b(already|currently) work(ing)? (at|for|in)\b", r"\bworked there\b", r"\bnever .{0,20}again\b",
                  r"\bnot (that|this) (company|firm)\b", r"\b(this|that|the) company\b.{0,20}\b(hate|toxic|bad)\b",
                  r"\bhate (this|that|the) company\b", r"\bculture\b.{0,30}\btoxic\b", r"\breview\w* .{0,20}kharab\b",
                  r"\bvon dieser firma\b", r"\bdiese(r|m)? (firma|unternehmen)\b", r"\bbei \w+ will ich nicht\b",
                  r"\brejected me\b", r"\bblacklist\b")
COMPANY_WORD = rx(r"\bcompany\b", r"\bfirm\b", r"\bkampani\b", r"\bkampni\b", r"\bfirma\b", r"\bunternehmen\b",
                  r"\bemployer\b", r"\bculture\b")
ROLE_SELF = rx(r"\bnot my (field|area|domain|thing|kind|type|line)\b", r"\bwrong (kind|type|role|field|domain)\b",
               r"\bnot the (type|kind) of (work|job|role)\b", r"\bnot what i (do|want)\b", r"\bmera kaam nahi\b",
               r"\bmein(en)? bereich\b", r"\bmein gebiet\b", r"\bnicht mein (bereich|gebiet|ding)\b",
               r"\bbasically a \w+ (job|role)\b", r"\bi'?m into\b", r"\bi do \w+ not \w+\b", r"\bvertrieb\w*\b",
               r"\bkaam alag\b", r"\bdifferent (field|domain|role)\b")
ROLE_WORD = rx(r"\bsales\b", r"\bmarketing\b", r"\bfront-?end\b", r"\bback-?end\b", r"\bqa\b", r"\btesting\b",
               r"\bsupport\b", r"\bdata entry\b", r"\bandroid\b", r"\bios\b", r"\bjava\b", r"\bsap\b", r"\bdevops\b",
               r"\btelecall\w*\b", r"\bbpo\b", r"\bcall cent\w*\b", r"\brole\b", r"\broles\b", r"\bfield\b",
               r"\bkaam\b", r"\bwork\b", r"\bjob\b", r"\bjobs\b", r"\bstelle\b", r"\bposition\b")
LEVEL_SELF = rx(r"\btoo (senior|junior|experienced|advanced|basic)\b", r"\bover-?qualified\b", r"\bunder-?qualified\b",
                r"\b\d+\s*\+?\s*(years|yrs|saal|jahre)\b", r"\bnot there yet\b", r"\bstill in (college|school|uni)\w*\b",
                r"\blooking for full[- ]?time\b", r"\bzu (senior|junior|erfahren)\b", r"\bnicht genug\b.{0,20}erfahrung\b",
                r"\bberufserfahrung\b", r"\bfresher wala\b", r"\bitna experience\b", r"\bexperience nahi\b",
                r"\bmore experience\b", r"\bnot senior enough\b", r"\bnot junior\b")
LEVEL_WORD = rx(r"\bsenior\b", r"\bjunior\b", r"\bintern(ship)?\b", r"\bfresher\b", r"\btrainee\b", r"\blead\b",
                r"\bentry[- ]level\b", r"\bexperience\b", r"\berfahrung\b", r"\bpraktikum\b", r"\bseniority\b",
                r"\bmanager\b", r"\bprincipal\b", r"\bstaff\b")
LOCATION_SELF = rx(r"\btoo far\b", r"\b(only|just|sirf|nur) (looking for )?remote\b", r"\bremote only\b",
                   r"\bcan'?t relocate\b", r"\brelocate nahi\b", r"\bdon'?t want to (move|relocate)\b",
                   r"\bcommute\b", r"\bbahut (door|dur)\b", r"\bzu weit\b", r"\bnicht umziehen\b", r"\bkein büro\b",
                   r"\blocation doesn'?t\b", r"\bdoor hai\b")
LOCATION_WORD = rx(r"\bremote\b", r"\bon-?site\b", r"\boffice\b", r"\bhybrid\b", r"\brelocat\w*\b", r"\bmove to\b",
                   r"\blocation\b", r"\bcity\b", r"\bfar\b", r"\bdoor\b", r"\bdur\b", r"\bumzieh\w*\b", r"\bbüro\b",
                   r"\bvor ort\b", r"\bstandort\b", r"\bweit\b",
                   r"\b(bangalore|bengaluru|mumbai|pune|delhi|gurgaon|gurugram|noida|hyderabad|chennai|kolkata|"
                   r"berlin|munich|münchen|hamburg|frankfurt|germany|deutschland|london|usa|us|uk|abroad)\b")
PAY_SELF = rx(r"\bunpaid\b", r"\bunbezahlt\b", r"\b(pay|salary|stipend|ctc|package|gehalt)\b.{0,20}\b(too )?(low|less|kam|niedrig|little)\b",
              r"\bunderpaid\b", r"\bpaisa\b.{0,15}\bkam\b", r"\bkam salary\b", r"\bkam (paisa|paise|stipend)\b",
              r"\bsalary (isn'?t|not|is not) (mentioned|listed|given)\b", r"\bno salary\b", r"\bbelow what i (make|earn)\b",
              r"\bzu wenig\b.{0,15}(geld|gehalt)\b")
PAY_WORD = rx(r"\bpay\b", r"\bpaid\b", r"\bsalary\b", r"\bstipend\b", r"\bctc\b", r"\blpa\b", r"\bpackage\b",
              r"\bpaisa\b", r"\bpaise\b", r"\bmoney\b", r"\bgehalt\b", r"\bbezahl\w*\b", r"\bverdienst\b",
              r"\bcompensation\b", r"\b\d+(\.\d+)?\s*(k|lpa|lakh|lakhs|l)\b", r"[₹€$]\s*\d")

# entity helpers
PAY_AMOUNT = re.compile(r"([₹€$])?\s*(\d+(?:[.,]\d+)?)\s*(k|lpa|lakh|lakhs|l|€|eur|euro)?\b", re.I)
LEVEL_UP = rx(r"\btoo senior\b", r"\b\d+\s*\+?\s*(years|yrs|saal|jahre)\b", r"\bnot there yet\b", r"\bitna experience\b",
              r"\bexperience nahi\b", r"\bzu senior\b", r"\bnicht genug\b", r"\bberufserfahrung\b", r"\bstill in\b",
              r"\bunder-?qualified\b", r"\bmore experience\b", r"\blead\b", r"\bsenior\b(?!.*\bchahiye\b)")
LEVEL_DOWN = rx(r"\btoo junior\b", r"\bover-?qualified\b", r"\bintern(ship)?\b", r"\bfresher\b", r"\btrainee\b",
                r"\bfull[- ]?time\b", r"\bzu junior\b", r"\bsenior role chahiye\b", r"\bnot junior\b")
REMOTE_ONLY = rx(r"\b(only|just|sirf|nur) (looking for )?remote\b", r"\bremote only\b", r"\bkein büro\b",
                 r"\bremote chahiye\b")
PLACE = re.compile(r"\b(bangalore|bengaluru|mumbai|pune|delhi|gurgaon|gurugram|noida|hyderabad|chennai|kolkata|berlin|"
                   r"munich|münchen|hamburg|frankfurt|germany|deutschland|london|usa|uk)\b", re.I)
ARCH_HINT = rx(r"\b(front-?end|back-?end|full-?stack|sales|marketing|qa|testing|support|data entry|data science|"
               r"data scientist|ml|machine learning|ai|android|ios|java|sap|devops|vertrieb\w*|design|hr|finance)\b")
