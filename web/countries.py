"""Countries offered in the setup form (ISO 3166 alpha-2 -> name): the job markets the corpus covers best first."""
TOP = ["US", "IN", "GB", "DE", "CA", "FR", "NL", "PL", "SG", "AU", "IE", "ES"]
NAMES = {
    "US": "United States", "IN": "India", "GB": "United Kingdom", "DE": "Germany", "CA": "Canada", "FR": "France",
    "NL": "Netherlands", "PL": "Poland", "SG": "Singapore", "AU": "Australia", "IE": "Ireland", "ES": "Spain",
    "AE": "United Arab Emirates", "AR": "Argentina", "AT": "Austria", "BD": "Bangladesh", "BE": "Belgium",
    "BG": "Bulgaria", "BR": "Brazil", "CH": "Switzerland", "CL": "Chile", "CN": "China", "CO": "Colombia",
    "CZ": "Czechia", "DK": "Denmark", "EE": "Estonia", "EG": "Egypt", "FI": "Finland", "GR": "Greece",
    "HK": "Hong Kong", "HR": "Croatia", "HU": "Hungary", "ID": "Indonesia", "IL": "Israel", "IT": "Italy",
    "JP": "Japan", "KE": "Kenya", "KR": "South Korea", "LK": "Sri Lanka", "LT": "Lithuania", "LU": "Luxembourg",
    "LV": "Latvia", "MX": "Mexico", "MY": "Malaysia", "NG": "Nigeria", "NO": "Norway", "NZ": "New Zealand",
    "PE": "Peru", "PH": "Philippines", "PK": "Pakistan", "PT": "Portugal", "QA": "Qatar", "RO": "Romania",
    "RS": "Serbia", "RU": "Russia", "SA": "Saudi Arabia", "SE": "Sweden", "SI": "Slovenia", "SK": "Slovakia",
    "TH": "Thailand", "TR": "Türkiye", "TW": "Taiwan", "UA": "Ukraine", "VN": "Vietnam", "ZA": "South Africa",
}
# every other ISO 3166 country, by its English name (the setup list must not limit where a user can be based)
from ml.slices.daily_match.iso_countries import ISO2_NAME as _ALL  # noqa: E402

for _c, _n in _ALL.items():
    NAMES.setdefault(_c, _n)
NAMES.pop("AQ", None)                                         # Antarctica: nobody is based there
CURRENCY = {"US": "USD", "IN": "INR", "GB": "GBP", "CA": "CAD", "AU": "AUD", "SG": "SGD", "CH": "CHF", "JP": "JPY",
            "AE": "AED", "PL": "PLN", "SE": "SEK", "NO": "NOK", "DK": "DKK", "BR": "BRL", "MX": "MXN", "ZA": "ZAR",
            "NZ": "NZD", "MY": "MYR", "PH": "PHP", "ID": "IDR", "CZ": "CZK", "HU": "HUF", "RO": "RON", "TR": "TRY",
            "IL": "ILS", "SA": "SAR", "QA": "QAR", "KR": "KRW", "CN": "CNY", "HK": "HKD", "TW": "TWD", "TH": "THB",
            "VN": "VND", "PK": "PKR", "BD": "BDT", "LK": "LKR", "NG": "NGN", "KE": "KES", "EG": "EGP", "UA": "UAH",
            "RU": "RUB", "AR": "ARS", "CL": "CLP", "CO": "COP", "PE": "PEN", "BG": "BGN"}   # euro area -> EUR


def currency_of(code: str | None) -> str:
    if not code:
        return "USD"
    return CURRENCY.get(code, "EUR" if code in EURO else "USD")


EURO = {"DE", "FR", "NL", "IE", "ES", "IT", "PT", "BE", "AT", "FI", "GR", "SK", "SI", "EE", "LV", "LT", "LU", "HR"}
