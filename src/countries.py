"""Authoritative 195-country registry and similar-flag metadata for GlobalFlag AI.

Scope:
- 193 United Nations Member States
- 2 United Nations General Assembly Permanent Observer States:
  - Holy See (Vatican City) [va]
  - State of Palestine [ps]

Special Cases & Documented Decisions:
1. Disputed or partially recognized territories (e.g., Taiwan, Kosovo, Western Sahara,
   Northern Cyprus, Abkhazia, South Ossetia) are excluded from the 195-country baseline
   to keep the label set strictly aligned with UN-recognized sovereign states.
2. Non-rectangular / square national flags:
   - Nepal [np]: double-pennant shape (usually rendered on a transparent/solid canvas).
   - Switzerland [ch] and Holy See / Vatican City [va]: 1:1 square aspect ratio.
   Preprocessing preserves aspect ratio via padding rather than distorting shapes.
3. Historical / variant flags:
   - Afghanistan [af]: Wikimedia Commons and real-world photos may include both the
     tricolor Islamic Republic flag and newer variants; dataset curation labels
     available sovereign national variants under [af] and documents shortages.
   - Honduras [hn] changed its turquoise-blue shade in 2022; both shades appear in photos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CountryInfo:
    code: str
    name: str
    aliases: Tuple[str, ...] = ()
    status: str = "UN Member State"


COUNTRIES: List[CountryInfo] = [
    CountryInfo("af", "Afghanistan"),
    CountryInfo("al", "Albania"),
    CountryInfo("dz", "Algeria"),
    CountryInfo("ad", "Andorra"),
    CountryInfo("ao", "Angola"),
    CountryInfo("ag", "Antigua and Barbuda"),
    CountryInfo("ar", "Argentina"),
    CountryInfo("am", "Armenia"),
    CountryInfo("au", "Australia"),
    CountryInfo("at", "Austria"),
    CountryInfo("az", "Azerbaijan"),
    CountryInfo("bs", "Bahamas", ("The Bahamas",)),
    CountryInfo("bh", "Bahrain"),
    CountryInfo("bd", "Bangladesh"),
    CountryInfo("bb", "Barbados"),
    CountryInfo("by", "Belarus"),
    CountryInfo("be", "Belgium"),
    CountryInfo("bz", "Belize"),
    CountryInfo("bj", "Benin"),
    CountryInfo("bt", "Bhutan"),
    CountryInfo("bo", "Bolivia"),
    CountryInfo("ba", "Bosnia and Herzegovina"),
    CountryInfo("bw", "Botswana"),
    CountryInfo("br", "Brazil"),
    CountryInfo("bn", "Brunei", ("Brunei Darussalam",)),
    CountryInfo("bg", "Bulgaria"),
    CountryInfo("bf", "Burkina Faso"),
    CountryInfo("bi", "Burundi"),
    CountryInfo("cv", "Cabo Verde", ("Cape Verde",)),
    CountryInfo("kh", "Cambodia"),
    CountryInfo("cm", "Cameroon"),
    CountryInfo("ca", "Canada"),
    CountryInfo("cf", "Central African Republic"),
    CountryInfo("td", "Chad"),
    CountryInfo("cl", "Chile"),
    CountryInfo("cn", "China", ("People's Republic of China",)),
    CountryInfo("co", "Colombia"),
    CountryInfo("km", "Comoros"),
    CountryInfo("cg", "Republic of the Congo", ("Congo-Brazzaville", "Congo")),
    CountryInfo("cd", "Democratic Republic of the Congo", ("DR Congo", "Congo-Kinshasa")),
    CountryInfo("cr", "Costa Rica"),
    CountryInfo("ci", "Côte d'Ivoire", ("Ivory Coast", "Cote d'Ivoire")),
    CountryInfo("hr", "Croatia"),
    CountryInfo("cu", "Cuba"),
    CountryInfo("cy", "Cyprus"),
    CountryInfo("cz", "Czechia", ("Czech Republic",)),
    CountryInfo("dk", "Denmark"),
    CountryInfo("dj", "Djibouti"),
    CountryInfo("dm", "Dominica"),
    CountryInfo("do", "Dominican Republic"),
    CountryInfo("ec", "Ecuador"),
    CountryInfo("eg", "Egypt"),
    CountryInfo("sv", "El Salvador"),
    CountryInfo("gq", "Equatorial Guinea"),
    CountryInfo("er", "Eritrea"),
    CountryInfo("ee", "Estonia"),
    CountryInfo("sz", "Eswatini", ("Swaziland",)),
    CountryInfo("et", "Ethiopia"),
    CountryInfo("fj", "Fiji"),
    CountryInfo("fi", "Finland"),
    CountryInfo("fr", "France"),
    CountryInfo("ga", "Gabon"),
    CountryInfo("gm", "Gambia", ("The Gambia",)),
    CountryInfo("ge", "Georgia"),
    CountryInfo("de", "Germany"),
    CountryInfo("gh", "Ghana"),
    CountryInfo("gr", "Greece"),
    CountryInfo("gd", "Grenada"),
    CountryInfo("gt", "Guatemala"),
    CountryInfo("gn", "Guinea"),
    CountryInfo("gw", "Guinea-Bissau"),
    CountryInfo("gy", "Guyana"),
    CountryInfo("ht", "Haiti"),
    CountryInfo("va", "Holy See", ("Vatican City",), status="UN Observer State"),
    CountryInfo("hn", "Honduras"),
    CountryInfo("hu", "Hungary"),
    CountryInfo("is", "Iceland"),
    CountryInfo("in", "India"),
    CountryInfo("id", "Indonesia"),
    CountryInfo("ir", "Iran"),
    CountryInfo("iq", "Iraq"),
    CountryInfo("ie", "Ireland"),
    CountryInfo("il", "Israel"),
    CountryInfo("it", "Italy"),
    CountryInfo("jm", "Jamaica"),
    CountryInfo("jp", "Japan"),
    CountryInfo("jo", "Jordan"),
    CountryInfo("kz", "Kazakhstan"),
    CountryInfo("ke", "Kenya"),
    CountryInfo("ki", "Kiribati"),
    CountryInfo("kp", "North Korea", ("Democratic People's Republic of Korea",)),
    CountryInfo("kr", "South Korea", ("Republic of Korea",)),
    CountryInfo("kw", "Kuwait"),
    CountryInfo("kg", "Kyrgyzstan"),
    CountryInfo("la", "Laos", ("Lao People's Democratic Republic",)),
    CountryInfo("lv", "Latvia"),
    CountryInfo("lb", "Lebanon"),
    CountryInfo("ls", "Lesotho"),
    CountryInfo("lr", "Liberia"),
    CountryInfo("ly", "Libya"),
    CountryInfo("li", "Liechtenstein"),
    CountryInfo("lt", "Lithuania"),
    CountryInfo("lu", "Luxembourg"),
    CountryInfo("mg", "Madagascar"),
    CountryInfo("mw", "Malawi"),
    CountryInfo("my", "Malaysia"),
    CountryInfo("mv", "Maldives"),
    CountryInfo("ml", "Mali"),
    CountryInfo("mt", "Malta"),
    CountryInfo("mh", "Marshall Islands"),
    CountryInfo("mr", "Mauritania"),
    CountryInfo("mu", "Mauritius"),
    CountryInfo("mx", "Mexico"),
    CountryInfo("fm", "Micronesia", ("Federated States of Micronesia",)),
    CountryInfo("md", "Moldova"),
    CountryInfo("mc", "Monaco"),
    CountryInfo("mn", "Mongolia"),
    CountryInfo("me", "Montenegro"),
    CountryInfo("ma", "Morocco"),
    CountryInfo("mz", "Mozambique"),
    CountryInfo("mm", "Myanmar", ("Burma",)),
    CountryInfo("na", "Namibia"),
    CountryInfo("nr", "Nauru"),
    CountryInfo("np", "Nepal"),
    CountryInfo("nl", "Netherlands", ("The Netherlands",)),
    CountryInfo("nz", "New Zealand"),
    CountryInfo("ni", "Nicaragua"),
    CountryInfo("ne", "Niger"),
    CountryInfo("ng", "Nigeria"),
    CountryInfo("mk", "North Macedonia"),
    CountryInfo("no", "Norway"),
    CountryInfo("om", "Oman"),
    CountryInfo("pk", "Pakistan"),
    CountryInfo("pw", "Palau"),
    CountryInfo("ps", "Palestine", ("State of Palestine",), status="UN Observer State"),
    CountryInfo("pa", "Panama"),
    CountryInfo("pg", "Papua New Guinea"),
    CountryInfo("py", "Paraguay"),
    CountryInfo("pe", "Peru"),
    CountryInfo("ph", "Philippines"),
    CountryInfo("pl", "Poland"),
    CountryInfo("pt", "Portugal"),
    CountryInfo("qa", "Qatar"),
    CountryInfo("ro", "Romania"),
    CountryInfo("ru", "Russia", ("Russian Federation",)),
    CountryInfo("rw", "Rwanda"),
    CountryInfo("kn", "Saint Kitts and Nevis"),
    CountryInfo("lc", "Saint Lucia"),
    CountryInfo("vc", "Saint Vincent and the Grenadines"),
    CountryInfo("ws", "Samoa"),
    CountryInfo("sm", "San Marino"),
    CountryInfo("st", "São Tomé and Príncipe", ("Sao Tome and Principe",)),
    CountryInfo("sa", "Saudi Arabia"),
    CountryInfo("sn", "Senegal"),
    CountryInfo("rs", "Serbia"),
    CountryInfo("sc", "Seychelles"),
    CountryInfo("sl", "Sierra Leone"),
    CountryInfo("sg", "Singapore"),
    CountryInfo("sk", "Slovakia"),
    CountryInfo("si", "Slovenia"),
    CountryInfo("sb", "Solomon Islands"),
    CountryInfo("so", "Somalia"),
    CountryInfo("za", "South Africa"),
    CountryInfo("ss", "South Sudan"),
    CountryInfo("es", "Spain"),
    CountryInfo("lk", "Sri Lanka"),
    CountryInfo("sd", "Sudan"),
    CountryInfo("sr", "Suriname"),
    CountryInfo("se", "Sweden"),
    CountryInfo("ch", "Switzerland"),
    CountryInfo("sy", "Syria", ("Syrian Arab Republic",)),
    CountryInfo("tj", "Tajikistan"),
    CountryInfo("tz", "Tanzania"),
    CountryInfo("th", "Thailand"),
    CountryInfo("tl", "Timor-Leste", ("East Timor",)),
    CountryInfo("tg", "Togo"),
    CountryInfo("to", "Tonga"),
    CountryInfo("tt", "Trinidad and Tobago"),
    CountryInfo("tn", "Tunisia"),
    CountryInfo("tr", "Turkey", ("Türkiye", "Turkiye")),
    CountryInfo("tm", "Turkmenistan"),
    CountryInfo("tv", "Tuvalu"),
    CountryInfo("ug", "Uganda"),
    CountryInfo("ua", "Ukraine"),
    CountryInfo("ae", "United Arab Emirates"),
    CountryInfo("gb", "United Kingdom", ("UK", "Great Britain")),
    CountryInfo("us", "United States", ("United States of America", "USA")),
    CountryInfo("uy", "Uruguay"),
    CountryInfo("uz", "Uzbekistan"),
    CountryInfo("vu", "Vanuatu"),
    CountryInfo("ve", "Venezuela"),
    CountryInfo("vn", "Vietnam", ("Viet Nam",)),
    CountryInfo("ye", "Yemen"),
    CountryInfo("zm", "Zambia"),
    CountryInfo("zw", "Zimbabwe"),
]

# The 20 visually similar national flag groups requiring multi-feature verification
SIMILAR_FLAG_GROUPS: List[Tuple[str, ...]] = [
    ("td", "ro"),                  # 1. Chad vs Romania
    ("id", "mc"),                  # 2. Indonesia vs Monaco
    ("nl", "lu"),                  # 3. Netherlands vs Luxembourg
    ("td", "ro", "ad", "md"),      # 4. Chad, Romania, Andorra, Moldova
    ("ml", "sn"),                  # 5. Mali vs Senegal
    ("it", "mx"),                  # 6. Italy vs Mexico
    ("au", "nz"),                  # 7. Australia vs New Zealand
    ("bo", "gh"),                  # 8. Bolivia vs Ghana
    ("in", "ne"),                  # 9. India vs Niger
    ("bh", "qa"),                  # 10. Bahrain vs Qatar
    ("ru", "si", "sk"),            # 11. Russia, Slovenia, Slovakia
    ("co", "ec", "ve"),            # 12. Colombia, Ecuador, Venezuela
    ("sv", "hn", "ni"),            # 13. El Salvador, Honduras, Nicaragua
    ("eg", "iq", "ye"),            # 14. Egypt, Iraq, Yemen
    ("jo", "ps"),                  # 15. Jordan vs Palestine
    ("us", "lr"),                  # 16. United States vs Liberia
    ("hu", "tj"),                  # 17. Hungary vs Tajikistan
    ("ht", "li"),                  # 18. Haiti vs Liechtenstein
    ("hr", "py"),                  # 19. Croatia vs Paraguay
    ("cr", "th"),                  # 20. Costa Rica vs Thailand
]

# Visually similar flag pairs/groups requiring dedicated curation and evaluation
SIMILAR_FLAG_PAIRS: List[Tuple[str, str]] = [
    ("us", "lr"),   # United States vs Liberia
    ("us", "my"),   # United States vs Malaysia
    ("lr", "my"),   # Liberia vs Malaysia
    ("au", "nz"),   # Australia vs New Zealand
    ("td", "ro"),   # Chad vs Romania
    ("td", "ad"),   # Chad vs Andorra
    ("td", "md"),   # Chad vs Moldova
    ("ro", "ad"),   # Romania vs Andorra
    ("ro", "md"),   # Romania vs Moldova
    ("ad", "md"),   # Andorra vs Moldova
    ("id", "mc"),   # Indonesia vs Monaco
    ("id", "pl"),   # Indonesia vs Poland (inverted bicolor)
    ("mc", "pl"),   # Monaco vs Poland
    ("ie", "ci"),   # Ireland vs Côte d'Ivoire (mirrored tricolor)
    ("nl", "lu"),   # Netherlands vs Luxembourg
    ("ru", "sk"),   # Russia vs Slovakia
    ("ru", "si"),   # Russia vs Slovenia
    ("si", "sk"),   # Slovenia vs Slovakia
    ("ml", "sn"),   # Mali vs Senegal
    ("ml", "gn"),   # Mali vs Guinea
    ("it", "mx"),   # Italy vs Mexico
    ("bo", "gh"),   # Bolivia vs Ghana
    ("in", "ne"),   # India vs Niger
    ("bh", "qa"),   # Bahrain vs Qatar
    ("no", "is"),   # Norway vs Iceland
    ("co", "ec"),   # Colombia vs Ecuador
    ("co", "ve"),   # Colombia vs Venezuela
    ("ec", "ve"),   # Ecuador vs Venezuela
    ("sv", "hn"),   # El Salvador vs Honduras
    ("sv", "ni"),   # El Salvador vs Nicaragua
    ("hn", "ni"),   # Honduras vs Nicaragua
    ("eg", "iq"),   # Egypt vs Iraq
    ("eg", "ye"),   # Egypt vs Yemen
    ("iq", "ye"),   # Iraq vs Yemen
    ("jo", "ps"),   # Jordan vs Palestine
    ("hu", "tj"),   # Hungary vs Tajikistan
    ("ht", "li"),   # Haiti vs Liechtenstein
    ("hr", "py"),   # Croatia vs Paraguay
    ("cr", "th"),   # Costa Rica vs Thailand
]


def get_country_by_code() -> Dict[str, CountryInfo]:
    """Return a mapping from lowercase ISO-2 code to CountryInfo."""
    return {c.code: c for c in COUNTRIES}


def get_folder_name(country: CountryInfo) -> str:
    """Return canonical folder/class key, e.g. 'fr_france'."""
    slug = (
        country.name.lower()
        .replace("ô", "o")
        .replace("ã", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("'", "")
        .replace(" ", "_")
        .replace("-", "_")
    )
    return f"{country.code}_{slug}"


def get_folder_to_country() -> Dict[str, CountryInfo]:
    """Return mapping from canonical class folder name to CountryInfo."""
    return {get_folder_name(c): c for c in COUNTRIES}


def is_similar_pair(code_a: str, code_b: str) -> bool:
    """Return True if two country ISO-2 codes form a known visually similar flag pair."""
    pair = {code_a.lower(), code_b.lower()}
    return any(set(p) == pair for p in SIMILAR_FLAG_PAIRS)


def get_similar_group_members(code: str) -> List[str]:
    """Return all distinct peer codes sharing any 20-group or pair with `code`."""
    c = (code or "").lower()
    peers = []
    seen = {c}
    for grp in SIMILAR_FLAG_GROUPS:
        if c in grp:
            for item in grp:
                if item not in seen:
                    seen.add(item)
                    peers.append(item)
    for a, b in SIMILAR_FLAG_PAIRS:
        if a == c and b not in seen:
            seen.add(b)
            peers.append(b)
        elif b == c and a not in seen:
            seen.add(a)
            peers.append(a)
    return peers
