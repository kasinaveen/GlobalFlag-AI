"""Authoritative 195-country registry and similar-flag metadata for GlobalFlag AI.

Scope:
- 193 United Nations Member States
- 2 United Nations General Assembly Permanent Observer States:
  - Holy See (Vatican City) [va]
  - State of Palestine [ps]
- 45 additional distinct territories, constituent countries, crown dependencies,
  autonomous regions, SARs, and documented regional/proposed flags (total 240 CNN classes)
- 3 territories without distinct official flags tracked in metadata only (mapped to
  administering state: Bouvet Island -> Norway, Heard Island and McDonald Islands ->
  Australia, Svalbard and Jan Mayen -> Norway)

Special Cases & Documented Decisions:
1. Territories without distinct official flags (bv, hm, sj) exclusively use the flag of
   their administering sovereign state (Norway / Australia) and are NOT added as
   separate CNN classes, preventing unresolvable class collisions.
2. Unofficial, local, proposed, or historical regional flags (e.g., Northern Ireland's
   historical Ulster Banner, Antarctica's proposed Graham Bartram design, and local
   flags for French overseas territories) are explicitly labeled with their accurate
   flag_status rather than being misrepresented as currently official national flags.
3. Non-rectangular / square national flags:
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
    flag_status: str = "Official National Flag"


# Territories without distinct official flags (never trained as separate CNN classes)
TERRITORIES_SHARING_PARENT_FLAG: List[Dict[str, str]] = [
    {
        "code": "bv",
        "name": "Bouvet Island",
        "parent_code": "no",
        "parent_country": "Norway",
        "note": "Uninhabited Norwegian dependency with no distinct official flag; uses the flag of Norway.",
    },
    {
        "code": "hm",
        "name": "Heard Island and McDonald Islands",
        "parent_code": "au",
        "parent_country": "Australia",
        "note": "Uninhabited Australian external territory with no distinct official flag; uses the flag of Australia.",
    },
    {
        "code": "sj",
        "name": "Svalbard and Jan Mayen",
        "parent_code": "no",
        "parent_country": "Norway",
        "note": "Norwegian territory with no distinct official flag; uses the flag of Norway.",
    },
]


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
    # --- 45 Additional Distinct Regions, Territories, Crown Dependencies & Constituent Nations ---
    CountryInfo("ai", "Anguilla", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("aq", "Antarctica", status="Antarctic Region", flag_status="Unofficial Proposed Flag (Graham Bartram)"),
    CountryInfo("as", "American Samoa", status="US Unincorporated Territory", flag_status="Official Territorial Flag"),
    CountryInfo("aw", "Aruba", status="Constituent Country (Netherlands)", flag_status="Official Territorial Flag"),
    CountryInfo("ax", "Åland Islands", ("Aland Islands",), status="Autonomous Region of Finland", flag_status="Official Regional Flag"),
    CountryInfo("bl", "Saint Barthélemy", ("Saint Barthelemy",), status="French Overseas Collectivity", flag_status="Documented Local / Unofficial Flag"),
    CountryInfo("bm", "Bermuda", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("bq-bo", "Bonaire", status="Special Municipality of the Netherlands", flag_status="Official Island Flag"),
    CountryInfo("cc", "Cocos Islands", ("Cocos (Keeling) Islands",), status="Australian External Territory", flag_status="Official Territorial Flag"),
    CountryInfo("ck", "Cook Islands", status="Associated State of New Zealand", flag_status="Official National Flag"),
    CountryInfo("cw", "Curaçao", ("Curacao",), status="Constituent Country (Netherlands)", flag_status="Official Territorial Flag"),
    CountryInfo("cx", "Christmas Island", status="Australian External Territory", flag_status="Official Territorial Flag"),
    CountryInfo("eh", "Western Sahara", ("Sahrawi Arab Democratic Republic",), status="Disputed / Partially Recognized Territory", flag_status="SADR Territorial Flag"),
    CountryInfo("fk", "Falkland Islands", ("Falkland Islands (Malvinas)",), status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("fo", "Faroe Islands", status="Autonomous Territory (Denmark)", flag_status="Official Territorial Flag"),
    CountryInfo("gb-eng", "England", status="Constituent Country (United Kingdom)", flag_status="Official National Flag (St George's Cross)"),
    CountryInfo("gb-nir", "Northern Ireland", status="Constituent Country (United Kingdom)", flag_status="Historical Regional Flag (Ulster Banner, 1953-1972; no current official regional flag)"),
    CountryInfo("gb-sct", "Scotland", status="Constituent Country (United Kingdom)", flag_status="Official National Flag (Saltire)"),
    CountryInfo("gb-wls", "Wales", status="Constituent Country (United Kingdom)", flag_status="Official National Flag (Red Dragon)"),
    CountryInfo("gf", "French Guiana", status="French Overseas Department and Region", flag_status="Documented Local / Unofficial Flag"),
    CountryInfo("gg", "Guernsey", status="British Crown Dependency", flag_status="Official Bailiwick Flag"),
    CountryInfo("gi", "Gibraltar", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("gl", "Greenland", status="Autonomous Territory (Denmark)", flag_status="Official Territorial Flag"),
    CountryInfo("gp", "Guadeloupe", status="French Overseas Department and Region", flag_status="Documented Local / Unofficial Flag"),
    CountryInfo("gs", "South Georgia", ("South Georgia and the South Sandwich Islands",), status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("gu", "Guam", status="US Unincorporated Territory", flag_status="Official Territorial Flag"),
    CountryInfo("hk", "Hong Kong", ("Hong Kong SAR",), status="Special Administrative Region of China", flag_status="Official Regional Flag"),
    CountryInfo("im", "Isle of Man", status="British Crown Dependency", flag_status="Official Dependency Flag"),
    CountryInfo("io", "British Indian Ocean Territory", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("je", "Jersey", status="British Crown Dependency", flag_status="Official Bailiwick Flag"),
    CountryInfo("ky", "Cayman Islands", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("mf", "Saint Martin", ("Collectivity of Saint Martin",), status="French Overseas Collectivity", flag_status="Documented Local / Unofficial Flag"),
    CountryInfo("mo", "Macao", ("Macau", "Macao SAR"), status="Special Administrative Region of China", flag_status="Official Regional Flag"),
    CountryInfo("mp", "Northern Mariana Islands", status="US Commonwealth Territory", flag_status="Official Territorial Flag"),
    CountryInfo("mq", "Martinique", status="French Overseas Collectivity", flag_status="Official Territorial Flag (Ipseite, adopted 2023)"),
    CountryInfo("ms", "Montserrat", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("nc", "New Caledonia", status="French Special Collectivity", flag_status="Co-Official Regional Flag (Kanaky)"),
    CountryInfo("nf", "Norfolk Island", status="Australian External Territory", flag_status="Official Territorial Flag"),
    CountryInfo("nu", "Niue", status="Associated State of New Zealand", flag_status="Official National Flag"),
    CountryInfo("pf", "French Polynesia", status="French Overseas Collectivity", flag_status="Official Territorial Flag"),
    CountryInfo("pm", "Saint Pierre and Miquelon", status="French Overseas Collectivity", flag_status="Documented Local / Unofficial Flag"),
    CountryInfo("pn", "Pitcairn Islands", status="British Overseas Territory", flag_status="Official Territorial Flag"),
    CountryInfo("pr", "Puerto Rico", status="US Unincorporated Territory", flag_status="Official Territorial Flag"),
    CountryInfo("re", "Réunion", ("Reunion",), status="French Overseas Department and Region", flag_status="Documented Local / Unofficial Flag (Lo Maveli)"),
    CountryInfo("sh", "Saint Helena", ("Saint Helena, Ascension and Tristan da Cunha",), status="British Overseas Territory", flag_status="Official Territorial Flag"),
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
    # --- Territory & Regional Similar-Flag Pairs ---
    ("lv", "at"),   # Latvia vs Austria
    ("pr", "cu"),   # Puerto Rico vs Cuba
    ("gb-eng", "ge"), ("gb-eng", "gg"), ("ge", "gg"),
    ("fo", "no"), ("fo", "is"), ("ax", "se"), ("ax", "fi"), ("ax", "fo"), ("fo", "ax"),
    ("nf", "ng"),   # Norfolk Island vs Nigeria
    ("hk", "mo"), ("hk", "cn"), ("mo", "cn"),
    ("kp", "kr"),   # North Korea vs South Korea
    ("eh", "ps"), ("eh", "jo"), ("eh", "sd"),
    ("gl", "id"), ("gl", "mc"), ("gl", "pl"),
    ("aw", "cw"), ("aw", "bq-bo"), ("cw", "bq-bo"),
    ("ai", "fk"), ("ai", "gs"), ("ai", "ky"), ("ai", "ms"), ("ai", "pn"), ("ai", "sh"),
    ("fk", "gs"), ("fk", "ky"), ("fk", "ms"), ("fk", "pn"), ("fk", "sh"),
    ("gs", "ky"), ("gs", "ms"), ("gs", "pn"), ("gs", "sh"),
    ("ky", "ms"), ("ky", "pn"), ("ky", "sh"),
    ("ms", "pn"), ("ms", "sh"), ("pn", "sh"),
    ("au", "nz"), ("au", "fk"), ("au", "ky"), ("au", "ms"), ("au", "ai"), ("au", "gs"), ("au", "pn"), ("au", "sh"), ("au", "ck"),
    ("nz", "fk"), ("nz", "ky"), ("nz", "ms"), ("nz", "ai"), ("nz", "gs"), ("nz", "pn"), ("nz", "sh"), ("nz", "ck"),
    ("gb", "bm"), ("gb", "fk"), ("gb", "ai"), ("gb", "ky"), ("gb", "ms"), ("gb", "io"), ("gb", "nu"), ("gb", "ck"), ("gb", "gb-nir"),
    ("as", "gu"), ("as", "mp"), ("gu", "mp"),
    ("bl", "mf"),
]

EXTENDED_SIMILAR_FLAG_GROUPS: List[Tuple[str, ...]] = [
    ("lv", "at"),
    ("pr", "cu"),
    ("gb-eng", "gg", "ge"),
    ("fo", "no", "is", "ax"),
    ("nf", "ng"),
    ("hk", "mo"),
    ("kp", "kr"),
    ("eh", "ps", "jo", "sd"),
    ("gl", "id", "mc", "pl"),
    ("aw", "cw", "bq-bo"),
    ("ai", "bm", "ck", "fk", "gs", "io", "ky", "ms", "nu", "pn", "sh", "au", "nz"),
    ("as", "gu", "mp"),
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
        .replace("å", "a")
        .replace("ç", "c")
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
    """Return all distinct peer codes sharing any 20-group, extended group, or pair with `code`."""
    c = (code or "").lower()
    peers = []
    seen = {c}
    for grp in (*SIMILAR_FLAG_GROUPS, *EXTENDED_SIMILAR_FLAG_GROUPS):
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


def get_parent_territory_notes(code: str) -> List[Dict[str, str]]:
    """Return metadata for any territories without distinct flags that use `code`'s flag."""
    c = (code or "").lower()
    return [t for t in TERRITORIES_SHARING_PARENT_FLAG if t["parent_code"] == c]
