"""Ограниченный явный сбор официальных источников. Никогда не вызывается inference."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, quote
from urllib.request import Request, urlopen

from .integrity import normalize_name, sha256_file
from .storage import atomic_json

ALLOWED_HOSTS = {
    "api.fda.gov",
    "open.fda.gov",
    "clinicaltrials.gov",
    "www.nlm.nih.gov",
    "pubchem.ncbi.nlm.nih.gov",
    "www.who.int",
    "www.pmda.go.jp",
    "www.nmpa.gov.cn",
    "datasearch.nmpa.gov.cn",
    "www.cde.org.cn",
    "minzdrav.gov.ru",
    "grls.rosminzdrav.ru",
}
SOURCE_POLICIES = [
    dict(
        source="openFDA",
        url="https://open.fda.gov/terms/",
        access="public_drugsfda_API",
        documentation="https://open.fda.gov/apis/authentication/",
        limit="240/min; 1000/day per IP without key",
        use="CC0 generally; third-party exceptions; drug data only, no GMDN",
        status="official_policy_checked",
    ),
    dict(
        source="PubChem",
        url="https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/programmatic-access.md",
        access="PUG REST",
        limit="at most 5 requests/s; dynamic throttling and 503",
        use="aggregated source assertions; synonym membership alone is not primary identity evidence",
        status="official_policy_checked",
    ),
    dict(
        source="ClinicalTrials.gov",
        url="https://clinicaltrials.gov/about-site/terms-conditions",
        documentation="https://www.nlm.nih.gov/pubs/techbull/ja25/ja25_clinical_trials_screen-scraping.html",
        access="API v2; no screen scraping",
        limit="pilot self-limit 1 request/s; formal rate limit not verified",
        use="attribute records; sponsor-submitted claims not independent regulatory identity",
        status="official_access_documentation_checked_terms_JS_rendering_limited",
    ),
    dict(
        source="WHO INN",
        url="https://www.who.int/teams/health-product-and-policy-standards/inn",
        access="public proposed/recommended lists; INNHub authorized access only",
        limit="no bulk access",
        use="list rights need checking per publication; INNHub not accessed",
        status="public_access_checked_no_pilot_identity_records",
    ),
    dict(
        source="PMDA",
        url="https://www.pmda.go.jp/english/0013.html",
        access="public pages and product documents",
        use="follow source attribution and exceptions in website policy",
        limit="no documented public API verified",
        status="policy_checked_manual_product_review_needed",
    ),
    dict(
        source="NMPA",
        url="https://www.nmpa.gov.cn/hudong/wzhshm/index.html",
        documentation="https://datasearch.nmpa.gov.cn/datasearch/search-help.html",
        access="public search",
        use="copyright restrictions; no bulk or undocumented API",
        limit="no CAPTCHA/access bypass",
        status="search_help_checked_no_automated_product_collection",
    ),
    dict(
        source="CDE",
        url="https://www.cde.org.cn/",
        access="public website",
        use="automated access/license not verified",
        limit="no collection without documented access",
        status="access_not_verified_no_collection",
    ),
    dict(
        source="ГРЛС",
        url="https://minzdrav.gov.ru/opendata/7707778246-grls",
        access="official open-data passport",
        use="passport describes historical export; current bulk license/API not verified",
        limit="no entire CSV download, no CAPTCHA bypass",
        status="passport_checked_no_current_product_collection",
    ),
]


class PilotClient:
    def __init__(self, folder, enabled=False, max_requests=120):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.max_requests = max_requests
        self.calls = 0
        self.last = 0.0
        self.failures = {}

    def fetch(self, url, source, kind="json"):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
            raise ValueError("Разрешены только официальные HTTPS hosts")
        key = hashlib.sha256(url.encode()).hexdigest()
        meta_path = self.folder / (key + ".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            blob = self.folder / meta["raw_file"]
            if sha256_file(blob) != meta["sha256"]:
                raise ValueError("Повреждён raw response")
            if meta["status"] == "received":
                return (
                    json.loads(blob.read_bytes())
                    if kind == "json"
                    else blob.read_text(encoding="utf-8", errors="replace")
                ), meta
            return None, meta
        if not self.enabled:
            raise FileNotFoundError("Для сети явно укажите --fetch; отсутствует " + url)
        if (
            len(list(self.folder.glob("*.json"))) >= self.max_requests
            or self.failures.get(source, 0) >= 3
        ):
            return None, dict(
                status="not_requested_budget_or_source_failures", url=url, source=source
            )
        time.sleep(max(0, 1 - (time.monotonic() - self.last)))
        self.calls += 1
        self.last = time.monotonic()
        now = datetime.now(timezone.utc).isoformat()
        meta = dict(
            url=url,
            source=source,
            retrieved_at=now,
            publication_date=None,
            record_id=key,
            evidence_field="raw_response",
            review_status="raw_received_not_identity_reviewed",
        )
        body = b""
        try:
            req = Request(
                url,
                headers={
                    "User-Agent": "PharmaSpotted-research-pilot/1.0",
                    "Accept": "application/json"
                    if kind == "json"
                    else "text/html,text/plain",
                },
            )
            with urlopen(req, timeout=25) as response:
                if urlsplit(response.url).hostname not in ALLOWED_HOSTS:
                    raise ValueError("Redirect outside official allowlist")
                body = response.read(5 * 1024 * 1024 + 1)
                if len(body) > 5 * 1024 * 1024:
                    raise ValueError("Pilot response exceeds 5 MiB cap")
                meta.update(
                    status="received",
                    http_status=response.status,
                    headers=dict(response.headers),
                )
                if kind == "json":
                    json.loads(body)
        except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
            if isinstance(exc, HTTPError):
                body = exc.read(65536)
            meta.update(
                status="failed", error=str(exc), http_status=getattr(exc, "code", None)
            )
            self.failures[source] = self.failures.get(source, 0) + 1
        blob = self.folder / (key + ".raw")
        temp = blob.with_suffix(".pending")
        temp.write_bytes(body)
        temp.replace(blob)
        meta.update(raw_file=blob.name, sha256=sha256_file(blob), bytes=len(body))
        atomic_json(meta_path, meta)
        print("D3", source, meta["status"], meta.get("bytes"), url[:125], flush=True)
        return (
            json.loads(body)
            if kind == "json"
            else body.decode("utf-8", errors="replace")
        ) if meta["status"] == "received" else None, meta


def collect_pilot(root, out, enabled=False):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out.parent / "freeze_manifest.json").exists():
        raise FileExistsError(
            "Датасет заморожен: используйте новый --output для новой версии"
        )
    client = PilotClient(out / "raw", enabled)
    atomic_json(out / "source_policies.json", SOURCE_POLICIES)
    docs = []
    for policy in SOURCE_POLICIES:
        if policy["source"] == "CDE":
            continue
        _, meta = client.fetch(policy["url"], policy["source"] + "_policy", "text")
        docs.append(meta)
    atomic_json(out / "policy_responses.json", docs)
    fda, meta = client.fetch(
        "https://api.fda.gov/drug/drugsfda.json?" + urlencode({"limit": 100}), "openFDA"
    )
    if not fda:
        atomic_json(
            out / "collection_summary.json",
            dict(
                status="blocked_FDA_response",
                network_requests=client.calls,
                failures=client.failures,
            ),
        )
        return
    # Ровно ограниченная страница, никакой пагинации по всему FDA.
    products = []
    ingredients = {}
    for app in fda.get("results", []):
        for pi, p in enumerate(app.get("products", [])):
            ais = p.get("active_ingredients", [])
            record = dict(
                source="openFDA",
                source_record_id=app["application_number"]
                + "/"
                + p.get("product_number", str(pi)),
                product=p,
                applicant=app.get("sponsor_name"),
                role="application_holder_not_developer_or_trial_sponsor",
                submissions=app.get("submissions", []),
                provenance={
                    **meta,
                    "evidence_field": "results[].products[].active_ingredients[].name",
                },
            )
            products.append(record)
            if len(ais) == 1:
                name = ais[0].get("name", "")
                if name:
                    ingredients.setdefault(name, []).append(record)
    atomic_json(out / "fda_products.json", products)
    # Молекулы для проверки определяются только полученной страницей и локальным exact справочником.
    import pandas as pd

    alias = pd.read_csv(root / "data/processed/aliases_clean.csv", dtype=str)
    lookup = alias.groupby("normalized_name").molecule_id.agg(list).to_dict()
    context = {
        x["chembl_id"]: x
        for x in (
            json.loads(line)
            for line in (out.parent / "chembl_context.jsonl").open(encoding="utf-8")
        )
    }
    candidates = []
    for ingredient in sorted(ingredients):
        ids = sorted(set(lookup.get(normalize_name(ingredient), [])))
        if len(ids) == 1 and context[ids[0]]["identity_metadata"]["full_inchikey"]:
            candidates.append((ingredient, ids[0]))
    verified = []
    crosswalk = []
    for ingredient, cid in candidates[:60]:
        prop, pm = client.fetch(
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + quote(ingredient, safe="")
            + "/property/InChIKey/JSON",
            "PubChem",
        )
        properties = (prop or {}).get("PropertyTable", {}).get("Properties", [])
        expected = context[cid]["identity_metadata"]["full_inchikey"]
        matches = [x for x in properties if x.get("InChIKey") == expected]
        okay = len(properties) == 1 and len(matches) == 1
        crosswalk.append(
            dict(
                ingredient=ingredient,
                chembl_id=cid,
                verified=okay,
                expected_full_inchikey=expected,
                observed=properties,
                provenance=pm,
                method="FDA_single_ingredient_exact_ChEMBL_alias_and_PubChem_full_InChIKey",
                limitation="source_assertions_and_database_consistency_not_independent_human_adjudication",
            )
        )
        if okay:
            verified.append((ingredient, cid, matches[0]["CID"], pm))
    atomic_json(out / "structure_crosswalk.json", crosswalk)
    # Ещё одна ограниченная страница NDA даёт оригинальные trade names,
    # часто отсутствующие на первой странице преимущественно generic applications.
    branded, bm = client.fetch(
        "https://api.fda.gov/drug/drugsfda.json?"
        + urlencode({"search": "application_number:NDA*", "limit": 100}),
        "openFDA",
    )
    existing = {p["source_record_id"] for p in products}
    for app in (branded or {}).get("results", []):
        for pi, p in enumerate(app.get("products", [])):
            record_id = (
                app["application_number"] + "/" + p.get("product_number", str(pi))
            )
            if record_id in existing:
                continue
            existing.add(record_id)
            products.append(
                dict(
                    source="openFDA",
                    source_record_id=record_id,
                    product=p,
                    applicant=app.get("sponsor_name"),
                    role="application_holder_not_developer_or_trial_sponsor",
                    submissions=app.get("submissions", []),
                    provenance={
                        **bm,
                        "evidence_field": "results[].products[].active_ingredients[].name",
                    },
                )
            )
    atomic_json(out / "fda_products.json", products)
    checked = {x["ingredient"] for x in crosswalk}
    extras = {}
    for p in products:
        ais = p["product"].get("active_ingredients", [])
        if len(ais) != 1:
            continue
        ingredient = ais[0].get("name", "")
        brand = p["product"].get("brand_name", "")
        ids = sorted(set(lookup.get(normalize_name(ingredient), [])))
        if (
            ingredient not in checked
            and len(ids) == 1
            and context[ids[0]]["identity_metadata"]["full_inchikey"]
        ):
            extras[ingredient] = (
                ids[0],
                normalize_name(brand) != normalize_name(ingredient),
            )
    extra_names = sorted(extras, key=lambda name: (not extras[name][1], name))[:20]
    for ingredient in extra_names:
        cid = extras[ingredient][0]
        prop, pm = client.fetch(
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + quote(ingredient, safe="")
            + "/property/InChIKey/JSON",
            "PubChem",
        )
        properties = (prop or {}).get("PropertyTable", {}).get("Properties", [])
        expected = context[cid]["identity_metadata"]["full_inchikey"]
        matches = [x for x in properties if x.get("InChIKey") == expected]
        okay = len(properties) == 1 and len(matches) == 1
        crosswalk.append(
            dict(
                ingredient=ingredient,
                chembl_id=cid,
                verified=okay,
                expected_full_inchikey=expected,
                observed=properties,
                provenance=pm,
                method="FDA_single_ingredient_exact_ChEMBL_alias_and_PubChem_full_InChIKey",
                limitation="source_assertions_and_database_consistency_not_independent_human_adjudication",
            )
        )
        if okay:
            verified.append((ingredient, cid, matches[0]["CID"], pm))
    atomic_json(out / "structure_crosswalk.json", crosswalk)
    # CT.gov только шесть поисковых результатов, контекст intervention не переносится на другие вмешательства.
    trials = []
    for term in (
        "divarasib",
        "zipalertinib",
        "ivonescimab",
        "zongertinib",
        "sunvozertinib",
        "taletrectinib",
    ):
        value, tm = client.fetch(
            "https://clinicaltrials.gov/api/v2/studies?"
            + urlencode({"query.intr": term, "pageSize": 1, "format": "json"}),
            "ClinicalTrials.gov",
        )
        for study in (value or {}).get("studies", []):
            trials.append(dict(search_term=term, study=study, provenance=tm))
    atomic_json(out / "ctgov_records.json", trials)
    synonyms = []
    for ingredient, cid, pcid, pm in verified[:8]:
        syn, sm = client.fetch(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{pcid}/synonyms/JSON",
            "PubChem",
        )
        synonyms.append(
            dict(
                ingredient=ingredient,
                chembl_id=cid,
                cid=pcid,
                response=syn,
                provenance=sm,
                identity_status="secondary_alias_claim_requires_primary_review",
            )
        )
    atomic_json(out / "pubchem_alias_claims.json", synonyms)
    labels = []
    for ingredient, cid, pcid, pm in verified[:10]:
        value, lm = client.fetch(
            "https://api.fda.gov/drug/label.json?"
            + urlencode(
                {
                    "search": 'openfda.generic_name.exact:"' + ingredient + '"',
                    "limit": 1,
                }
            ),
            "openFDA_label",
        )
        for record in (value or {}).get("results", []):
            labels.append(
                dict(
                    ingredient=ingredient,
                    chembl_id=cid,
                    label=record,
                    provenance=lm,
                    context_status="requires_single_substance_scope_check",
                )
            )
    atomic_json(out / "fda_label_records.json", labels)
    stored = [
        json.loads(p.read_text(encoding="utf-8")) for p in (out / "raw").glob("*.json")
    ]
    atomic_json(
        out / "collection_summary.json",
        dict(
            status="pilot_collected",
            network_requests_this_invocation=client.calls,
            stored_request_responses=len(stored),
            stored_failures=sum(x["status"] != "received" for x in stored),
            stored_response_bytes=sum(x["bytes"] for x in stored),
            failures_this_invocation=client.failures,
            fda_applications=len(fda["results"])
            + len((branded or {}).get("results", [])),
            fda_products=len(products),
            single_ingredient_names=len(ingredients),
            exact_structured_candidates=len(candidates),
            structure_checked=len(crosswalk),
            structure_verified=len(verified),
            ctgov_records=len(trials),
            label_records=len(labels),
            max_requests=client.max_requests,
            request_spacing_seconds=1,
            per_response_cap_bytes=5 * 1024 * 1024,
        ),
    )
