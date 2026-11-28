import requests
from config import PDF_TYPES

TENANT_ID = "5b9bbd140a15e188780a6244ebe572d4"
API_URL = f"https://api.scrivito.com/tenants/{TENANT_ID}/perform"
API_HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Origin": "https://www.hs-heilbronn.de",
    "Referer": "https://www.hs-heilbronn.de/",
}


def scrivito_call(path, params):
    r = requests.post(
        API_URL,
        headers=API_HEADERS,
        json={"path": path, "verb": "GET", "params": params},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def get_program_links():
    """Fetch all German study programs directly from Scrivito API."""
    data = scrivito_call("workspaces/published/objs/search", {
        "query": [
            {"field": "_obj_class", "operator": "equals", "value": "CoursePage"},
            {"field": ["_language", "course_filter_lang"], "operator": "equals", "value": "de"},
            {"field": "hide_on_course_finder_page", "operator": "equals", "value": True, "negate": True},
        ],
        "options": {"site_aware": True},
        "size": 1000,
        "include_objs": True,
        "order_by": [["title", "asc"]],
    })
    programs = data.get("objs", [])
    print(f"  ✅ Found {len(programs)} programs via Scrivito API")
    return programs


def get_objects_by_ids(obj_ids):
    """Batch-fetch Scrivito objects by ID."""
    if not obj_ids:
        return {}
    data = scrivito_call("workspaces/published/objs/mget", {
        "ids": [[oid] for oid in obj_ids],
        "include_deleted": False,
    })
    obj_map = {}
    for result in data.get("results", []):
        if isinstance(result, dict) and "_id" in result:
            obj_map[result["_id"]] = result
    return obj_map


def extract_link_widgets(widget_pool):
    """Return list of (obj_id, link_title) from all LinkWidgets in a widget pool."""
    pairs = []
    for _, widget in widget_pool.items():
        if widget.get("_obj_class") == "LinkWidget":
            link = widget.get("link", [])
            if isinstance(link, list) and len(link) > 1:
                link_data = link[1]
                if isinstance(link_data, dict):
                    obj_id = link_data.get("obj_id")
                    title = link_data.get("title") or ""
                    if obj_id:
                        pairs.append((obj_id, title))
    return pairs


def extract_documents(program):
    """Extract all PDF documents from a program object."""
    title_field = program.get("title", [])
    program_name = (
        title_field[1].strip()
        if isinstance(title_field, list) and len(title_field) > 1
        else "Unknown"
    )

    widget_pool = program.get("_widget_pool", {})
    link_pairs = extract_link_widgets(widget_pool)
    if not link_pairs:
        return []

    # Batch-fetch all referenced objects in one API call
    obj_ids = list({oid for oid, _ in link_pairs})
    obj_map = get_objects_by_ids(obj_ids)

    docs = []
    seen_blob_ids = set()

    for obj_id, link_title in link_pairs:
        obj = obj_map.get(obj_id)
        if not obj or obj.get("_obj_class") != "Download":
            continue

        blob_field = obj.get("blob", [])
        if not isinstance(blob_field, list) or len(blob_field) < 2:
            continue

        blob_data = blob_field[1]
        if not isinstance(blob_data, dict):
            continue

        blob_id = blob_data.get("id", "")
        if not blob_id or not blob_id.lower().endswith(".pdf"):
            continue

        if blob_id in seen_blob_ids:
            continue
        seen_blob_ids.add(blob_id)

        # Classify document type from link title + blob filename
        combined = (link_title + " " + blob_id).lower()
        doc_type = "Other"
        for keyword, label in PDF_TYPES.items():
            if keyword.lower() in combined:
                doc_type = label
                break

        pdf_url = f"https://cdn.hs-heilbronn.de/{blob_id}"

        docs.append({
            "Program": program_name,
            "Document Type": doc_type,
            "Document Title": link_title,
            "PDF URL": pdf_url,
        })

    return docs
