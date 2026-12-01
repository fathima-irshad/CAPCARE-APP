"""
CAMPCARE — Offline-first camp support application
------------------------------------------------
Run:
    python -m pip install streamlit pandas plotly
    python -m streamlit run campcare_v3.py

Data is stored locally in campcare_data.json beside this file.
No resident phone, internet connection, or online account is required.
"""

from __future__ import annotations
import math
import json
import uuid
from datetime import datetime, date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR / "campcare_data.json"

DEFAULT_DATA: dict[str, Any] = {
    "requests": [],
    "announcements": [],
    "resources": [],
    "sanitation": [],
    "facilities": [],
    "volunteers": [],
    "feedback": [],
    "scenarios": [],
    "lost_found": [],
    "distribution": [],
    "needs_pulse": [],  # anonymous, zone-level living-condition observations
    "zone_profiles": [],  # zone population and schematic map coordinates
    "map_points": [],  # mapped facilities and infrastructure
    "meta": {"last_saved": None, "version": 4},
}

def load_data() -> dict[str, Any]:
    if DATA_FILE.exists():
        try:
            data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            st.error("The local data file could not be read. A fresh data structure is loaded; please back up the damaged file before saving.")
            data = {}
    else:
        data = {}
    for key, value in DEFAULT_DATA.items():
        data.setdefault(key, value.copy() if isinstance(value, (dict, list)) else value)
    for key in DEFAULT_DATA:
        if key not in data:
            data[key] = DEFAULT_DATA[key]
    return data

def save_data() -> None:
    data["meta"]["last_saved"] = datetime.now().isoformat(timespec="seconds")
    temporary = DATA_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(DATA_FILE)

def make_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:5].upper()}"

def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")

def add_record(section: str, record: dict[str, Any]) -> None:
    data[section].append(record)
    save_data()

def dataframe(records: list[dict], columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if columns:
        for c in columns:
            if c not in df:
                df[c] = ""
        return df[columns]
    return df


def as_date(value: Any) -> date | None:
    """Parse an ISO date or timestamp safely."""
    if not value:
        return None
    try:
        return pd.to_datetime(value, errors="coerce").date() if pd.notna(pd.to_datetime(value, errors="coerce")) else None
    except Exception:
        return None


def all_zone_names() -> list[str]:
    zones = set()
    for section in ["requests", "sanitation", "facilities", "needs_pulse", "distribution", "zone_profiles", "map_points"]:
        for item in data.get(section, []):
            zone = str(item.get("zone", "")).strip()
            if zone:
                zones.add(zone)
    return sorted(zones, key=str.casefold)


def latest_pulse_by_zone() -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for p in sorted(data.get("needs_pulse", []), key=lambda x: x.get("date", "")):
        z = str(p.get("zone", "")).strip()
        if z:
            latest[z.casefold()] = p
    return latest


def zone_metrics(zone: str) -> dict[str, Any]:
    """Transparent screening metrics; not a validated humanitarian risk score."""
    zkey = zone.strip().casefold()
    reqs = [r for r in data["requests"] if str(r.get("zone", "")).strip().casefold() == zkey and r.get("status", "Open") not in ["Resolved", "Closed"]]
    sans = [s for s in data["sanitation"] if str(s.get("zone", "")).strip().casefold() == zkey and s.get("status", "Open") != "Resolved"]
    facs = [f for f in data["facilities"] if str(f.get("zone", "")).strip().casefold() == zkey]
    mapped = [m for m in data.get("map_points", []) if str(m.get("zone", "")).strip().casefold() == zkey]
    pulses = latest_pulse_by_zone()
    pulse = pulses.get(zkey, {})

    urgent = sum(1 for r in reqs if r.get("priority") == "Urgent")
    high = sum(1 for r in reqs if r.get("priority") == "High")
    routine = sum(1 for r in reqs if r.get("priority") == "Routine")
    critical_san = sum(1 for s in sans if s.get("severity") == "Critical")
    high_san = sum(1 for s in sans if s.get("severity") == "High")
    medium_san = sum(1 for s in sans if s.get("severity") == "Medium")
    facility_status = {str(f.get("name", "")).strip().casefold(): f.get("status", "Operational") for f in facs}
    # A mapped point with the same name updates the facility's map-facing status instead of double-counting it.
    for m in mapped:
        facility_status[str(m.get("name", "")).strip().casefold()] = m.get("status", "Operational")
    unavailable = sum(1 for status in facility_status.values() if status == "Unavailable")
    limited = sum(1 for status in facility_status.values() if status == "Limited")
    adverse_pulse = sum(1 for v in pulse.get("observations", {}).values() if v in ["Poor", "Unavailable"])

    score = urgent * 5 + high * 3 + routine + critical_san * 5 + high_san * 3 + medium_san * 2 + unavailable * 3 + limited + adverse_pulse * 2
    if urgent or critical_san or score >= 10:
        level = "Priority review"
    elif score >= 4:
        level = "Needs attention"
    elif score > 0:
        level = "Monitor"
    else:
        level = "No recorded flags"

    profile = next((p for p in data.get("zone_profiles", []) if str(p.get("zone", "")).strip().casefold() == zkey), {})
    population = int(profile.get("population", 0) or 0)
    return {
        "zone": zone, "population": population, "open_requests": len(reqs),
        "urgent_requests": urgent, "open_sanitation": len(sans), "critical_sanitation": critical_san,
        "unavailable_facilities": unavailable, "limited_facilities": limited,
        "adverse_observations": adverse_pulse, "screening_score": score, "level": level,
        "request_rate_per_1000": (len(reqs) / population * 1000) if population else None,
    }


def build_zone_analytics() -> pd.DataFrame:
    zones = all_zone_names()
    if not zones:
        return pd.DataFrame()
    return pd.DataFrame([zone_metrics(z) for z in zones])


def safe_age_days(record: dict) -> int:
    d = as_date(record.get("created") or record.get("date"))
    return max(0, (date.today() - d).days) if d else 0


st.set_page_config(page_title="CAMPCARE | Offline Camp Desk", page_icon="🧭", layout="wide")
data = load_data()

st.title("🧭 CAMPCARE")
st.caption("Offline-first camp support • Analytics • Interactive schematic map • Local laptop storage")
st.info("Residents do not need phones or internet. A help-desk volunteer can enter paper requests, and the local laptop keeps records offline.")
st.caption("Input tip: select a field and type normally; use the form's Save/Register button to store it. Multi-line notes are available wherever a description is requested.")

with st.sidebar:
    st.header("Camp Desk")
    st.caption("Choose a desk or service")
    page = st.radio(
        "Navigation",
        ["Camp Pulse", "Camp Intelligence", "Live Camp Map", "Zone Setup", "Needs Intelligence", "Intervention Planner", "Camp Map & Trends", "Help Desk", "Paper Request Slip", "Announcements", "Resources", "Sanitation", "Facilities", "Volunteers", "Community Feedback", "Lost & Found", "Disaster Simulator", "Admin & Backup"],
        label_visibility="collapsed",
    key="field_line_182_radio")
    st.divider()
    st.write("**Local storage**")
    st.caption(f"File: `{DATA_FILE.name}`")
    st.caption(f"Last saved: {data['meta'].get('last_saved') or 'Not saved yet'}")
    st.caption("Keep a backup on a separate drive when possible.")

# ---------- Dashboard ----------
if page == "Camp Pulse":
    st.subheader("Camp Pulse")
    requests = data["requests"]
    open_requests = [r for r in requests if r.get("status", "Open") not in ["Resolved", "Closed"]]
    urgent = [r for r in open_requests if r.get("priority") == "Urgent"]
    low_stock = [r for r in data["resources"] if float(r.get("quantity", 0)) <= float(r.get("minimum", 0))]
    unavailable = [f for f in data["facilities"] if f.get("status") == "Unavailable"]
    sanitation_open = [s for s in data["sanitation"] if s.get("status", "Open") != "Resolved"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open assistance requests", len(open_requests))
    c2.metric("Urgent requests", len(urgent))
    c3.metric("Resources at/below minimum", len(low_stock))
    c4.metric("Sanitation reports open", len(sanitation_open))

    if urgent:
        st.warning(f"{len(urgent)} urgent assistance request(s) need attention.")
    if low_stock:
        st.error("Resource alert: " + ", ".join(r["name"] for r in low_stock))
    if unavailable:
        st.warning("Unavailable facilities: " + ", ".join(f["name"] for f in unavailable))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Recent help requests")
        recent = sorted(requests, key=lambda x: x.get("created", ""), reverse=True)[:8]
        st.dataframe(dataframe(recent, ["id", "date", "zone", "category", "priority", "status"]), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Resource stock")
        if data["resources"]:
            chart_df = pd.DataFrame([{"Item": r["name"], "Available": float(r.get("quantity", 0)), "Minimum": float(r.get("minimum", 0))} for r in data["resources"]])
            st.bar_chart(chart_df.set_index("Item")[["Available", "Minimum"]])
        else:
            st.caption("No resources entered yet.")
    st.markdown("#### Community announcements")
    for a in sorted(data["announcements"], key=lambda x: x.get("created", ""), reverse=True)[:5]:
        st.markdown(f"**{a.get('title','Announcement')}** · {a.get('date','')}")
        st.write(a.get("message", ""))


    st.markdown("#### Attention queue — cross-module snapshot")
    attention = []
    for r in open_requests:
        sev = {"Urgent": 4, "High": 3, "Routine": 1}.get(r.get("priority", "Routine"), 1)
        people = max(1, int(r.get("people_count", 0) or 1))
        attention.append({"Type": "Assistance", "ID": r.get("id", ""), "Zone": r.get("zone", ""),
                          "Issue": r.get("category", ""), "People": people,
                          "Score": sev * min(people, 100) * 1.0, "Status": r.get("status", "Open")})
    for s in sanitation_open:
        sev = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}.get(s.get("severity", "Medium"), 2)
        attention.append({"Type": "Sanitation", "ID": s.get("id", ""), "Zone": s.get("zone", ""),
                          "Issue": s.get("issue", ""), "People": "—",
                          "Score": sev * 10, "Status": s.get("status", "Open")})
    if attention:
        attention_df = pd.DataFrame(attention).sort_values("Score", ascending=False).head(10)
        st.dataframe(attention_df, use_container_width=True, hide_index=True)
        st.caption("Scores are a transparent screening aid—not a safety determination. Verify with residents and qualified staff.")
    else:
        st.caption("No open requests or sanitation reports currently in the attention queue.")

# ---------- Help Desk ----------
elif page == "Help Desk":
    st.subheader("Help Desk — enter a resident's paper request")
    st.write("Ask only for information needed to route assistance. Avoid collecting sensitive personal details.")
    with st.form("request_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            zone = st.text_input("Camp zone / block", placeholder="e.g., Block C", key="field_line_261_text_input")
            category = st.selectbox("Type of assistance", ["Water", "Food", "Shelter", "Medical support", "Sanitation", "Child / family support", "Accessibility", "Information", "Other"], key="field_line_262_selectbox")
            priority = st.select_slider("Priority", options=["Routine", "High", "Urgent"], value="Routine", key="field_line_263_select_slider")
        with col2:
            household_code = st.text_input("Optional household / paper reference", help="Use a non-identifying code if one exists; do not enter sensitive details.", key="field_line_265_text_input")
            people_count = st.number_input("People affected (optional)", min_value=0, max_value=1000, value=0, key="field_line_266_number_input")
            contact_method = st.selectbox("How should an update be shared?", ["Return to help desk", "Community notice board", "Volunteer follow-up", "Other"], key="field_line_267_selectbox")
        description = st.text_area("Request / issue (brief)", max_chars=500, key="field_line_268_text_area")
        submitted_by = st.text_input("Volunteer / desk initials (optional)", key="field_line_269_text_input")
        submitted = st.form_submit_button("Register request", type="primary")
    if submitted:
        if not zone.strip() or not description.strip():
            st.error("Please enter a camp zone and a brief request.")
        else:
            rid = make_id("CC")
            record = {
                "id": rid, "date": date.today().isoformat(), "created": stamp(),
                "zone": zone.strip(), "category": category, "priority": priority,
                "household_code": household_code.strip(), "people_count": int(people_count),
                "contact_method": contact_method, "description": description.strip(),
                "submitted_by": submitted_by.strip(), "status": "Open", "notes": "",
            }
            add_record("requests", record)
            st.success(f"Request registered. Write this ID on the resident's paper slip: **{rid}**")
            st.code(rid)
            st.caption("The resident can return to the help desk with this ID. No phone is needed.")
    st.divider()
    st.markdown("#### Search / check a request")
    search_id = st.text_input("Enter request ID", key="field_line_289_text_input")
    if search_id:
        matches = [r for r in data["requests"] if r["id"].lower() == search_id.strip().lower()]
        if matches:
            r = matches[0]
            st.write(f"**{r['id']}** · {r['category']} · {r['zone']} · **{r['status']}**")
            st.write(r["description"])
            st.caption(f"Priority: {r['priority']} | Registered: {r['created']}")
            st.info(f"Update channel: {r.get('contact_method', 'Return to help desk')}")
        else:
            st.warning("No request found with that ID.")
    st.markdown("#### Requests waiting for action")
    st.dataframe(dataframe([r for r in data["requests"] if r.get("status") not in ["Resolved", "Closed"]], ["id", "date", "zone", "category", "priority", "status", "description"]), use_container_width=True, hide_index=True)

# ---------- Printable Paper Slip ----------
elif page == "Paper Request Slip":
    st.subheader("Paper Request Slip")
    st.write("Print this blank template for residents who prefer paper. The help desk can later enter it into CAMPCARE.")
    slip = """
# CAMPCARE — COMMUNITY HELP REQUEST

**Request ID (filled by help desk):** ______________________________

**Date:** ____________________   **Camp zone / block:** ____________________

**Type of assistance:**
☐ Water  ☐ Food  ☐ Shelter  ☐ Medical support  ☐ Sanitation
☐ Accessibility  ☐ Child / family support  ☐ Information  ☐ Other

**Priority (desk staff):** ☐ Routine  ☐ High  ☐ Urgent

**What is needed? (brief):**
____________________________________________________________________
____________________________________________________________________

**People affected (optional):** __________

**How can an update be shared?**
☐ Return to help desk  ☐ Notice board  ☐ Volunteer follow-up

**Desk staff initials:** __________

*Please do not write passwords, identity documents, or unnecessary sensitive information.*
"""
    st.markdown(slip)
    st.caption("Use your browser's Print option (Ctrl + P) to print this page.")

# ---------- Announcements ----------
elif page == "Announcements":
    st.subheader("Community Notice Board")
    with st.form("announcement_form", clear_on_submit=False):
        title = st.text_input("Notice title", key="field_line_340_text_input")
        audience = st.selectbox("Audience", ["Everyone", "Specific zone", "Volunteers", "Help-desk staff"], key="field_line_341_selectbox")
        zone = st.text_input("Zone (if specific)", key="field_line_342_text_input")
        message = st.text_area("Announcement", max_chars=1200, key="field_line_343_text_area")
        submit = st.form_submit_button("Publish notice")
    if submit:
        if title.strip() and message.strip():
            add_record("announcements", {"id": make_id("N"), "title": title.strip(), "audience": audience, "zone": zone.strip(), "message": message.strip(), "date": date.today().isoformat(), "created": stamp()})
            st.success("Notice added to the local notice board.")
        else:
            st.error("Add a title and announcement.")
    st.divider()
    for a in sorted(data["announcements"], key=lambda x: x.get("created", ""), reverse=True):
        with st.container(border=True):
            st.markdown(f"### {a['title']}")
            st.caption(f"{a.get('date','')} · {a.get('audience','Everyone')} · {a.get('zone','')}")
            st.write(a["message"])

# ---------- Resources ----------
elif page == "Resources":
    st.subheader("Resource Hub")
    tab1, tab2, tab3 = st.tabs(["Add / update stock", "Stock register", "Distribution log"])
    with tab1:
        with st.form("resource_form", clear_on_submit=False):
            name = st.text_input("Resource name", placeholder="e.g., drinking water (litres)", key="field_line_364_text_input")
            unit = st.text_input("Unit", placeholder="litres / packets / kits", key="field_line_365_text_input")
            quantity = st.number_input("Current quantity", min_value=0.0, value=0.0, key="field_line_366_number_input")
            minimum = st.number_input("Minimum safety stock", min_value=0.0, value=0.0, key="field_line_367_number_input")
            submit = st.form_submit_button("Save resource")
        if submit:
            if not name.strip() or not unit.strip():
                st.error("Enter a resource name and unit.")
            else:
                existing = next((r for r in data["resources"] if r["name"].lower() == name.strip().lower()), None)
                if existing:
                    existing.update({"unit": unit.strip(), "quantity": float(quantity), "minimum": float(minimum), "updated": stamp()})
                    save_data()
                    st.success("Existing resource updated.")
                else:
                    add_record("resources", {"id": make_id("RES"), "name": name.strip(), "unit": unit.strip(), "quantity": float(quantity), "minimum": float(minimum), "updated": stamp()})
                    st.success("Resource added.")
        st.markdown("##### Record a distribution")
        options = [r["name"] for r in data["resources"]]
        if options:
            with st.form("distribution_form", clear_on_submit=False):
                item = st.selectbox("Resource", options, key="field_line_385_selectbox")
                amount = st.number_input("Quantity distributed", min_value=0.0, value=0.0, key="field_line_386_number_input")
                zone = st.text_input("Destination zone", key="field_line_387_text_input")
                purpose = st.text_input("Purpose / batch note", key="field_line_388_text_input")
                distribute = st.form_submit_button("Record distribution")
            if distribute:
                resource = next(r for r in data["resources"] if r["name"] == item)
                if amount <= 0 or amount > float(resource["quantity"]):
                    st.error("Quantity must be greater than zero and cannot exceed available stock.")
                else:
                    resource["quantity"] = float(resource["quantity"]) - float(amount)
                    resource["updated"] = stamp()
                    add_record("distribution", {"id": make_id("DIST"), "item": item, "quantity": amount, "unit": resource["unit"], "zone": zone, "purpose": purpose, "date": stamp()})
                    save_data()
                    st.success("Distribution recorded and stock reduced.")
        else:
            st.caption("Add a resource before recording distributions.")
    with tab2:
        if data["resources"]:
            rows = []
            for r in data["resources"]:
                q, m = float(r.get("quantity", 0)), float(r.get("minimum", 0))
                rows.append({"Resource": r["name"], "Available": q, "Unit": r["unit"], "Minimum": m, "Status": "LOW" if q <= m else "OK"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No resources recorded.")
    with tab3:
        st.dataframe(dataframe(data["distribution"], ["id", "date", "item", "quantity", "unit", "zone", "purpose"]), use_container_width=True, hide_index=True)

# ---------- Sanitation ----------
elif page == "Sanitation":
    st.subheader("Sanitation & Site Reports")
    with st.form("sanitation_form", clear_on_submit=False):
        zone = st.text_input("Zone / location", key="field_line_418_text_input")
        issue = st.selectbox("Issue", ["Waste accumulation", "Water point", "Toilet / latrine", "Drainage", "Standing water", "Cleaning needed", "Other"], key="field_line_419_selectbox")
        severity = st.select_slider("Severity", options=["Low", "Medium", "High", "Critical"], value="Medium", key="field_line_420_select_slider")
        details = st.text_area("Details", key="field_line_421_text_area")
        reporter = st.text_input("Reporter initials (optional)", key="field_line_422_text_input")
        submit = st.form_submit_button("Submit sanitation report")
    if submit:
        if zone.strip() and details.strip():
            add_record("sanitation", {"id": make_id("SAN"), "date": date.today().isoformat(), "created": stamp(), "zone": zone.strip(), "issue": issue, "severity": severity, "details": details.strip(), "reporter": reporter.strip(), "status": "Open", "action": ""})
            st.success("Report recorded.")
        else:
            st.error("Enter location and details.")
    st.markdown("#### Reports")
    st.dataframe(dataframe(data["sanitation"], ["id", "date", "zone", "issue", "severity", "status", "details"]), use_container_width=True, hide_index=True)

# ---------- Facilities ----------
elif page == "Facilities":
    st.subheader("Facilities Register")
    with st.form("facility_form", clear_on_submit=False):
        name = st.text_input("Facility / service", placeholder="e.g., water point 3", key="field_line_437_text_input")
        zone = st.text_input("Zone", key="field_line_438_text_input")
        status = st.selectbox("Status", ["Operational", "Limited", "Unavailable"], key="field_line_439_selectbox")
        note = st.text_input("Note", key="field_line_440_text_input")
        submit = st.form_submit_button("Save facility")
    if submit:
        if name.strip():
            existing = next((f for f in data["facilities"] if f["name"].lower() == name.strip().lower()), None)
            if existing:
                existing.update({"zone": zone, "status": status, "note": note, "updated": stamp()})
                save_data()
                st.success("Facility updated.")
            else:
                add_record("facilities", {"id": make_id("FAC"), "name": name.strip(), "zone": zone.strip(), "status": status, "note": note, "updated": stamp()})
                st.success("Facility added.")
        else:
            st.error("Enter a facility name.")
    st.dataframe(dataframe(data["facilities"], ["id", "name", "zone", "status", "note", "updated"]), use_container_width=True, hide_index=True)

# ---------- Volunteers ----------
elif page == "Volunteers":
    st.subheader("Volunteer Hub")
    with st.form("volunteer_form", clear_on_submit=False):
        code = st.text_input("Volunteer code / initials (avoid full personal details)", key="field_line_460_text_input")
        skills = st.multiselect("Skills", ["First aid", "Translation", "Water & sanitation", "Logistics", "Child support", "Accessibility support", "Data entry", "Community outreach", "Electrical / repairs", "Other"], key="field_line_461_multiselect")
        zone = st.text_input("Preferred zone", key="field_line_462_text_input")
        availability = st.selectbox("Availability", ["Available", "Busy", "Off duty"], key="field_line_463_selectbox")
        submit = st.form_submit_button("Register / update volunteer")
    if submit:
        if code.strip():
            existing = next((v for v in data["volunteers"] if v["code"].lower() == code.strip().lower()), None)
            record = {"code": code.strip(), "skills": skills, "zone": zone.strip(), "availability": availability, "updated": stamp()}
            if existing:
                existing.update(record); save_data(); st.success("Volunteer updated.")
            else:
                add_record("volunteers", record); st.success("Volunteer registered.")
        else:
            st.error("Enter a volunteer code.")
    st.markdown("#### Volunteer roster")
    st.dataframe(dataframe(data["volunteers"], ["code", "skills", "zone", "availability", "updated"]), use_container_width=True, hide_index=True)
    st.markdown("#### Find available volunteers by skill")
    skill = st.selectbox("Required skill", ["First aid", "Translation", "Water & sanitation", "Logistics", "Child support", "Accessibility support", "Data entry", "Community outreach", "Electrical / repairs", "Other"], key="field_line_478_selectbox")
    matches = [v for v in data["volunteers"] if skill in v.get("skills", []) and v.get("availability") == "Available"]
    st.write(f"{len(matches)} available volunteer(s)")
    st.dataframe(dataframe(matches, ["code", "skills", "zone", "availability"]), use_container_width=True, hide_index=True)

# ---------- Feedback ----------
elif page == "Community Feedback":
    st.subheader("Community Feedback")
    with st.form("feedback_form", clear_on_submit=False):
        anonymous = st.checkbox("Submit anonymously", value=True, key="field_line_487_checkbox")
        source = st.text_input("Optional code / initials (ignored if anonymous)", key="field_line_488_text_input")
        zone = st.text_input("Zone (optional)", key="field_line_489_text_input")
        kind = st.selectbox("Feedback type", ["Suggestion", "Concern", "Service complaint", "Appreciation", "Other"], key="field_line_490_selectbox")
        message = st.text_area("Feedback", key="field_line_491_text_area")
        submit = st.form_submit_button("Submit feedback")
    if submit:
        if message.strip():
            add_record("feedback", {"id": make_id("FB"), "date": date.today().isoformat(), "zone": zone.strip(), "anonymous": anonymous, "source": "" if anonymous else source.strip(), "type": kind, "message": message.strip(), "status": "Received", "admin_note": ""})
            st.success("Feedback recorded.")
        else:
            st.error("Please enter feedback.")
    st.dataframe(dataframe(data["feedback"], ["id", "date", "zone", "anonymous", "type", "message", "status"]), use_container_width=True, hide_index=True)

# ---------- Lost & Found ----------
elif page == "Lost & Found":
    st.subheader("Lost & Found")
    with st.form("lostfound_form", clear_on_submit=False):
        kind = st.radio("Record", ["Lost", "Found"], horizontal=True, key="field_line_505_radio")
        item = st.text_input("Item category / description (avoid sensitive details)", key="field_line_506_text_input")
        zone = st.text_input("Last seen / found zone", key="field_line_507_text_input")
        date_seen = st.date_input("Date", value=date.today(), key="field_line_508_date_input")
        note = st.text_input("Safe identifying detail (optional; don't publish publicly)", key="field_line_509_text_input")
        submit = st.form_submit_button("Add record")
    if submit:
        if item.strip() and zone.strip():
            add_record("lost_found", {"id": make_id("LF"), "kind": kind, "item": item.strip(), "zone": zone.strip(), "date": date_seen.isoformat(), "note": note.strip(), "status": "Open"})
            st.success("Record added.")
        else:
            st.error("Enter an item and zone.")
    st.dataframe(dataframe(data["lost_found"], ["id", "kind", "item", "zone", "date", "status"]), use_container_width=True, hide_index=True)
    lost = [x for x in data["lost_found"] if x["kind"] == "Lost" and x["status"] == "Open"]
    found = [x for x in data["lost_found"] if x["kind"] == "Found" and x["status"] == "Open"]
    st.markdown("#### Possible category matches (verify privately)")
    for l in lost:
        candidates = [f for f in found if f["item"].lower() == l["item"].lower()]
        if candidates:
            st.write(f"{l['id']} ({l['item']}) may match: " + ", ".join(f["id"] for f in candidates))

# ---------- Disaster Simulator ----------
elif page == "Disaster Simulator":
    st.subheader("Disaster / Population Scenario Calculator")
    st.warning("This is a planning calculator, not a prediction. Confirm standards and assumptions with camp coordinators and qualified agencies.")
    with st.form("scenario_form"):
        population = st.number_input("Current population", min_value=0, value=1000, step=100, key="field_line_531_number_input")
        increase = st.number_input("Additional people in scenario", min_value=0, value=250, step=50, key="field_line_532_number_input")
        water_per_person = st.number_input("Water requirement per person per day (litres)", min_value=0.0, value=15.0, key="field_line_533_number_input")
        food_per_person = st.number_input("Food requirement per person per day (kg)", min_value=0.0, value=0.5, key="field_line_534_number_input")
        days = st.number_input("Planning duration (days)", min_value=1, max_value=90, value=7, key="field_line_535_number_input")
        save_scenario = st.form_submit_button("Calculate and save scenario")
    if save_scenario:
        total = int(population + increase)
        result = {"id": make_id("SIM"), "created": stamp(), "population": int(population), "increase": int(increase), "total": total, "water_l": total * water_per_person * days, "food_kg": total * food_per_person * days, "days": int(days)}
        add_record("scenarios", result)
        st.success("Scenario saved.")
        st.metric("Planning population", total)
        st.metric(f"Water for {days} days", f"{result['water_l']:,.0f} L")
        st.metric(f"Food for {days} days", f"{result['food_kg']:,.0f} kg")
    st.markdown("#### Saved scenarios")
    st.dataframe(dataframe(data["scenarios"], ["id", "created", "population", "increase", "total", "water_l", "food_kg", "days"]), use_container_width=True, hide_index=True)



# ---------- Camp Intelligence ----------
elif page == "Camp Intelligence":
    st.subheader("Camp Intelligence & Operational Analytics")
    st.caption("This page analyses records entered into CAMPCARE. A missing record is not evidence that a service or need is absent.")

    period_label = st.selectbox("Analysis period", ["Last 7 days", "Last 30 days", "Last 90 days", "All recorded data"], index=1, key="analytics_period")
    days_limit = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "All recorded data": None}[period_label]
    cutoff = date.today().fromordinal(date.today().toordinal() - days_limit + 1) if days_limit else None

    request_rows = []
    for r in data["requests"]:
        d = as_date(r.get("created") or r.get("date"))
        if cutoff and (d is None or d < cutoff):
            continue
        request_rows.append({"ID": r.get("id", ""), "Date": d, "Zone": r.get("zone", ""),
                             "Category": r.get("category", "Other"), "Priority": r.get("priority", "Routine"),
                             "Status": r.get("status", "Open"), "People": int(r.get("people_count", 0) or 0),
                             "Days waiting": safe_age_days(r) if r.get("status", "Open") not in ["Resolved", "Closed"] else 0})
    req_df = pd.DataFrame(request_rows)
    open_req = [r for r in data["requests"] if r.get("status", "Open") not in ["Resolved", "Closed"] and (not cutoff or (as_date(r.get("created") or r.get("date")) and as_date(r.get("created") or r.get("date")) >= cutoff))]
    closed_req = [r for r in data["requests"] if r.get("status") in ["Resolved", "Closed"] and (not cutoff or (as_date(r.get("created") or r.get("date")) and as_date(r.get("created") or r.get("date")) >= cutoff))]
    total_req = len(req_df)
    closure_rate = (len(closed_req) / total_req * 100) if total_req else 0
    affected_people = sum(int(r.get("people_count", 0) or 0) for r in request_rows)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Requests recorded", total_req)
    k2.metric("Still open", len(open_req))
    k3.metric("Recorded closure rate", f"{closure_rate:.1f}%")
    k4.metric("People reported affected", f"{affected_people:,}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Demand by assistance category")
        if not req_df.empty:
            cat_df = req_df.groupby("Category").size().sort_values(ascending=False).rename("Requests").to_frame()
            st.bar_chart(cat_df)
        else:
            st.info("No request records in this period.")
    with right:
        st.markdown("#### Open backlog by age")
        if open_req:
            age_rows = []
            for r in open_req:
                age = safe_age_days(r)
                bucket = "0–2 days" if age <= 2 else "3–7 days" if age <= 7 else "More than 7 days"
                age_rows.append(bucket)
            age_df = pd.Series(age_rows).value_counts().reindex(["0–2 days", "3–7 days", "More than 7 days"], fill_value=0).rename("Open requests").to_frame()
            st.bar_chart(age_df)
        else:
            st.success("No open requests in the selected period.")

    st.markdown("#### Request arrival trend")
    if not req_df.empty and req_df["Date"].notna().any():
        trend = req_df.dropna(subset=["Date"]).groupby("Date").size().rename("Requests").to_frame()
        st.line_chart(trend)
    else:
        st.caption("A trend appears after requests have been recorded with valid dates.")

    st.markdown("#### Zone comparison")
    zone_df = build_zone_analytics()
    if not zone_df.empty:
        view = zone_df[["zone", "population", "open_requests", "urgent_requests", "open_sanitation", "critical_sanitation", "unavailable_facilities", "adverse_observations", "screening_score", "level"]].copy()
        view.columns = ["Zone", "Population entered", "Open requests", "Urgent requests", "Open sanitation", "Critical sanitation", "Unavailable facilities", "Poor/unavailable observations", "Screening score", "Review level"]
        st.dataframe(view.sort_values("Screening score", ascending=False), use_container_width=True, hide_index=True)
        st.caption("Screening score = urgent×5 + high requests×3 + routine requests + critical sanitation×5 + high sanitation×3 + medium sanitation×2 + unavailable facilities×3 + limited facilities + adverse observations×2. This is an unvalidated triage aid, not a humanitarian standard.")
    else:
        st.info("Enter zone names through help requests, sanitation reports, facilities or Zone Setup to begin comparisons.")

    st.markdown("#### Resource issue-rate and estimated stock runway")
    runway_rows = []
    today_ts = pd.Timestamp.today().normalize()
    for resource in data["resources"]:
        logs = []
        for item in data["distribution"]:
            if str(item.get("item", "")).casefold() == str(resource.get("name", "")).casefold():
                dt = pd.to_datetime(item.get("date", ""), errors="coerce")
                if pd.notna(dt) and (today_ts - dt.normalize()).days <= 6:
                    logs.append((dt.normalize(), float(item.get("quantity", 0) or 0)))
        issued_7d = sum(q for _, q in logs)
        daily_rate = issued_7d / 7.0
        available = float(resource.get("quantity", 0) or 0)
        minimum = float(resource.get("minimum", 0) or 0)
        runway = (max(0.0, available - minimum) / daily_rate) if daily_rate > 0 else None
        runway_rows.append({"Resource": resource.get("name", ""), "Available": available, "Unit": resource.get("unit", ""),
                            "Issued in last 7 days": issued_7d, "Average issue/day": round(daily_rate, 2),
                            "Days until minimum stock": round(runway, 1) if runway is not None else "Not enough issue data",
                            "Stock status": "Below minimum" if available <= minimum else "Above minimum"})
    if runway_rows:
        st.dataframe(pd.DataFrame(runway_rows), use_container_width=True, hide_index=True)
        st.caption("Runway assumes the recent issue rate continues. Distributions are not necessarily the same as actual consumption; treat this as a planning estimate.")
    else:
        st.info("Add resource stock and record distributions to calculate issue rates.")

    st.markdown("#### Resolution-time data quality")
    resolved_with_time = []
    for r in data["requests"]:
        if r.get("status") in ["Resolved", "Closed"] and r.get("created") and r.get("resolved_at"):
            start = pd.to_datetime(r["created"], errors="coerce")
            end = pd.to_datetime(r["resolved_at"], errors="coerce")
            if pd.notna(start) and pd.notna(end) and end >= start:
                resolved_with_time.append((end - start).total_seconds() / 3600)
    if resolved_with_time:
        st.metric("Average recorded resolution time", f"{sum(resolved_with_time)/len(resolved_with_time):.1f} hours", help="Only records whose resolution time was explicitly recorded are included.")
    else:
        st.caption("Resolution-time analysis will become available as requests are marked Resolved in the upgraded Admin page.")

# ---------- Live Camp Map ----------
elif page == "Live Camp Map":
    st.subheader("Live Camp Map — offline schematic")
    st.caption("This is a live, interactive schematic of the camp, not satellite/GPS navigation. It works offline and updates from CAMPCARE records.")
    zones = all_zone_names()
    profiles = {str(p.get("zone", "")).strip().casefold(): p for p in data.get("zone_profiles", [])}

    if zones:
        cols = st.columns(3)
        total_open = sum(zone_metrics(z)["open_requests"] for z in zones)
        total_critical = sum(zone_metrics(z)["critical_sanitation"] for z in zones)
        total_unavailable = sum(zone_metrics(z)["unavailable_facilities"] for z in zones)
        cols[0].metric("Zones represented", len(zones))
        cols[1].metric("Open requests", total_open)
        cols[2].metric("Critical sanitation reports", total_critical)

        # Give unconfigured zones a deterministic temporary layout so the map works immediately.
        cols_count = max(1, math.ceil(math.sqrt(len(zones))))
        zone_x, zone_y, zone_text, zone_hover, zone_sizes, zone_colors = [], [], [], [], [], []
        for i, z in enumerate(zones):
            row, col = divmod(i, cols_count)
            default_x = 15 + (col * (70 / max(1, cols_count - 1)))
            rows_count = math.ceil(len(zones) / cols_count)
            default_y = 85 - (row * (70 / max(1, rows_count - 1)))
            profile = profiles.get(z.casefold(), {})
            x = float(profile.get("x", default_x))
            y = float(profile.get("y", default_y))
            m = zone_metrics(z)
            zone_x.append(x); zone_y.append(y); zone_text.append(z)
            zone_hover.append(
                f"<b>{z}</b><br>Review level: {m['level']}<br>Screening score: {m['screening_score']}<br>Population entered: {m['population'] or 'Not entered'}<br>Open requests: {m['open_requests']} (urgent: {m['urgent_requests']})<br>Open sanitation: {m['open_sanitation']} (critical: {m['critical_sanitation']})<br>Unavailable facilities: {m['unavailable_facilities']}<br>Poor/unavailable observations: {m['adverse_observations']}"
            )
            zone_sizes.append(22 + min(24, m["screening_score"] * 1.2))
            zone_colors.append("#d9534f" if m["level"] == "Priority review" else "#e5a000" if m["level"] == "Needs attention" else "#4c9f70" if m["level"] == "Monitor" else "#4f83cc")

        fig = go.Figure()
        # Light grid and perimeter make this usable as an offline camp plan.
        for v in range(0, 101, 10):
            fig.add_shape(type="line", x0=v, y0=0, x1=v, y1=100, line=dict(color="rgba(120,135,150,0.15)", width=1), layer="below")
            fig.add_shape(type="line", x0=0, y0=v, x1=100, y1=v, line=dict(color="rgba(120,135,150,0.15)", width=1), layer="below")
        fig.add_shape(type="rect", x0=0, y0=0, x1=100, y1=100, line=dict(color="#718096", width=2), fillcolor="rgba(235,240,245,0.08)")
        fig.add_trace(go.Scatter(x=zone_x, y=zone_y, mode="markers+text", text=zone_text, textposition="top center",
                                 name="Camp zones", hovertext=zone_hover, hoverinfo="text",
                                 marker=dict(size=zone_sizes, color=zone_colors, opacity=0.88, line=dict(color="white", width=2))))

        points = data.get("map_points", [])
        symbol_map = {"Shelter": "square", "Water point": "circle", "Toilet / latrine": "triangle-down", "Clinic": "cross",
                      "Food distribution": "diamond", "Help desk": "star", "Waste point": "hexagon", "Electricity": "x", "Other": "pentagon"}
        kind_list = sorted({str(p.get("kind", "Other")) for p in points})
        status_colors = {"Operational": "#247a57", "Limited": "#d68b00", "Unavailable": "#c43d3d"}
        for kind in kind_list:
            group = [p for p in points if str(p.get("kind", "Other")) == kind]
            fig.add_trace(go.Scatter(
                x=[float(p.get("x", 50)) for p in group], y=[float(p.get("y", 50)) for p in group],
                mode="markers", name=kind,
                text=[str(p.get("name", kind)) for p in group],
                hovertext=[f"<b>{p.get('name', kind)}</b><br>Type: {kind}<br>Zone: {p.get('zone','Unassigned')}<br>Status: {p.get('status','Operational')}<br>Note: {p.get('note','')}" for p in group],
                hoverinfo="text", marker=dict(size=15, symbol=symbol_map.get(kind, "circle"),
                    color=[status_colors.get(p.get("status", "Operational"), "#247a57") for p in group],
                    line=dict(color="white", width=1.5))))

        fig.update_layout(height=620, margin=dict(l=20, r=20, t=35, b=20), hovermode="closest",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                          plot_bgcolor="#fbfcfd", paper_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(range=[-3, 103], title="Camp layout — left to right", showgrid=False, zeroline=False, fixedrange=False),
                          yaxis=dict(range=[-3, 103], title="Camp layout — bottom to top", showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, fixedrange=False))
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
        st.markdown("**Map legend:** zone circles show the current screening level; infrastructure symbols show facility type; infrastructure colour shows operational status (green = operational, amber = limited, red = unavailable). Hover over any marker for its details.")
        unmapped_facilities = [f for f in data["facilities"] if not any(str(p.get("name", "")).casefold() == str(f.get("name", "")).casefold() for p in points)]
        if unmapped_facilities:
            st.info(f"{len(unmapped_facilities)} facility/facilities in the Facilities Register are not yet placed on the map. Add their positions in Zone Setup.")
        if any(z.casefold() not in profiles for z in zones):
            st.caption("Zones without manually entered coordinates are automatically arranged for display. Set accurate relative positions in Zone Setup.")
    else:
        st.info("No zones found yet. Start in Zone Setup or add a request, sanitation report or facility with a zone name.")

# ---------- Zone Setup ----------
elif page == "Zone Setup":
    st.subheader("Zone Setup & Map Editor")
    st.write("Define camp zones and place key infrastructure on the offline schematic. Coordinates use a simple 0–100 planning canvas, not GPS coordinates.")
    with st.expander("How to position the map", expanded=True):
        st.write("Imagine the camp as a rectangle. X=0 is the left edge and X=100 is the right edge. Y=0 is the bottom edge and Y=100 is the top edge. Enter approximate relative positions from the camp layout or a hand-drawn site plan.")

    st.markdown("#### Add or update a zone profile")
    with st.form("zone_profile_form", clear_on_submit=False):
        zone_name = st.text_input("Zone name", placeholder="e.g., Block A", key="zone_profile_name")
        zc1, zc2, zc3, zc4 = st.columns(4)
        with zc1:
            population = st.number_input("Estimated population", min_value=0, max_value=100000, value=0, step=10, key="zone_population")
        with zc2:
            households = st.number_input("Estimated households", min_value=0, max_value=50000, value=0, step=5, key="zone_households")
        with zc3:
            zx = st.number_input("Map X (0–100)", min_value=0.0, max_value=100.0, value=50.0, step=1.0, key="zone_x")
        with zc4:
            zy = st.number_input("Map Y (0–100)", min_value=0.0, max_value=100.0, value=50.0, step=1.0, key="zone_y")
        save_zone = st.form_submit_button("Save zone profile", type="primary")
    if save_zone:
        if not zone_name.strip():
            st.error("Enter a zone name.")
        else:
            existing = next((p for p in data["zone_profiles"] if str(p.get("zone", "")).casefold() == zone_name.strip().casefold()), None)
            profile = {"zone": zone_name.strip(), "population": int(population), "households": int(households), "x": float(zx), "y": float(zy), "updated": stamp()}
            if existing:
                existing.update(profile); save_data(); st.success("Zone profile updated.")
            else:
                add_record("zone_profiles", profile); st.success("Zone profile saved.")

    if data.get("zone_profiles"):
        st.dataframe(pd.DataFrame(data["zone_profiles"])[["zone", "population", "households", "x", "y", "updated"]], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Place infrastructure on the map")
    existing_zone_names = all_zone_names()
    zone_options = ["Unassigned"] + existing_zone_names
    with st.form("map_point_form", clear_on_submit=False):
        facility_name = st.text_input("Facility / location name", placeholder="e.g., Main water tank", key="map_facility_name")
        m1, m2, m3 = st.columns(3)
        with m1:
            kind = st.selectbox("Type", ["Shelter", "Water point", "Toilet / latrine", "Clinic", "Food distribution", "Help desk", "Waste point", "Electricity", "Other"], key="map_kind")
            map_zone = st.selectbox("Zone", zone_options, key="map_zone")
        with m2:
            mx = st.number_input("Map X (0–100)", min_value=0.0, max_value=100.0, value=50.0, step=1.0, key="map_x")
            map_status = st.selectbox("Operational status", ["Operational", "Limited", "Unavailable"], key="map_status")
        with m3:
            my = st.number_input("Map Y (0–100)", min_value=0.0, max_value=100.0, value=50.0, step=1.0, key="map_y")
            map_note = st.text_input("Note (optional)", key="map_note")
        save_point = st.form_submit_button("Place on live map", type="primary")
    if save_point:
        if not facility_name.strip():
            st.error("Enter a location name.")
        else:
            existing = next((p for p in data["map_points"] if str(p.get("name", "")).casefold() == facility_name.strip().casefold()), None)
            point = {"id": existing.get("id") if existing else make_id("MAP"), "name": facility_name.strip(), "kind": kind,
                     "zone": "" if map_zone == "Unassigned" else map_zone, "x": float(mx), "y": float(my),
                     "status": map_status, "note": map_note.strip(), "updated": stamp()}
            if existing:
                existing.update(point); save_data(); st.success("Map location updated.")
            else:
                add_record("map_points", point); st.success("Location placed on the live map.")

    if data.get("map_points"):
        st.markdown("#### Placed infrastructure")
        st.dataframe(pd.DataFrame(data["map_points"])[["name", "kind", "zone", "x", "y", "status", "note", "updated"]], use_container_width=True, hide_index=True)

# ---------- Needs Intelligence ----------
elif page == "Needs Intelligence":
    st.subheader("Needs Intelligence — anonymous zone pulse")
    st.write(
        "Record periodic, zone-level observations from paper checklists. "
        "Do not enter names, identity documents, diagnoses, or household-level sensitive details."
    )
    dimensions = ["Water access", "Food access", "Sanitation", "Shelter condition", "Healthcare access", "Accessibility"]
    ratings = ["Adequate", "Difficult", "Poor", "Unavailable", "Not assessed"]
    with st.form("needs_pulse_form", clear_on_submit=False):
        zone = st.text_input("Camp zone / block", key="field_line_811_text_input")
        observed_on = st.date_input("Observation date", value=date.today(), key="field_line_812_date_input")
        population_estimate = st.number_input("Approx. people in zone (optional)", min_value=0, max_value=100000, value=0, step=10, key="field_line_813_number_input")
        observations = {}
        cols = st.columns(2)
        for i, dimension in enumerate(dimensions):
            with cols[i % 2]:
                observations[dimension] = st.selectbox(dimension, ratings, index=4, key=f"pulse_{dimension}")
        notes = st.text_area("Non-identifying notes (optional)", max_chars=400, key="field_line_819_text_area")
        save_pulse = st.form_submit_button("Save zone observation")
    if save_pulse:
        if not zone.strip():
            st.error("Please enter a zone.")
        elif all(v == "Not assessed" for v in observations.values()):
            st.error("Assess at least one condition before saving.")
        else:
            add_record("needs_pulse", {
                "id": make_id("PULSE"), "zone": zone.strip(), "date": observed_on.isoformat(),
                "population_estimate": int(population_estimate), "observations": observations,
                "notes": notes.strip(), "created": stamp()
            })
            st.success("Anonymous zone observation saved.")

    st.markdown("#### Latest observations by zone")
    pulses = data.get("needs_pulse", [])
    if pulses:
        latest_by_zone = {}
        for p in sorted(pulses, key=lambda x: x.get("date", "")):
            latest_by_zone[p.get("zone", "Unknown")] = p
        rows = []
        for z, p in latest_by_zone.items():
            row = {"Zone": z, "Date": p.get("date", ""), "People (estimate)": p.get("population_estimate", 0)}
            row.update(p.get("observations", {}))
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Flag observed poor/unavailable conditions that have no matching open request.
        open_req_zones = {str(r.get("zone", "")).strip().lower() for r in data["requests"]
                          if r.get("status", "Open") not in ["Resolved", "Closed"]}
        flags = []
        for z, p in latest_by_zone.items():
            for dimension, rating in p.get("observations", {}).items():
                if rating in ["Poor", "Unavailable"]:
                    has_request = str(z).strip().lower() in open_req_zones
                    flags.append({"Zone": z, "Condition": dimension, "Observation": rating,
                                  "Open request in zone?": "Yes" if has_request else "No — verify access to help desk"})
        if flags:
            st.markdown("#### Conditions to verify")
            st.dataframe(pd.DataFrame(flags), use_container_width=True, hide_index=True)
            st.info("A missing request is not proof that a need is unmet. These are prompts for a respectful follow-up, not automatic conclusions.")
    else:
        st.info("No observations yet. Use a paper checklist and enter only aggregated, non-identifying observations.")

# ---------- Intervention Planner ----------
elif page == "Intervention Planner":
    st.subheader("Intervention Planner")
    st.caption("A transparent triage aid for staff review—not an automated decision about who receives aid.")
    st.markdown("#### Build a review queue")
    queue = []
    for r in data["requests"]:
        if r.get("status", "Open") in ["Resolved", "Closed"]:
            continue
        priority = {"Urgent": 4, "High": 3, "Routine": 1}.get(r.get("priority", "Routine"), 1)
        people = max(1, int(r.get("people_count", 0) or 1))
        try:
            age_days = max(0, (date.today() - date.fromisoformat(r.get("date", date.today().isoformat()))).days)
        except ValueError:
            age_days = 0
        score = priority * min(people, 100) * (1 + min(age_days, 14) / 14)
        queue.append({"Kind": "Request", "ID": r.get("id", ""), "Zone": r.get("zone", ""),
                      "Need": r.get("category", ""), "Priority": r.get("priority", ""),
                      "People": r.get("people_count", 0), "Days waiting": age_days,
                      "Review score": round(score, 1), "Reason": f"{r.get('priority')} priority; {people} people; {age_days} day(s)"})
    for s in data["sanitation"]:
        if s.get("status", "Open") == "Resolved":
            continue
        sev = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}.get(s.get("severity", "Medium"), 2)
        try:
            age_days = max(0, (date.today() - date.fromisoformat(s.get("date", date.today().isoformat()))).days)
        except ValueError:
            age_days = 0
        score = sev * 10 * (1 + min(age_days, 14) / 14)
        queue.append({"Kind": "Sanitation", "ID": s.get("id", ""), "Zone": s.get("zone", ""),
                      "Need": s.get("issue", ""), "Priority": s.get("severity", ""),
                      "People": "Not recorded", "Days waiting": age_days,
                      "Review score": round(score, 1), "Reason": f"{s.get('severity')} severity; {age_days} day(s)"})
    if queue:
        st.dataframe(pd.DataFrame(queue).sort_values("Review score", ascending=False),
                     use_container_width=True, hide_index=True)
        st.caption("Scores help sort a human review queue. They are not validated humanitarian standards; staff must check urgency, context, fairness and feasibility.")
    else:
        st.success("No open requests or sanitation reports to prioritise.")

    st.markdown("#### Resource allocation what-if")
    resources = data["resources"]
    if resources:
        selected = st.selectbox("Resource to model", [r["name"] for r in resources], key="field_line_907_selectbox")
        resource = next(r for r in resources if r["name"] == selected)
        total_available = float(resource.get("quantity", 0))
        st.write(f"Available: **{total_available:,.2f} {resource.get('unit', '')}**")
        zones_text = st.text_input("Zones (comma-separated)", value="Zone A, Zone B, Zone C", key="field_line_911_text_input")
        needs_text = st.text_input("Estimated demand per zone (comma-separated)", value="100, 200, 150", key="field_line_912_text_input")
        if st.button("Compare proportional allocation"):
            try:
                zones = [z.strip() for z in zones_text.split(",") if z.strip()]
                needs = [float(x.strip()) for x in needs_text.split(",") if x.strip()]
                if len(zones) != len(needs) or not zones or any(n < 0 for n in needs):
                    st.error("Enter the same number of zones and non-negative demand values.")
                elif sum(needs) == 0:
                    st.warning("Demand totals zero; no allocation can be calculated.")
                else:
                    allocations = [total_available * n / sum(needs) for n in needs]
                    result_df = pd.DataFrame({"Zone": zones, "Estimated demand": needs,
                                          f"Proportional allocation ({resource.get('unit','')})": allocations})
                    st.dataframe(result_df, use_container_width=True, hide_index=True)
                    st.caption("This is a mathematical what-if only. Confirm minimum needs, transport, access, and local relief standards before distribution.")
            except ValueError:
                st.error("Demand values must be numbers separated by commas.")
    else:
        st.info("Add resources in the Resources module to use the allocation what-if.")

# ---------- Camp Map & Trends ----------
elif page == "Camp Map & Trends":
    st.subheader("Camp Map & Trends")
    st.write("Use a schematic zone view (not a geographic map) unless verified camp coordinates/layout are available.")
    all_zones = sorted({str(x.get("zone", "")).strip() for section in ["requests", "sanitation", "facilities", "needs_pulse"]
                        for x in data.get(section, []) if str(x.get("zone", "")).strip()})
    if all_zones:
        zone_rows = []
        for z in all_zones:
            req_open = sum(1 for r in data["requests"] if str(r.get("zone", "")).strip() == z and r.get("status", "Open") not in ["Resolved", "Closed"])
            san_open = sum(1 for s in data["sanitation"] if str(s.get("zone", "")).strip() == z and s.get("status", "Open") != "Resolved")
            unavailable = sum(1 for f in data["facilities"] if str(f.get("zone", "")).strip() == z and f.get("status") == "Unavailable")
            zone_rows.append({"Zone": z, "Open requests": req_open, "Open sanitation reports": san_open,
                              "Unavailable facilities": unavailable, "Attention count": req_open + san_open + unavailable})
        zone_df = pd.DataFrame(zone_rows).sort_values("Attention count", ascending=False)
        st.markdown("#### Zone attention overview")
        st.bar_chart(zone_df.set_index("Zone")[["Open requests", "Open sanitation reports", "Unavailable facilities"]])
        st.dataframe(zone_df, use_container_width=True, hide_index=True)
    else:
        st.info("Add zone names to requests, sanitation reports or facilities to populate this view.")

    st.markdown("#### Historical observations")
    pulses = data.get("needs_pulse", [])
    if pulses:
        chosen_zone = st.selectbox("Zone to review", sorted({p.get("zone", "") for p in pulses}), key="field_line_956_selectbox")
        history = [p for p in pulses if p.get("zone") == chosen_zone]
        history_df = pd.DataFrame([{"Date": p.get("date", ""), **p.get("observations", {})} for p in history])
        st.dataframe(history_df.sort_values("Date"), use_container_width=True, hide_index=True)
        st.caption("Ratings are qualitative observations; do not average them as if they were precise measurements.")
    else:
        st.caption("Add anonymous observations in Needs Intelligence to see trends.")

# ---------- Admin / Backup ----------
elif page == "Admin & Backup":
    st.subheader("Admin & Backup")
    st.caption("This is a local prototype. Protect the laptop and backup file; use role controls and secure procedures before real deployment.")
    st.markdown("#### Update assistance request")
    reqs = data["requests"]
    if reqs:
        chosen = st.selectbox("Request ID", [r["id"] for r in reqs], key="field_line_971_selectbox")
        record = next(r for r in reqs if r["id"] == chosen)
        with st.form("update_request"):
            new_status = st.selectbox("Status", ["Open", "Assigned", "In progress", "Waiting", "Resolved", "Closed"], index=["Open", "Assigned", "In progress", "Waiting", "Resolved", "Closed"].index(record.get("status", "Open")), key="field_line_974_selectbox")
            new_priority = st.selectbox("Priority", ["Routine", "High", "Urgent"], index=["Routine", "High", "Urgent"].index(record.get("priority", "Routine")), key="field_line_975_selectbox")
            notes = st.text_area("Internal action note", value=record.get("notes", ""), key="field_line_976_text_area")
            update = st.form_submit_button("Update request")
        if update:
            previous_status = record.get("status", "Open")
            record.update({"status": new_status, "priority": new_priority, "notes": notes, "updated": stamp()})
            if new_status == "Resolved" and previous_status != "Resolved":
                record["resolved_at"] = stamp()
            elif new_status != "Resolved":
                record.pop("resolved_at", None)
            save_data()
            st.success("Request updated.")
    else:
        st.info("No requests yet.")
    st.markdown("#### Update sanitation report")
    reports = data["sanitation"]
    if reports:
        sid = st.selectbox("Sanitation report ID", [s["id"] for s in reports], key="field_line_992_selectbox")
        sr = next(s for s in reports if s["id"] == sid)
        with st.form("update_sanitation"):
            status = st.selectbox("Report status", ["Open", "Assigned", "In progress", "Resolved"], index=["Open", "Assigned", "In progress", "Resolved"].index(sr.get("status", "Open")), key="field_line_995_selectbox")
            action = st.text_area("Action taken", value=sr.get("action", ""), key="field_line_996_text_area")
            update_s = st.form_submit_button("Update report")
        if update_s:
            sr.update({"status": status, "action": action, "updated": stamp()})
            save_data(); st.success("Sanitation report updated.")
    st.markdown("#### Feedback review")
    feedback = data["feedback"]
    if feedback:
        fid = st.selectbox("Feedback ID", [f["id"] for f in feedback], key="field_line_1004_selectbox")
        fr = next(f for f in feedback if f["id"] == fid)
        with st.form("feedback_review"):
            fstatus = st.selectbox("Feedback status", ["Received", "Under review", "Action planned", "Completed", "Archived"], index=["Received", "Under review", "Action planned", "Completed", "Archived"].index(fr.get("status", "Received")), key="field_line_1007_selectbox")
            fnote = st.text_area("Admin note", value=fr.get("admin_note", ""), key="field_line_1008_text_area")
            update_f = st.form_submit_button("Update feedback")
        if update_f:
            fr.update({"status": fstatus, "admin_note": fnote})
            save_data(); st.success("Feedback updated.")
    st.divider()
    st.markdown("#### Data backup")
    st.write(f"Local file: `{DATA_FILE}`")
    st.download_button("Download JSON backup", data=json.dumps(data, indent=2, ensure_ascii=False), file_name=f"campcare_backup_{date.today().isoformat()}.json", mime="application/json")
    if st.button("Save all data now"):
        save_data(); st.success("Saved to local JSON file.")
    st.markdown("#### Record counts")
    st.json({key: len(data[key]) for key in DEFAULT_DATA if isinstance(data[key], list)})

st.divider()
st.caption("CAMPCARE is a prototype for coordination, analysis and record-keeping. It does not replace emergency services, clinical judgement, or official relief protocols.")
