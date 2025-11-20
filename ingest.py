# ingest.py

import os
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


CSE_COURSES_URL = "https://catalog.uconn.edu/undergraduate/courses/cse/"
CS_BS_PROGRAM_URL = "https://catalog.uconn.edu/undergraduate/engineering/computer-science-bs/"
CONCENTRATIONS_URL = "https://computing.engineering.uconn.edu/undergraduate/major-programs/undergraduate-course-concentrations/"

DATA_DIR = Path("data")
COURSES_JSON_PATH = DATA_DIR / "courses.json"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
MANUAL_COURSES_PATH = DATA_DIR / "manual_courses.json"


def fetch_html(url: str) -> str:
    print(f"[ingest] Fetching {url}")
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.text


def normalize_space(text: str) -> str:
    if not text:
        return ""
    return " ".join(text.split())


# ========= CSE COURSES PARSER (FIXED FOR NEW CATALOG LAYOUT) =========

COURSE_HEADER_RE = re.compile(
    r"^(CSE\s+\d{4}[A-Z]?)\.\s+(.+?)\.\s+\(([^)]+Credits?)\)$"
)


def extract_prereq_codes_from_enrollment_line(line: str) -> list[str]:
    """
    Given the text after 'Enrollment Requirements:', return a list of CSE course codes.
    We *exclude* codes that only appear in 'Not open to...' / 'open only...' sections.
    """
    remainder = line.strip()

    # Cut off parts that describe restrictions but not prerequisites
    lower = remainder.lower()
    cut_markers = [
        " not open",    # "Not open to students who..."
        "; open only",  # "; open only to ..."
        " open only",   # "open only to ..."
        " may not be taken",  # "may not be taken out of sequence..."
    ]
    cut_idx = len(remainder)
    for marker in cut_markers:
        idx = lower.find(marker)
        if idx != -1 and idx < cut_idx:
            cut_idx = idx

    core = remainder[:cut_idx]

    prereqs: list[str] = []
    # Match things like 'CSE 1010', 'CSE1729', or bare '1729'
    for m in re.finditer(r"(CSE\s*)?(\d{4}[A-Z]?)", core):
        num = m.group(2)
        code = f"CSE {num}"
        if code not in prereqs:
            prereqs.append(code)

    return prereqs


def parse_cse_courses(html: str) -> list[dict]:
    """
    Parse the CSE course list from the new-style catalog page.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Anchor to the CSE page content
    h1 = soup.find("h1", string=lambda s: s and "Computer Science and Engineering (CSE)" in s)
    if not h1:
        # Fallback to entire document if structure changes again
        root_iter = soup.find_all(True)
    else:
        root_iter = h1.find_all_next()

    courses: list[dict] = []
    current = None
    desc_lines: list[str] = []

    for el in root_iter:
        # Skip navigation/boilerplate tags
        if el.name in {"script", "style", "nav", "header", "footer"}:
            continue

        text = normalize_space(el.get_text(" ", strip=True))
        if not text:
            continue

        # Detect a new course header
        m = COURSE_HEADER_RE.match(text)
        if m:
            # Flush previous course
            if current is not None:
                current["description"] = " ".join(desc_lines).strip()
                courses.append(current)

            code = normalize_space(m.group(1))  # e.g. "CSE 1010"
            title = m.group(2).strip()

            current = {
                "course_code": code,
                "title": title,
                "description": "",
                "prerequisites": [],
                "recommended_prep": "",
                "categories": ["course"],
                "source": CSE_COURSES_URL,
            }
            desc_lines = []
            continue

        # Ignore text before the first course
        if current is None:
            continue

        lower = text.lower()

        if lower.startswith("enrollment requirements:"):
            after_label = text.split(":", 1)[1].strip()
            # Add full line to description
            desc_lines.append(text)
            # Extract prereq codes from the "core" portion
            prereqs = extract_prereq_codes_from_enrollment_line(after_label)
            for code in prereqs:
                if code not in current["prerequisites"]:
                    current["prerequisites"].append(code)
            continue

        if lower.startswith("recommended preparation:") or lower.startswith("recommended prep:"):
            current["recommended_prep"] = text.split(":", 1)[1].strip()
            desc_lines.append(text)
            continue

        # Generic description line
        desc_lines.append(text)

        # Heuristic stop
        if "© 202" in text or "Back to top" in text:
            break

    # Flush last course
    if current is not None:
        current["description"] = " ".join(desc_lines).strip()
        courses.append(current)

    print(f"[ingest] Parsed {len(courses)} CSE courses")
    return courses


# ========= PROGRAM REQUIREMENTS PARSER =========

def parse_cs_bs_program(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    # Anchor to the 'Computer Science (BS)' heading
    h1 = soup.find("h1", string=lambda s: s and "Computer Science (BS)" in s)
    if not h1:
        h1 = soup.find("h1")  # fallback

    texts = []
    for el in h1.find_all_next():
        if el.name in {"script", "style", "nav", "header", "footer"}:
            continue
        text = normalize_space(el.get_text(" ", strip=True))
        if not text:
            continue

        # Stop at site-wide footer marker
        if text.startswith("© 202") or "Download PDF of the entire" in text:
            break

        texts.append(text)

    desc = " ".join(texts).strip()
    print("[ingest] Parsed CS BS program overview")

    return {
        "course_code": "CS_BS_PROGRAM",
        "title": "B.S. in Computer Science Program Requirements",
        "description": desc,
        "prerequisites": [],
        "recommended_prep": "",
        "categories": ["program_requirements"],
        "source": CS_BS_PROGRAM_URL,
    }


# ========= CONCENTRATIONS PARSER =========

def parse_concentrations(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")

    conc_entries: list[dict] = []

    code_by_title = {
        "Algorithms and Theory": "CONC_ALGORITHMS_AND_THEORY",
        "Systems and Networks": "CONC_SYSTEMS_AND_NETWORKS",
        "Cybersecurity": "CONC_CYBERSECURITY",
        "Bioinformatics": "CONC_BIOINFORMATICS",
        "Software Design and Development": "CONC_SOFTWARE_DESIGN_AND_DEVELOPMENT",
        "Software Design for Mobile Computing": "CONC_SOFTWARE_DESIGN_FOR_MOBILE_COMPUTING",
        "Artificial Intelligence": "CONC_ARTIFICIAL_INTELLIGENCE",
        "Naval Science and Technology": "CONC_NAVAL_SCIENCE_AND_TECHNOLOGY",
        "Unspecialized": "CONC_UNSPECIALIZED",
        "Individually Designed": "CONC_INDIVIDUALLY_DESIGNED",
    }

    for heading in soup.find_all(["h2", "h3"]):
        title = heading.get_text(strip=True)
        if title not in code_by_title:
            continue

        code = code_by_title[title]
        paras: list[str] = []
        for sib in heading.find_next_siblings():
            if sib.name in {"h2", "h3"}:
                break
            if sib.name in {"script", "style"}:
                continue
            text = normalize_space(sib.get_text(" ", strip=True))
            if text:
                paras.append(text)

        desc = " ".join(paras).strip()

        conc_entries.append(
            {
                "course_code": code,
                "title": title,
                "description": desc,
                "prerequisites": [],
                "recommended_prep": "",
                "categories": ["concentration"],
                "source": CONCENTRATIONS_URL,
            }
        )

    print(f"[ingest] Parsed {len(conc_entries)} concentration entries")
    return conc_entries


# ========= MANUAL COURSES (OPTIONAL) =========

def load_manual_courses() -> list[dict]:
    if not MANUAL_COURSES_PATH.exists():
        print("[ingest] No manual_courses.json found, skipping manual courses.")
        return []

    with open(MANUAL_COURSES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"[ingest] Loaded {len(data)} manual course entries")
    return data


# ========= VECTOR STORE BUILDING (FREE EMBEDDINGS) =========

def build_faiss_index(courses: list[dict]) -> None:
    texts = []
    metadatas = []

    for entry in courses:
        text = f"{entry['course_code']} - {entry['title']}\n{entry['description']}"
        texts.append(text)
        metadatas.append(
            {
                "course_code": entry["course_code"],
                "title": entry["title"],
                "categories": entry.get("categories", []),
                "source": entry.get("source", ""),
            }
        )

    print(f"[ingest] Building FAISS vectorstore with {len(texts)} documents")

    # FREE local model – *no* OpenAI key needed
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vs = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(FAISS_INDEX_DIR))
    print(f"[ingest] Saved FAISS index to {FAISS_INDEX_DIR}")


# ========= MAIN =========

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch pages
    cse_html = fetch_html(CSE_COURSES_URL)
    program_html = fetch_html(CS_BS_PROGRAM_URL)
    conc_html = fetch_html(CONCENTRATIONS_URL)

    # Parse
    cse_courses = parse_cse_courses(cse_html)
    program_entry = parse_cs_bs_program(program_html)
    concentrations = parse_concentrations(conc_html)
    manual_courses = load_manual_courses()

    # Merge everything
    all_entries = cse_courses + [program_entry] + concentrations + manual_courses
    print(f"[ingest] Merged total of {len(all_entries)} course entries")

    with open(COURSES_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_entries, f, indent=2, ensure_ascii=False)

    print(f"[ingest] Wrote canonical courses.json to {COURSES_JSON_PATH}")

    # Build FAISS
    build_faiss_index(all_entries)

    print("[ingest] Ingestion complete ✅")


if __name__ == "__main__":
    main()
