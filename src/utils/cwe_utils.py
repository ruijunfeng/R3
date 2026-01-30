import re
import requests
from bs4 import BeautifulSoup

def get_cwe_description(cwe_id):
    url = f"https://cwe.mitre.org/data/definitions/{cwe_id}.html"
    response = requests.get(url)
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, "html.parser")
        # Extract description from the page structure
        description = soup.find("div", {"id": "Description"})
        return re.sub(r'^Description\s*\n+', '', description.get_text().strip()) if description else None
    return None

def get_cwe_name(cwe_id):
    url = f"https://cwe.mitre.org/data/definitions/{cwe_id}.html"
    response = requests.get(url)
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, "html.parser")
        # The title usually contains "CWE-XXX: Name"
        title = soup.find("title")
        if title:
            # Extract just the name part after the colon
            full_title = title.get_text()
            name = full_title.split(":", 1)[1].strip() if ":" in full_title else None
            if name and name.endswith(" (4.18)"):
                name = name[:-7]  # Remove last 7 characters " (4.18)"
            return name
    return None
