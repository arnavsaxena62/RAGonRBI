from pathlib import Path

import requests
from bs4 import BeautifulSoup as bs4
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

URL = "https://www.rbi.org.in/scripts/BS_CircularIndexDisplay.aspx?Id="
OUT = Path("raw")
OUT.mkdir(exist_ok=True)
START, END = 12778, 13805


@retry(
    retry=retry_if_exception_type(requests.RequestException),
    stop=stop_after_attempt(5),
    wait=wait_exponential(max=30),
    reraise=True,
)
def download_circular(circular_id):
    response = requests.get(
        URL + str(circular_id), timeout=30, headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()
    soup = bs4(response.text, "html.parser")
    table = soup.find("table", class_="td")
    if table is None:
        print("no matching table for", circular_id)
        return
    (OUT / f"{circular_id}.txt").write_text(
        table.get_text("\n", strip=True), encoding="utf-8"
    )
    print("wrote", circular_id)


for i in range(START, START + 150 + 1):
    try:
        download_circular(i)
    except requests.RequestException as e:
        print("failed", i, e)
