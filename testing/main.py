import json
import os
import random
import sqlite3 as sq
import time
from pathlib import Path

import requests

MODEL = "mistralai/mistral-nemo"
API_KEY = os.environ["LLM_API_KEY"]
URL = os.environ["LLM_API_BASE"].rstrip("/") + "/chat/completions"
OUT = Path("./testing/questions.jsonl")
TARGET = 150

PROMPT = """Below is a chunk from an RBI document.
Write one question a user might ask that this chunk answers.
Use your own words. It must make sense without seeing the chunk, so name the subject and the type of institution. Never refer to "the chunk" or paragraph numbers.
Copy the sentence that answers it exactly from the chunk.
Reply only with JSON: {"question": "...", "answer": "..."}
If the chunk has no clear answerable fact, reply only with SKIP.

Chunk:
"""


def ask(prompt):
    r = requests.post(
        URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


conn = sq.connect("./naiiveRAG/db.db")
rows = conn.execute("select id, source, text from vectors").fetchall()
random.shuffle(rows)

done = set()
if OUT.exists():
    done = {json.loads(line)["chunk_id"] for line in OUT.open(encoding="utf-8")}

count = len(done)
with OUT.open("a", encoding="utf-8") as f:
    for chunk_id, source, text in rows:
        if count >= TARGET:
            break
        if chunk_id in done:
            continue
        try:
            reply = ask(PROMPT + text)
            time.sleep(2)
            if reply.strip() == "SKIP":
                continue
            data = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
            question, answer = data["question"], data["answer"]
            if answer not in text:
                print(chunk_id, "answer not found in chunk")
                continue
        except Exception as e:
            print(chunk_id, e)
            time.sleep(5)
            continue
        f.write(
            json.dumps(
                {
                    "chunk_id": chunk_id,
                    "source": source,
                    "question": question,
                    "answer": answer,
                }
            )
            + "\n"
        )
        f.flush()
        count += 1
        print(count, question)
