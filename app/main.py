import json
import os
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.agent.core import run_batch

app = FastAPI(title="Indirect Tax Compliance Agent", version="0.1.0")

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


class AnalyzeRequest(BaseModel):
    jurisdiction: str  # "vat_eu" or "gst_india"
    invoices: Optional[list[dict]] = None  # if omitted, uses bundled sample data
    use_llm: bool = True  # set False to force deterministic template reasoning only
    include_naive_comparison: bool = False  # adds a naive single-call RAG answer per invoice, for before/after comparison


@app.get("/sample/{jurisdiction}")
def get_sample(jurisdiction: str):
    filename = "sample_invoices_vat.json" if jurisdiction == "vat_eu" else "sample_invoices_gst.json"
    path = os.path.join(_DATA_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Unknown jurisdiction")
    with open(path) as f:
        return json.load(f)


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if req.jurisdiction not in ("vat_eu", "gst_india"):
        raise HTTPException(status_code=400, detail="jurisdiction must be 'vat_eu' or 'gst_india'")

    invoices = req.invoices
    if invoices is None:
        filename = "sample_invoices_vat.json" if req.jurisdiction == "vat_eu" else "sample_invoices_gst.json"
        with open(os.path.join(_DATA_DIR, filename)) as f:
            invoices = json.load(f)

    memo = run_batch(req.jurisdiction, invoices, use_llm=req.use_llm, include_naive_comparison=req.include_naive_comparison)
    return memo


@app.get("/health")
def health():
    from app.tools import llm_client
    return {"status": "ok", "vultr_llm_configured": llm_client.is_configured()}


@app.get("/rag-status")
def rag_status():
    """Shows live status of the Vultr-hosted vector store collections, so
    this can be pulled up on screen during the demo to prove the RAG path
    is actually wired to Vultr's infrastructure, not just local files."""
    from app.tools import vultr_vector_store as vs
    from app.agent.core import _COLLECTION_ENV, _collection_id_for

    if not vs.is_configured():
        return {"configured": False, "detail": "VULTR_API_KEY is not set."}

    result = {"configured": True, "jurisdictions": {}}
    for jurisdiction, env_var in _COLLECTION_ENV.items():
        collection_id = _collection_id_for(jurisdiction)
        entry = {"collection_id": collection_id, "env_var": env_var}
        if collection_id:
            try:
                files = vs.list_files(collection_id)
                entry["status"] = "live"
                entry["file_count"] = len(files)
                entry["files"] = [f.get("filename", f.get("name", "?")) for f in files]
            except Exception as e:
                entry["status"] = "error"
                entry["error"] = str(e)
        else:
            entry["status"] = "not_configured"
        result["jurisdictions"][jurisdiction] = entry
    return result
