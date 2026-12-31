"""See your Life X-ray 2.0 - API server.

    uvicorn app.main:app --port 8000      (run from the backend folder)
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .core.config import API_TOKEN, FRONTEND_DIST
from .core.db import init_db
from .mirror.router import router as mirror_router
from .routers.api import router

app = FastAPI(title="See your Life X-ray", version="3.0.0",
              description="Clinical Assistant (ECG, chest X-ray, CT 3D body, camera vital signs) and Anatomy Mirror.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def token_guard(request: Request, call_next):
    """Optional shared token for hospital networks (set LIFEXRAY_TOKEN)."""
    if API_TOKEN and request.url.path.startswith("/api") and request.url.path != "/api/health":
        sent = request.headers.get("x-api-token") or request.query_params.get("token")
        if sent != API_TOKEN:
            return JSONResponse({"detail": "Missing or wrong access token."}, status_code=401)
    return await call_next(request)


@app.on_event("startup")
def _startup():
    init_db()
    from .core.engines import resume_ct_jobs
    resume_ct_jobs()


app.include_router(router)
app.include_router(mirror_router)

if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
    _static = StaticFiles(directory=FRONTEND_DIST)

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = FRONTEND_DIST / path
        if path and FRONTEND_DIST in f.resolve().parents:
            if f.is_file():
                return FileResponse(f)
            if f.is_dir() and (f / "index.html").is_file():          # the Anatomy Mirror lives in /mirror/
                if not path.endswith("/"):
                    return RedirectResponse("/" + path + "/")
                return FileResponse(f / "index.html")
        return FileResponse(FRONTEND_DIST / "index.html")
