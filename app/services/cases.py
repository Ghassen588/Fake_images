"""Case storage: reports and uploaded images, encrypted, with retention limits."""
from __future__ import annotations

import copy
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from app.core import config, db, vault
from app.services import audit, duplicates, risk

log = logging.getLogger("forgescan.cases")

MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "BMP": "image/bmp", "TIFF": "image/tiff"}
DAY = 86400


class CaseError(ValueError):
    """Request that does not fit the case's current state; the message is safe to show."""


class NotFound(CaseError):
    pass


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat() if ts is not None else None


def image_path(case_id: str) -> Path:
    if not re.fullmatch(r"(PSP|IMG)-\d{8}-[0-9A-F]+", case_id):
        raise NotFound("No such case.")
    return config.settings.data_dir / "images" / f"{case_id}.bin"


def strip_report(report: dict) -> dict:
    """The report without embedded pictures (the heatmap can be recomputed from the image)."""
    r = copy.deepcopy(report)
    r["forensics"]["ela"].pop("heatmap", None)
    for holder in (r.get("authenticity"), r.get("portrait")):
        if holder:
            (holder.get("extra") or {}).pop("model_input", None)
    return r


def store(report: dict, data: bytes, actor: str, ip: str = "") -> None:
    """Compare with earlier cases, score, and save with the audit entry, in one transaction.
    Adds `links` and `risk` to the report; on any failure nothing is kept."""
    case_id, now = report["scan_id"], time.time()
    path = image_path(case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    features = duplicates.extract(report, data)
    image = vault.seal(data, f"{case_id}/image")
    s = config.settings
    with path.open("xb") as fh:
        fh.write(image)
    try:
        with db.connect(write=True) as conn:
            report["links"] = duplicates.find(conn, features)
            report["risk"] = risk.assess(report)
            advice = report["risk"]["recommendation"]
            due = now + 3600 * (s.urgent_review_hours if advice == "reject" else s.review_hours)
            blob = vault.seal_json(strip_report(report), f"{case_id}/report")
            conn.execute("INSERT INTO cases (id, created_at, created_by, mode, report, image, score, recommendation, due_at) "
                         "VALUES (?,?,?,?,?,1,?,?,?)",
                         (case_id, now, actor, report["mode"], blob, report["risk"]["score"], advice, due))
            duplicates.save(conn, case_id, features, report["links"])
            audit.append(conn, actor, "scan", case_id, ip, mode=report["mode"], stored=True)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


_LIST = ("id, created_at, created_by, mode, image, score, recommendation, status, due_at, assignee, decision, label, "
         "decided_by, second_by, closed_at")
FILTERS = {"active": "status <> 'closed'", "open": "status = 'open'", "claimed": "status = 'claimed'",
           "second_review": "status = 'second_review'", "closed": "status = 'closed'", "all": "1"}


def _summary(row) -> dict:
    d = {k: row[k] for k in row.keys() if k not in ("report", "features", "face", "file_idx", "number_idx")}
    d["overdue"] = row["status"] != "closed" and row["due_at"] is not None and row["due_at"] < time.time()
    for key in ("created_at", "due_at", "closed_at"):
        d[key] = _iso(row[key])
    d["image"] = bool(row["image"])
    return d


def search(status: str = "active", limit: int = 50, offset: int = 0) -> dict:
    where = FILTERS[status]
    with db.connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM cases WHERE {where}").fetchone()[0]
        rows = conn.execute(f"SELECT {_LIST} FROM cases WHERE {where} ORDER BY status = 'closed', score DESC, created_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return {"total": total, "cases": [_summary(r) for r in rows]}


def get(case_id: str, actor: str, ip: str = "") -> dict:
    with db.connect(write=True) as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise NotFound("No such case.")
        links = duplicates.links_of(conn, case_id)
        audit.append(conn, actor, "case.view", case_id, ip)
    return {**_summary(row), "links": links, "report": vault.open_json(row["report"], f"{case_id}/report")}


def get_image(case_id: str, actor: str, ip: str = "") -> tuple[bytes, str]:
    with db.connect(write=True) as conn:
        row = conn.execute("SELECT report, image FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise NotFound("No such case.")
        path = image_path(case_id)
        if not row["image"] or not path.exists():
            raise NotFound("The image was deleted at the end of its retention period.")
        audit.append(conn, actor, "case.image", case_id, ip)
    fmt = vault.open_json(row["report"], f"{case_id}/report")["file"]["format"]
    return vault.open_(path.read_bytes(), f"{case_id}/image"), MEDIA.get(fmt, "application/octet-stream")


def delete(case_id: str, actor: str, ip: str = "") -> None:
    path = image_path(case_id)
    path.unlink(missing_ok=True)      # first, so a failure never leaves an image without a case
    with db.connect(write=True) as conn:
        if not conn.execute("DELETE FROM cases WHERE id = ?", (case_id,)).rowcount:
            raise NotFound("No such case.")
        audit.append(conn, actor, "case.delete", case_id, ip)


def purge(now: float | None = None) -> dict:
    """Apply the retention limits: images first, whole cases later; also removes orphan files."""
    now, s = now or time.time(), config.settings
    with db.connect() as conn:
        images = [r["id"] for r in conn.execute("SELECT id FROM cases WHERE image = 1 AND created_at < ?",
                                                (now - s.image_retention_days * DAY,))]
        expired = [r["id"] for r in conn.execute("SELECT id FROM cases WHERE created_at < ?",
                                                 (now - s.case_retention_days * DAY,))]
        faces = [r["id"] for r in conn.execute("SELECT id FROM cases WHERE face IS NOT NULL AND created_at < ?",
                                               (now - s.face_retention_days * DAY,))]
        known = {r["id"] for r in conn.execute("SELECT id FROM cases")}
    for case_id in {*images, *expired}:
        image_path(case_id).unlink(missing_ok=True)
    orphans = 0
    for path in (s.data_dir / "images").glob("*.bin"):
        if path.stem not in known and now - path.stat().st_mtime > 3600:   # not one being stored right now
            path.unlink(missing_ok=True)
            orphans += 1
    if images or faces or expired or orphans:
        with db.connect(write=True) as conn:
            conn.executemany("UPDATE cases SET image = 0 WHERE id = ?", [(i,) for i in images])
            conn.executemany("UPDATE cases SET face = NULL WHERE id = ?", [(i,) for i in faces])
            conn.executemany("DELETE FROM cases WHERE id = ?", [(i,) for i in expired])
            audit.append(conn, "system", "retention.purge", "", "", images=len(images), faces=len(faces),
                         cases=len(expired), orphans=orphans)
    return {"images": len(images), "faces": len(faces), "cases": len(expired), "orphans": orphans}


def start_purger(stop: threading.Event) -> threading.Thread:
    def loop() -> None:
        while True:
            try:
                purge()
            except Exception:
                log.exception("Retention purge failed; retrying in an hour")
            if stop.wait(3600):
                return
    thread = threading.Thread(target=loop, name="retention", daemon=True)
    thread.start()
    return thread
