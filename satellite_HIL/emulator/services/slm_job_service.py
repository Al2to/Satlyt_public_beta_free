import base64
import time
import uuid
import json


class SlmJobService:
    def __init__(self, state, max_chunk_bytes=1024, max_upload_bytes=2 * 1024 * 1024):
        self.state = state
        self.max_chunk_bytes = max_chunk_bytes
        self.max_upload_bytes = max_upload_bytes

    @staticmethod
    def _split_bytes(data, chunk_size):
        return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    async def inject_packets_to_source(self, job):
        src = job["src_node"]
        ws = self.state.node_ws.get(src)
        if not ws:
            raise RuntimeError(f"source node not connected: {src}")

        now = time.time()
        chunks = self._split_bytes(job["content_bytes"], self.max_chunk_bytes)
        total = len(chunks)

        for idx, chunk in enumerate(chunks):
            packet = {
                "id": f"{job['job_id']}-chunk-{idx}",
                "src": src,
                "dst": job["dst_node"],
                "path": [src],
                "hops": 0,
                "ttl": 24,
                "created_at": now,
                "payload": {
                    "type": "slm_chunk",
                    "job_id": job["job_id"],
                    "filename": job["filename"],
                    "mime_type": job["mime_type"],
                    "chunk_id": idx,
                    "total_chunks": total,
                    "data_b64": base64.b64encode(chunk).decode("ascii"),
                    "source_node": src,
                },
            }
            await ws.send_str(json.dumps({"type": "packet", "payload": packet}))

        job["chunks_total"] = total
        job["chunks_injected"] = total
        job["status"] = "in_transit"
        job["updated_at"] = time.time()
        job["content_bytes"] = None

    async def create_job(
        self,
        src_node,
        dst_node,
        filename,
        mime_type,
        content_b64=None,
        content_text=None,
        content_bytes=None,
    ):
        if not (src_node and dst_node):
            return {"ok": False, "reason": "src_node and dst_node required", "status": 400}

        raw = None
        if content_bytes is not None:
            if isinstance(content_bytes, bytes):
                raw = content_bytes
            else:
                return {"ok": False, "reason": "content_bytes must be bytes", "status": 400}
        elif content_text is not None:
            if not isinstance(content_text, str):
                return {"ok": False, "reason": "content_text must be string", "status": 400}
            raw = content_text.encode("utf-8")
        else:
            if not content_b64:
                return {"ok": False, "reason": "one of content_b64|content_text|content_bytes required", "status": 400}
            try:
                raw = base64.b64decode(content_b64)
            except Exception:
                return {"ok": False, "reason": "invalid base64", "status": 400}

        if len(raw) == 0:
            return {"ok": False, "reason": "empty payload", "status": 400}
        if len(raw) > self.max_upload_bytes:
            return {
                "ok": False,
                "reason": f"payload too large (> {self.max_upload_bytes} bytes)",
                "status": 400,
            }
        if src_node not in self.state.node_ws:
            return {"ok": False, "reason": f"source node not connected: {src_node}", "status": 400}

        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        job = {
            "job_id": job_id,
            "schema_version": "slm-job-v1",
            "src_node": src_node,
            "dst_node": dst_node,
            "filename": filename or "input.bin",
            "mime_type": mime_type or "application/octet-stream",
            "bytes_total": len(raw),
            "status": "queued",
            "submitted_at": now,
            "updated_at": now,
            "chunks_total": 0,
            "chunks_injected": 0,
            "result": None,
            "result_node": None,
            "error": None,
            "content_bytes": raw,
        }
        self.state.slm_jobs[job_id] = job

        try:
            await self.inject_packets_to_source(job)
        except Exception as e:
            job["status"] = "failed"
            job["error"] = str(e)
            job["updated_at"] = time.time()
            return {"ok": False, "reason": str(e), "status": 500}

        return {"ok": True, "job_id": job_id, "chunks_total": job["chunks_total"]}

    def list_jobs(self):
        jobs = []
        for j in self.state.slm_jobs.values():
            jobs.append({
                "job_id": j["job_id"],
                "src_node": j["src_node"],
                "dst_node": j["dst_node"],
                "filename": j["filename"],
                "mime_type": j["mime_type"],
                "bytes_total": j["bytes_total"],
                "status": j["status"],
                "submitted_at": j["submitted_at"],
                "updated_at": j["updated_at"],
                "chunks_total": j["chunks_total"],
                "chunks_injected": j["chunks_injected"],
                "result_node": j["result_node"],
                "error": j["error"],
            })
        jobs.sort(key=lambda x: x["submitted_at"], reverse=True)
        return {"jobs": jobs}

    def get_job(self, job_id):
        job = self.state.slm_jobs.get(job_id)
        if not job:
            return None
        return {
            "job_id": job["job_id"],
            "schema_version": job["schema_version"],
            "src_node": job["src_node"],
            "dst_node": job["dst_node"],
            "filename": job["filename"],
            "mime_type": job["mime_type"],
            "bytes_total": job["bytes_total"],
            "status": job["status"],
            "submitted_at": job["submitted_at"],
            "updated_at": job["updated_at"],
            "chunks_total": job["chunks_total"],
            "chunks_injected": job["chunks_injected"],
            "result_node": job["result_node"],
            "result": job["result"],
            "error": job["error"],
        }

    def post_result(self, job_id, node_id, status, result=None, error=None):
        job = self.state.slm_jobs.get(job_id)
        if not job:
            return {"ok": False, "reason": "job not found", "status": 404}
        if status not in {"processing", "done", "failed"}:
            return {"ok": False, "reason": "invalid status", "status": 400}

        job["result_node"] = node_id
        if result is not None:
            job["result"] = result
        if error is not None:
            job["error"] = error
        job["status"] = status
        job["updated_at"] = time.time()
        return {"ok": True}
