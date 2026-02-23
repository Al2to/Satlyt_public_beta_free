import asyncio
import base64
import os
import time

import slm_worker


class SlmChunkProcessor:
    def __init__(self, node_id, inbox_root="slm_inbox"):
        self.node_id = node_id
        self.slm_inbox_dir = os.path.join(inbox_root, node_id)
        os.makedirs(self.slm_inbox_dir, exist_ok=True)
        self.jobs = {}

    async def handle_chunk_packet(self, packet, post_result_cb):
        payload = packet.get("payload", {})
        job_id = payload.get("job_id")
        filename = payload.get("filename", "input.bin")
        mime_type = payload.get("mime_type", "application/octet-stream")
        chunk_id = payload.get("chunk_id")
        total_chunks = payload.get("total_chunks")
        data_b64 = payload.get("data_b64")

        if job_id is None or chunk_id is None or total_chunks is None or data_b64 is None:
            return

        try:
            chunk_bytes = base64.b64decode(data_b64)
        except Exception:
            return

        state = self.jobs.setdefault(job_id, {
            "filename": filename,
            "mime_type": mime_type,
            "total_chunks": int(total_chunks),
            "chunks": {},
            "started_at": time.time(),
            "done": False,
        })
        state["chunks"][int(chunk_id)] = chunk_bytes

        if state["done"]:
            return
        if len(state["chunks"]) != state["total_chunks"]:
            return

        ordered = []
        for i in range(state["total_chunks"]):
            if i not in state["chunks"]:
                return
            ordered.append(state["chunks"][i])

        data = b"".join(ordered)
        job_dir = os.path.join(self.slm_inbox_dir, job_id)
        os.makedirs(job_dir, exist_ok=True)
        file_path = os.path.join(job_dir, state["filename"])
        with open(file_path, "wb") as f:
            f.write(data)

        state["done"] = True
        await post_result_cb(job_id, status="processing", result=None, error=None)
        asyncio.create_task(self._process_reassembled(job_id, file_path, state["mime_type"], post_result_cb))

    async def _process_reassembled(self, job_id, file_path, mime_type, post_result_cb):
        try:
            result = slm_worker.process_file(file_path, mime_type=mime_type, params=None)
            await post_result_cb(job_id, status="done", result=result, error=None)
            print(f"[{self.node_id}] SLM processed job {job_id}")
        except Exception as e:
            await post_result_cb(job_id, status="failed", result=None, error=str(e))
            print(f"[{self.node_id}] SLM processing failed for {job_id}: {e}")
