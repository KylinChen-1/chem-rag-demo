"""FastAPI 应用：基于 LightRAG + GPT5 的问答网页后端"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from openai import AsyncOpenAI


def _patch_lightrag_utils_namespace() -> None:
    """Hotfix for lightrag<=0.1.0 versions missing utils symbols."""

    try:
        import lightrag
    except ImportError:
        return

    if getattr(lightrag, "_utils_namespace_patched", False):
        return

    try:
        utils_pkg = importlib.import_module("lightrag.utils")
    except ModuleNotFoundError:
        return

    if hasattr(utils_pkg, "EmbeddingFunc"):
        lightrag._utils_namespace_patched = True
        return

    legacy_utils_path = Path(lightrag.__file__).with_name("utils.py")
    if not legacy_utils_path.exists():
        return

    spec = importlib.util.spec_from_file_location(
        "lightrag._legacy_utils_patch", legacy_utils_path
    )
    if spec is None or spec.loader is None:
        return

    legacy_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy_module
    spec.loader.exec_module(legacy_module)

    exported_names = [
        name for name in dir(legacy_module) if not name.startswith("_")
    ]
    for name in exported_names:
        if not hasattr(utils_pkg, name):
            setattr(utils_pkg, name, getattr(legacy_module, name))

    utils_all = getattr(utils_pkg, "__all__", None)
    if isinstance(utils_all, list):
        for name in exported_names:
            if name not in utils_all:
                utils_all.append(name)

    lightrag._utils_namespace_patched = True


_patch_lightrag_utils_namespace()

from lightrag.base import QueryParam
from lightrag.lightrag import LightRAG


DEFAULT_GPT_MODEL = os.environ.get("GPT5_MODEL", "gpt-5.1-mini")
DEFAULT_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
RAG_STORAGE_DIR = Path(
    os.environ.get(
        "RAG_STORAGE_DIR",
        str(Path(__file__).resolve().parent.parent.parent / "output" / "rag_storage"),
    )
)


class GPT5Client:
    """封装 GPT5 (OpenAI) 调用，符合 LightRAG llm_model_func 接口"""

    def __init__(self, model: str = DEFAULT_GPT_MODEL) -> None:
        self.client = AsyncOpenAI()
        self.model = model

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[List[Dict[str, Any]]] = None,
        keyword_extraction: Optional[bool] = False,
        **kwargs: Any,
    ) -> str:
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        kwargs.pop("hashing_kv", None)
        kwargs.pop("openai_client_configs", None)
        kwargs.pop("keyword_extraction", None)

        completion = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.2),
            max_tokens=kwargs.get("max_tokens", 1024),
            top_p=kwargs.get("top_p", 0.9),
        )
        return completion.choices[0].message.content or ""


class EmbeddingClient:
    """封装 OpenAI Embedding 接口供 LightRAG 使用"""

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.client = AsyncOpenAI()
        self.model = model

    async def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        response = await self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class RAGWebService:
    """负责加载 LightRAG 并对外提供问答能力"""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self._init_lock = asyncio.Lock()
        self._lightrag: Optional[LightRAG] = None
        self._llm_client = GPT5Client()
        self._embedding_client = EmbeddingClient()

    async def _ensure_initialized(self) -> None:
        if self._lightrag is not None:
            return

        async with self._init_lock:
            if self._lightrag is not None:
                return

            if not self.storage_dir.exists():
                raise FileNotFoundError(
                    f"未找到 LightRAG 存储目录：{self.storage_dir}"
                )

            self._lightrag = LightRAG(
                working_dir=str(self.storage_dir),
                llm_model_func=self._llm_client.complete,
                embedding_func=self._embedding_client.embed,
                enable_llm_cache=False,
            )
            await self._lightrag.initialize_storages()

    async def ask(self, question: str, mode: str = "mix") -> str:
        if not question.strip():
            raise ValueError("问题不能为空")

        await self._ensure_initialized()
        assert self._lightrag is not None
        param = QueryParam(mode=mode)
        return await self._lightrag.aquery(question, param=param)

    async def finalize(self) -> None:
        if self._lightrag is not None:
            await self._lightrag.finalize_storages()


rag_service = RAGWebService(RAG_STORAGE_DIR)
app = FastAPI(title="LightRAG QA Web")

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).parent / "static")),
    name="static",
)


class AskPayload(BaseModel):
    question: str = Field(..., description="用户问题")
    mode: str = Field(
        default="mix",
        description="LightRAG 查询模式，可选 local/global/hybrid/mix",
    )


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await rag_service.finalize()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/ask")
async def ask_question(payload: AskPayload) -> Dict[str, Any]:
    try:
        answer = await rag_service.ask(payload.question, mode=payload.mode)
        return {"answer": answer, "mode": payload.mode}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"查询失败：{exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
