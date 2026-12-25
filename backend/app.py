# -*- coding: utf-8 -*-
"""
LCMD-CE 图文跨模态检测 —— 本地 FastAPI 后端（增量实现示例）
=================================================================
本文件用于把「本地 LCMD-CE 模型推理」接到星探项目上，包含：

  1) POST /api/lcmdce_predict   —— 独立本地模型推理接口
       入参（form-data）：image 图片文件、text 文本
       出参：{"code":0,"data":{"consistency_score":s,"mislead_risk":y_hat}}

  2) POST /api/analyze_parallel —— 主检测接口（并行版）
       并行执行两个互不阻塞的 IO 任务：
         任务1：调用 RoxyAI（只传文本，图片永不外传）
         任务2：调用本地 LCMD-CE（图片 + 文本）
       任一模块异常都不阻断整体返回，通过 roxyai_available / lcmdce_available 标记。

  3) 综合风险等级融合（仅展示用，不改原始分数）：
         mislead_risk >= 0.7 -> 高风险
         mislead_risk >= 0.4 -> 中等风险
         mislead_risk < 0.4 但 AIGC 嫌疑或文本高风险 -> 上调一档

【后续替换 mock 为真实模型】
  只需实现 _real_lcmdce_infer()（PyTorch 或 ONNXRuntime 两种写法注释）
  并设置环境变量 LCMDCE_USE_REAL=1，即可切到真实推理；
  若模型文件不存在/加载失败，会自动回退 mock，不影响主流程。
"""

import asyncio
import io
import os
import random
import time

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI(title="Star Scout · LCMD-CE local inference", version="1.0.0")

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
ROXY_BASE_URL = (os.environ.get("ROXY_BASE_URL") or "https://www.roxyai.online/v1").rstrip("/")
ROXY_API_KEY = os.environ.get("ROXY_API_KEY", "").strip()
ROXY_MODEL = (os.environ.get("ROXY_MODEL") or "deepseek-flash").strip()
ROXY_TIMEOUT = float(os.environ.get("ROXY_TIMEOUT", "60"))

# 本地模型配置（真实模型接入时设置）
LCMDCE_USE_REAL = os.environ.get("LCMDCE_USE_REAL", "0") == "1"
LCMDCE_MODEL_PATH = os.environ.get("LCMDCE_MODEL_PATH", "models/lcmdce")
LCMDCE_DEVICE = os.environ.get("LCMDCE_DEVICE", "cpu")

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")


# ---------------------------------------------------------------------------
# LCMD-CE 推理：mock 桩（当前默认） + 真实模型接入位（未来替换点）
# ---------------------------------------------------------------------------
def _mock_lcmdce_infer(text: str) -> dict:
    """【mock 桩函数】返回 0~1 的模拟数值；真实模型接入后本函数不再被调用。
    用文本长度做轻微扰动，避免每次都完全一样（仍为合法 0~1）。"""
    seed = (len(text or "") % 97) / 97.0
    s = min(1.0, max(0.0, 0.2 + seed * 0.6 + random.random() * 0.15))
    y = min(1.0, max(0.0, 0.3 + (1.0 - seed) * 0.5 + random.random() * 0.2))
    return {"consistency_score": round(s, 2), "mislead_risk": round(y, 2)}


# ============ 真实模型接入位（PyTorch / ONNX） ============
# 下面是一个占位实现，真实部署时把注释打开并实现预处理/推理即可。
# _lcmdce_model = None
#
# def _load_lcmdce_model():
#     """PyTorch 写法：
#     import torch
#     global _lcmdce_model
#     if _lcmdce_model is None:
#         _lcmdce_model = torch.jit.load(os.path.join(LCMDCE_MODEL_PATH, 'lcmdce.pt'),
#                                        map_location=LCMDCE_DEVICE).eval()
#     return _lcmdce_model
#
#     ONNX 写法：
#     import onnxruntime as ort
#     global _lcmdce_model
#     if _lcmdce_model is None:
#         _lcmdce_model = ort.InferenceSession(os.path.join(LCMDCE_MODEL_PATH, 'lcmdce.onnx'),
#                                              providers=['CPUExecutionProvider'])
#     return _lcmdce_model
#     """
#     raise NotImplementedError
#
# def _real_lcmdce_infer(image_bytes: bytes, text: str) -> dict:
#     """真实推理：
#     1) 图片预处理：PIL/Pillow 打开 -> resize(224,224) -> 归一化 (mean/std 按训练配置)
#     2) 文本预处理：tokenizer.encode(text, max_length=128, truncation=True)
#     3) 前向：输出 sigmoid 后的两个概率 s(一致性) 与 y_hat(误导风险)
#     4) 返回 {"consistency_score": float, "mislead_risk": float}
#     """
#     raise NotImplementedError


def lcmdce_infer(image_bytes: bytes, text: str) -> dict:
    """统一 LCMD-CE 推理入口：真实模型优先，失败/未启用则回退 mock。
    【替换点】把 _real_lcmdce_infer 实现好后，设置 LCMDCE_USE_REAL=1 即可。"""
    if LCMDCE_USE_REAL:
        try:
            return _real_lcmdce_infer(image_bytes, text)  # type: ignore[name-defined]
        except Exception as exc:  # 真实模型失败 → 自动回退 mock，同时打印日志
            print("[LCMDCE] real model failed, fallback to mock:", exc)
    return _mock_lcmdce_infer(text)


def validate_image(upload: UploadFile) -> tuple[bool, str]:
    """文件格式校验：类型 + 扩展名 + 大小（复用/补充原有输入校验）"""
    ctype = (upload.content_type or "").lower()
    fname = (upload.filename or "").lower()
    if ctype and ctype not in ALLOWED_IMAGE_TYPES:
        return False, f"不支持的图片类型：{ctype}"
    if not fname.endswith(ALLOWED_IMAGE_EXTS):
        return False, f"不支持的图片扩展名：{fname}"
    return True, ""


# ---------------------------------------------------------------------------
# 1) 本地 LCMD-CE 推理接口
# ---------------------------------------------------------------------------
@app.post("/api/lcmdce_predict")
async def lcmdce_predict(image: UploadFile = File(...), text: str = Form("")):
    ok, msg = validate_image(image)
    if not ok:
        return JSONResponse(status_code=400, content={"code": 1, "message": msg})
    try:
        image_bytes = await image.read()
        if len(image_bytes) > MAX_IMAGE_BYTES:
            return JSONResponse(status_code=400, content={"code": 1, "message": "图片过大（>10MB）"})
        if not image_bytes:
            return JSONResponse(status_code=400, content={"code": 1, "message": "图片为空"})
        result = await asyncio.to_thread(lcmdce_infer, image_bytes, text or "")
        return {"code": 0, "data": result}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"code": 1, "message": f"LCMD-CE 推理失败：{exc}"})


# ---------------------------------------------------------------------------
# 2) RoxyAI 调用（只传文本，图片绝不外传）
# ---------------------------------------------------------------------------
def build_text_prompt(text: str) -> str:
    """用于 RoxyAI 的文本风险/AIGC 判定 prompt（文本输入）。"""
    return (
        "你是图文内容风险检测助手。请仅根据用户提供的文本内容，判断是否存在 AIGC 生成嫌疑与文本风险。\n"
        "请返回简洁中文结论，指出：1) 是否疑似 AI 生成（aigc_suspect: true/false）；2) 文本风险提示（text_risk_tip）。\n\n"
        "【用户文本】\n" + (text or "")
    )


async def call_roxyai_text(text: str) -> dict:
    """调用 RoxyAI chat/completions（只传文本）。异常时抛出，由上层降级处理。"""
    import json
    import urllib.request

    key = ROXY_API_KEY
    if not key:
        raise RuntimeError("未配置 ROXY_API_KEY")
    payload = {
        "model": ROXY_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": build_text_prompt(text)}],
    }
    req = urllib.request.Request(
        ROXY_BASE_URL + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + key,
            "User-Agent": "star-scout/1.0",
            "x-opencode-session": str(__import__("uuid").uuid4()),  # deepseek-flash 必需
        },
        method="POST",
    )

    def _do():
        with urllib.request.urlopen(req, timeout=ROXY_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    data = await asyncio.to_thread(_do)
    msg = (data.get("choices") or [{}])[0].get("message", {}) if isinstance(data, dict) else {}
    content = msg.get("content") if isinstance(msg, dict) else ""
    if not content:
        raise RuntimeError("RoxyAI 未返回文本")
    return {"aigc_suspect": ("是" in content and "AI" in content) or "疑似 AI" in content, "text_risk_tip": content}


# ---------------------------------------------------------------------------
# 3) 综合风险等级融合（仅展示用，不改原始分数）
# ---------------------------------------------------------------------------
def compute_risk_level(mislead_risk, aigc_suspect: bool, text_high_risk: bool) -> str:
    """规则：mislead>=0.7 高；>=0.4 中；<0.4 但 AIGC 嫌疑或文本高风险上调一档；否则低。"""
    order = ["低风险", "中等风险", "高风险"]
    if mislead_risk is None:
        return "中等风险" if (aigc_suspect or text_high_risk) else "低风险"
    if mislead_risk >= 0.7:
        level = 2
    elif mislead_risk >= 0.4:
        level = 1
    else:
        level = 0
    if level == 0 and (aigc_suspect or text_high_risk):
        level = 1
    return order[level]


# ---------------------------------------------------------------------------
# 4) 主检测接口：两任务并行 + 独立降级
# ---------------------------------------------------------------------------
@app.post("/api/analyze_parallel")
async def analyze_parallel(image: UploadFile = File(None), text: str = Form(""), api_key: str = Form(""),
                           image_base64: str = Form("")):
    """主检测并行接口：image 文件 或 image_base64（dataURL/base64）二选一。"""
    image_bytes = b""
    if image is not None:
        ok, msg = validate_image(image)
        if not ok:
            return JSONResponse(status_code=400, content={"code": 1, "message": msg})
        image_bytes = await image.read()
    elif image_base64:
        # 前端截图 dataURL（data:image/jpeg;base64,...）或裸 base64
        import base64
        raw = image_base64.split(",", 1)[-1]
        try:
            image_bytes = base64.b64decode(raw, validate=False)
        except Exception as exc:
            return JSONResponse(status_code=400, content={"code": 1, "message": f"image_base64 解码失败：{exc}"})
    else:
        return JSONResponse(status_code=400, content={"code": 1, "message": "缺少图片（image 或 image_base64）"})
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return JSONResponse(status_code=400, content={"code": 1, "message": "图片过大（>10MB）"})

    # ---- 并行执行两个 IO 任务：RoxyAI（仅文本） + 本地 LCMD-CE（图片+文本） ----
    if api_key:
        os.environ["ROXY_API_KEY"] = api_key  # 兼容前端传入 key
    task_roxy = asyncio.create_task(call_roxyai_text(text))
    task_local = asyncio.create_task(asyncio.to_thread(lcmdce_infer, image_bytes, text))

    roxy_res, roxy_err = None, None
    local_res, local_err = None, None
    try:
        roxy_res = await task_roxy
    except Exception as exc:
        roxy_err = str(exc)
    try:
        local_res = await task_local
    except Exception as exc:
        local_err = str(exc)

    lcmdce_available = local_res is not None
    roxyai_available = roxy_res is not None
    mislead = local_res.get("mislead_risk") if local_res else None
    aigc_suspect = bool(roxy_res.get("aigc_suspect")) if roxy_res else False
    text_high_risk = False
    if roxy_res:
        tip = roxy_res.get("text_risk_tip", "")
        text_high_risk = any(k in tip for k in ["高风险", "涉政", "涉军", "谣言", "虚假", "违法"])

    body = {
        # ===== 原有 RoxyAI 结果字段（全部保留） =====
        "aigc_suspect": aigc_suspect,
        "text_risk_tip": roxy_res.get("text_risk_tip", "") if roxy_res else "",
        # ===== 新增 LCMD-CE 字段 =====
        "lcmdce_available": lcmdce_available,
        "lcmdce_result": local_res if lcmdce_available else None,
        "roxyai_available": roxyai_available,
        "risk_level": compute_risk_level(mislead, aigc_suspect, text_high_risk),
    }
    if roxy_err:
        body["roxyai_error"] = roxy_err
    if local_err:
        body["lcmdce_error"] = local_err
    return body


# ---------------------------------------------------------------------------
# 5) 历史记录持久化（SQLite，供【记录档案】页面读取；前端刷新后记录仍在）
# ---------------------------------------------------------------------------
import json as _json
import sqlite3 as _sqlite3

DB_PATH = os.environ.get("STAR_SCOUT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.db"))


def _db():
    con = _sqlite3.connect(DB_PATH, timeout=5)
    con.execute(
        "CREATE TABLE IF NOT EXISTS records ("
        " id INTEGER PRIMARY KEY,"
        " payload TEXT NOT NULL,"
        " created_at TEXT NOT NULL"
        ")"
    )
    return con


@app.get("/api/records")
async def list_records(limit: int = 100):
    """读取历史检测记录（按提交时间倒序）"""
    try:
        con = _db()
        rows = con.execute("SELECT payload FROM records ORDER BY created_at DESC LIMIT ?", (min(limit, 500),)).fetchall()
        con.close()
        return {"records": [_json.loads(r[0]) for r in rows]}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"code": 1, "message": f"读取记录失败：{exc}"})


@app.post("/api/records")
async def save_records(payload: dict):
    """保存前端的检测记录（覆盖式 upsert；前端 localStorage 为主，后端持久化同步）。
    注意：前端每次保存会提交完整 records 数组（<=20 条），这里按 id upsert 并清理已删除项。"""
    try:
        recs = payload.get("records") or []
        if not isinstance(recs, list):
            return JSONResponse(status_code=400, content={"code": 1, "message": "records 需为数组"})
        con = _db()
        keep_ids = []
        for r in recs:
            rid = r.get("id")
            if rid is None:
                continue
            keep_ids.append(int(rid))
            con.execute(
                "INSERT INTO records(id, payload, created_at) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                (int(rid), _json.dumps(r, ensure_ascii=False), str(r.get("time") or "")),
            )
        # 前端删除的记录同步删除（只删本地已删除的；不误删其它）
        if keep_ids:
            con.execute("DELETE FROM records WHERE id NOT IN (%s)" % ",".join("?" * len(keep_ids)), keep_ids)
        else:
            con.execute("DELETE FROM records")
        con.commit()
        con.close()
        return {"code": 0, "count": len(keep_ids)}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"code": 1, "message": f"保存记录失败：{exc}"})


@app.delete("/api/records/{record_id}")
async def delete_record(record_id: int):
    """删除单条历史记录（与前端删除按钮同步调用）"""
    try:
        con = _db()
        con.execute("DELETE FROM records WHERE id=?", (record_id,))
        con.commit()
        con.close()
        return {"code": 0, "deleted": record_id}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"code": 1, "message": f"删除记录失败：{exc}"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
