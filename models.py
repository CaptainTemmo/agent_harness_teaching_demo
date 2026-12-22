"""Zhipu chat completions, with per-investigation failover and no key storage."""
import http.client
import json
import urllib.error
import urllib.request

from team import NetworkInterrupted, parse_choice
from observability_lab import account_usage, trace_step

MODELS = ("glm-4.7-flash", "glm-4-flash-250414", "glm-z1-flash")
ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_text(key, model, instruction, evidence):
    payload = {
        "model": model, "stream": False, "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": evidence},
        ],
    }
    if model == "glm-4.7-flash":
        payload["thinking"] = {"type": "disabled"}
    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=25) as response:
            body = json.loads(response.read(512_000))
        if isinstance(body, dict):
            account_usage(model, body.get("usage"))
        text = body["choices"][0]["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty")
        return text.replace(key, "[已隐藏]")
    except urllib.error.HTTPError as error:
        error.close()
        raise RuntimeError(f"HTTP {error.code}") from None
    except (TimeoutError, OSError, http.client.HTTPException):
        raise NetworkInterrupted("网络异常或超时") from None
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise RuntimeError("响应格式异常") from None


def make_router(key, models, emit, transport=request_text):
    if not isinstance(key, str) or not key.isascii() or not key.isprintable() or not 1 <= len(key) <= 512 or " " in key:
        raise ValueError("请检查智谱 API Key 格式")
    if (not isinstance(models, (list, tuple)) or not 1 <= len(models) <= len(MODELS)
            or not all(name in MODELS for name in models) or len(set(models)) != len(models)):
        raise ValueError("请从支持的模型中选择不同的候选项")
    available = list(models)

    def ask(role, instruction, evidence, options):
        disconnected = []
        for model in list(available):
            emit({"role": role, "message": f"正在请求 {model}"})
            try:
                with trace_step("model.call", **{"gen_ai.request.model": model}):
                    reply = transport(key, model, instruction, evidence)
                    parse_choice(reply, options)
            except NetworkInterrupted:
                disconnected.append(model)
                emit({"role": role, "message": f"{model} · 网络不可达或请求超时"})
                continue
            except (RuntimeError, ValueError, TypeError, AttributeError, RecursionError) as error:
                reason = str(error).replace(key, "[已隐藏]") if type(error) is RuntimeError else "动作或 JSON 校验失败"
                available.remove(model)
                emit({"role": role, "message": f"{model} · {reason}，本次任务跳过该模型"})
                continue
            emit({"role": role, "message": f"{model} · 响应校验通过"})
            return reply
        if disconnected and len(disconnected) == len(available):
            raise NetworkInterrupted("可用模型均未连通")
        raise RuntimeError("候选模型均不可用")

    return ask
