"""
天猫精灵 × 大模型 后端（Python 版）
等价复刻 believening/tmall-genie-llm 的核心逻辑：
  天猫精灵自定义技能回调 -> OpenAI 兼容大模型 -> 播报回复
  含：多轮记忆、联网搜索（可选 Tavily）、健康检查、域名校验文件托管

启动：
  pip install -r requirements.txt
  python app.py

环境变量：
  LLM_API_KEY    必填，OpenAI 兼容 API Key（DeepSeek / 通义 / OpenCode Zen 等）
  LLM_API_BASE   默认 https://api.deepseek.com/v1/chat/completions
  LLM_MODEL      默认 deepseek-chat
  TAVILY_API_KEY 可选，联网搜索（tavily.com 免费 1000 次/月）
  PORT           默认 8080
"""

import json
import os
import re
import time
import uuid
from collections import deque
from threading import Lock

from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__)

# ---------- 配置 ----------
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
PORT = int(os.getenv("PORT", "8080"))

MAX_REPLY_LEN = 200
HISTORY_LIMIT = 20

SYSTEM_PROMPT = (
    "你是运行在天猫精灵音箱上的语音助手。回答必须口语化、简洁，单次不超过100字，"
    "不要使用任何Markdown格式、列表或表情符号，因为回复会被直接朗读出来。"
    "判断规则：如果凭已有知识能自信回答（闲聊、常识、创作、推理、计算等），"
    "直接给出回答；只有当问题依赖实时或最新的网络信息（例如今天或最近的天气、"
    "新闻、股价汇率、体育比分、软件最新版本、近期发生的事件），或者你不确定"
    "答案的时效性时，才只输出一行，格式严格为：SEARCH: 搜索关键词。"
    "输出SEARCH时不要带任何其他内容，搜索关键词要精炼（不超过15个字）。"
)

SYSTEM_SEARCH_ANSWER = (
    "你是运行在天猫精灵音箱上的语音助手。请只根据用户问题后面附带的网络搜索结果作答："
    "口语化、简洁、不超过100字、无Markdown格式。开头可以加一句\"根据网上的信息\"。"
    "如果搜索结果不足以回答问题，就直说没查到，并建议用户换个问法，不要编造。"
)

SEARCH_PREFIX = re.compile(r"^\s*SEARCH\s*[:：]\s*(.+)$", re.I | re.S)

# ---------- 多轮记忆 ----------
_history = {}
_history_lock = Lock()

# ---------- 调试：记录最近收到的请求 ----------
_last_requests = []


def get_history(token):
    with _history_lock:
        if token not in _history:
            _history[token] = deque(maxlen=HISTORY_LIMIT)
        return _history[token]


# ---------- 工具 ----------
def call_chat_api(messages, api_base=None, model=None, api_key=None, timeout=30):
    """调 OpenAI 兼容 chat/completions，成功返回 content，失败返回 None"""
    import urllib.request
    import urllib.error

    api_base = api_base or LLM_API_BASE
    model = model or LLM_MODEL
    api_key = api_key if api_key is not None else LLM_API_KEY

    if not api_key:
        return None

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_base,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
        obj = json.loads(body)
        return obj["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", "ignore")
        app.logger.error("[LLM ERR] HTTP %s %s", e.code, err[:500])
        return None
    except Exception as e:
        app.logger.error("[LLM EX] %s", e)
        return None


def tavily_search(query):
    """返回搜索结果文本；None=未配置或失败"""
    import urllib.request
    import urllib.error

    if not TAVILY_API_KEY:
        return None
    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "max_results": 5,
        "search_depth": "basic",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        results = obj.get("results", [])
        if not results:
            return None
        lines = []
        for i, r in enumerate(results[:5], 1):
            content = r.get("content", "") or ""
            if len(content) > 300:
                content = content[:300]
            lines.append(f"{i}. {r.get('title','')}\n{content}\n")
        return "\n".join(lines)
    except Exception as e:
        app.logger.error("[SEARCH EX] %s", e)
        return None


def parse_search_keyword(reply):
    if not reply:
        return None
    m = SEARCH_PREFIX.match(reply.strip())
    if not m:
        return None
    kw = m.group(1).split("\n")[0].strip()
    kw = re.sub(r'^["\'“”]+|["\'“”]+$', "", kw)
    return kw or None


def finish(answer, hist, user_text):
    answer = re.sub(r"\s+", " ", answer or "").strip()
    if not answer:
        return "我一时没想好怎么说，换个问法试试。"
    if len(answer) > MAX_REPLY_LEN:
        answer = answer[:MAX_REPLY_LEN] + "……就说这么多。"
    hist.append({"role": "user", "content": user_text})
    hist.append({"role": "assistant", "content": answer})
    return answer


def ask_llm(token, user_text):
    if not LLM_API_KEY:
        return "服务器还没配置大模型 API Key。"

    hist = get_history(token)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(list(hist))
    messages.append({"role": "user", "content": user_text})

    first = call_chat_api(messages)
    if first is None:
        return "大模型接口出错了，请稍后再试。"

    keyword = parse_search_keyword(first)
    if keyword is None:
        return finish(first, hist, user_text)

    app.logger.info("[SEARCH] keyword=%s", keyword)
    context = tavily_search(keyword)
    if context is None:
        return "这个问题需要联网搜索，但我还没配置搜索服务。"

    messages2 = [{"role": "system", "content": SYSTEM_SEARCH_ANSWER}]
    messages2.extend(list(hist))
    messages2.append({
        "role": "user",
        "content": user_text + "\n\n以下是网络搜索结果（仅供参考，注意时效）：\n" + context,
    })
    answer = call_chat_api(messages2)
    if answer is None:
        return "大模型接口出错了，请稍后再试。"
    return finish(answer, hist, user_text)


# ---------- 天猫精灵协议解析 ----------
def extract_intent_and_slot(payload):
    """
    兼容阿里 semantic-execute-meta 的常见结构：
      {"intentName":"chat","slotEntities":[{"intentParameterName":"anyText","originalValue":"..."}],"token":"..."}
    以及嵌套结构：
      {"request":{"intentName":...,"slotEntities":[...],"token":...}}
    """
    if not isinstance(payload, dict):
        return "", "", ""

    root = payload
    if "request" in payload and isinstance(payload["request"], dict):
        root = payload["request"]

    intent = root.get("intentName") or root.get("intent") or ""
    if isinstance(intent, dict):
        intent = intent.get("name", "")

    token = str(root.get("token") or root.get("sessionId") or uuid.uuid4())

    # 平台请求的 utterance 字段 = 用户说的整句话（最可靠）
    utterance = str(root.get("utterance") or "")

    slots = root.get("slotEntities") or []
    if not slots and "slots" in root:
        slots = root["slots"]
    if isinstance(slots, dict):
        slots = [{"intentParameterName": k, "originalValue": v.get("value", "") if isinstance(v, dict) else v}
                 for k, v in slots.items()]

    user_text = ""
    for s in slots:
        if not isinstance(s, dict):
            continue
        name = s.get("intentParameterName") or s.get("name") or s.get("parameterName")
        if name == "anyText":
            user_text = s.get("originalValue") or s.get("value") or ""
            break
    if not user_text:
        # 兜底：取第一个 slot 的 originalValue
        for s in slots:
            if isinstance(s, dict):
                user_text = s.get("originalValue") or s.get("value") or ""
                if user_text:
                    break
    if not user_text and utterance:
        # 最终兜底：平台 utterance 字段（用户原话，含调用词）
        user_text = utterance
        # 去掉调用词前缀，如"电脑助手讲个笑话" -> "讲个笑话"
        for wake in ("电脑助手",):
            if user_text.strip().startswith(wake):
                user_text = user_text.strip()[len(wake):].lstrip("，, 。 ")

    return str(intent), str(user_text), token


def build_reply(reply_text):
    """按阿里 semantic-execute-meta ResultModel 结构返回"""
    return jsonify({
        "returnCode": "0",
        "returnError": "",
        "returnValue": {
            "reply": reply_text,
            "executeCode": "SUCCESS",
            "resultType": "RESULT",
            "isEnd": True,
        },
    })


# ---------- 路由 ----------
@app.route("/health", methods=["GET"])
def health():
    return "ok", 200


@app.route("/_last", methods=["GET"])
def last_requests():
    """调试用：查看最近收到的请求，定位平台回调格式"""
    return jsonify(_last_requests[-10:])


@app.route("/", methods=["GET", "POST"])
@app.route("/genie", methods=["GET", "POST"])
def genie():
    if request.method == "GET":
        return "tmall-genie-llm python backend is running. POST JSON here.", 200

    raw = request.get_data(as_text=True)
    app.logger.info("genie request: %s", raw[:1000])
    _last_requests.append(raw[:2000])
    if len(_last_requests) > 30:
        _last_requests.pop(0)

    try:
        payload = json.loads(raw)
    except Exception:
        return build_reply("我没听懂，请再说一次。")

    intent, user_text, token = extract_intent_and_slot(payload)

    if intent == "chat" or (not intent and user_text):
        if not user_text:
            reply = "我在听，请说完整一点。"
        else:
            app.logger.info("[CHAT] user=%s text=%s", token, user_text)
            reply = ask_llm(token, user_text)
    elif intent == "welcome":
        reply = "你好，我在。想聊点什么？"
    else:
        reply = "这个意图我还没实现，请到平台上补充。"

    return build_reply(reply)


# 域名归属校验文件
# 平台实际拼接路径为 /aligenie/认证文件名.txt（不是根目录）
@app.route("/aligenie/<path:filename>", methods=["GET"])
@app.route("/<path:filename>", methods=["GET"])
def static_file(filename):
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    try:
        return send_from_directory(static_dir, filename)
    except Exception:
        return "not found", 404


if __name__ == "__main__":
    app.logger.info("LLM_API_KEY set: %s", bool(LLM_API_KEY))
    app.logger.info("LLM_API_BASE: %s", LLM_API_BASE)
    app.logger.info("LLM_MODEL: %s", LLM_MODEL)
    app.logger.info("TAVILY_API_KEY set: %s", bool(TAVILY_API_KEY))
    app.run(host="0.0.0.0", port=PORT, debug=False)
