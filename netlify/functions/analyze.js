// netlify/functions/analyze.js
// 后端函数：调用 RoxyAI（OpenAI 兼容中转站）生成深空目标研判结论
// RoxyAI 接口基址：https://www.roxyai.online/v1（见官方 Codex 配置文档）
// 环境变量（Netlify → Site configuration → Environment variables）：
//   ROXY_API_KEY  RoxyAI 令牌（必填；也可由前端“系统设置”里配置的 Key 传入）
//   ROXY_MODEL    默认模型 ID（可选，缺省 deepseek-flash；以 RoxyAI 控制台模型广场实际可用模型为准）
//   ROXY_BASE_URL 可选，缺省 https://www.roxyai.online/v1
// 注意：RoxyAI 的 deepseek-flash 渠道走 OpenCode Go 路由，要求请求头携带 x-opencode-session，
//       否则会报 400 MissingSessionID；本函数已自动为每次请求生成会话 ID。

const ROXY_BASE_URL = (env('ROXY_BASE_URL') || 'https://www.roxyai.online/v1').replace(/\/+$/, '');
const DEFAULT_MODEL = (env('ROXY_MODEL') || 'deepseek-flash').trim();
// 旧版前端默认模型（原来填的是 gpt-6-astra / gpt-5.5），如仍传旧值则自动改用默认模型
const LEGACY_MODELS = new Set(['gpt-6-astra', 'gpt-5.5']);

function env(name) {
  try {
    if (typeof Netlify !== 'undefined' && Netlify.env && typeof Netlify.env.get === 'function') {
      return Netlify.env.get(name);
    }
  } catch (e) { /* ignore */ }
  return (typeof process !== 'undefined' && process.env) ? process.env[name] : undefined;
}

function json(obj, status) {
  return new Response(JSON.stringify(obj), {
    status: status || 200,
    headers: { 'Content-Type': 'application/json' }
  });
}

function newSessionId() {
  try {
    if (globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function') {
      return globalThis.crypto.randomUUID();
    }
  } catch (e) { /* ignore */ }
  return 'star-scout-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 12);
}

function upstreamError(data, status) {
  const e = data && data.error;
  const msg = (e && (e.message || (typeof e === 'string' ? e : ''))) || (data && (data.msg || data.message)) || '';
  return 'RoxyAI 返回 HTTP ' + status + (msg ? '：' + msg : '');
}

export default async (req, context) => {
  if (req.method !== 'POST') {
    return json({ error: 'Method not allowed' }, 405);
  }

  try {
    const body = await req.json().catch(() => ({}));
    const { target, metrics, apiKey, model } = body || {};

    const finalKey = apiKey || env('ROXY_API_KEY');
    let finalModel = String(model || DEFAULT_MODEL || '').trim() || DEFAULT_MODEL;
    if (LEGACY_MODELS.has(finalModel)) finalModel = DEFAULT_MODEL;

    if (!target || !target.name || !Array.isArray(metrics) || metrics.length < 5 || !finalKey) {
      return json({ error: '参数不完整：需要 target、metrics 和 apiKey（或在 Netlify 环境变量配置 ROXY_API_KEY）' }, 400);
    }

    const prompt =
      '你是深空天体研判助手，面向天文学家输出简明的研判结论。' +
      '请根据以下观测数据，用一段话（不超过120字，中文）给出该候选目标的研判结论，' +
      '先指出主要优势，再指出主要风险，不要输出标题或列表。\n\n' +
      '目标：' + target.name + '（' + target.sub + '）\n' +
      '指标：光谱匹配度 ' + metrics[0] + '%，大气特征 ' + metrics[1] +
      '%，轨道稳定性 ' + metrics[2] + '%，信号强度 ' + metrics[3] +
      '%，宜居指数 ' + metrics[4] + '%。';

    const sessionId = newSessionId();
    const headers = {
      'Content-Type': 'application/json',
      'Authorization': 'Bearer ' + finalKey,
      'User-Agent': 'star-scout/1.0',
      'x-opencode-session': sessionId
    };

    // 1) 优先调用 chat/completions（OpenAI 兼容格式）
    let upstream = await fetch(ROXY_BASE_URL + '/chat/completions', {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model: finalModel,
        stream: false,
        messages: [{ role: 'user', content: prompt }]
      })
    });
    let data = await upstream.json().catch(() => ({}));

    if (upstream.ok && !data.error) {
      const text = data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content;
      if (typeof text === 'string' && text.trim()) {
        return json({ analysis: text.trim(), model: finalModel, provider: 'roxyai' });
      }
      return json({ error: 'RoxyAI 未返回文本内容', raw: data }, 502);
    }

    const firstErr = upstreamError(data, upstream.status);
    // 仅在接口不存在/不被支持时才回退 responses；鉴权、分组、额度、模型不存在等错误直接返回
    if (upstream.status !== 404 && upstream.status !== 405) {
      return json({ error: firstErr, model: finalModel, provider: 'roxyai' }, 502);
    }

    // 2) 回退调用 responses（RoxyAI Codex 文档推荐的 responses 协议）
    upstream = await fetch(ROXY_BASE_URL + '/responses', {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model: finalModel,
        stream: false,
        input: [{ role: 'user', content: [{ type: 'input_text', text: prompt }] }]
      })
    });
    data = await upstream.json().catch(() => ({}));
    if (upstream.ok && !data.error) {
      const parts = [];
      if (typeof data.output_text === 'string' && data.output_text.trim()) {
        parts.push(data.output_text.trim());
      } else {
        for (const item of (data.output || [])) {
          if (item && item.type === 'message' && Array.isArray(item.content)) {
            for (const c of item.content) {
              if (typeof c.text === 'string') parts.push(c.text);
              else if (c.text && typeof c.text.value === 'string') parts.push(c.text.value);
            }
          } else if (item && typeof item.text === 'string') {
            parts.push(item.text);
          }
        }
      }
      const text2 = parts.join('\n').trim();
      if (text2) return json({ analysis: text2, model: finalModel, provider: 'roxyai' });
      return json({ error: 'RoxyAI 未返回文本内容', raw: data }, 502);
    }
    return json({ error: upstreamError(data, upstream.status) + '（chat 接口：' + firstErr + '）', model: finalModel, provider: 'roxyai' }, 502);

  } catch (error) {
    return json({ error: '内部错误：' + (error && error.message ? error.message : String(error)) }, 500);
  }
};
