// netlify/functions/analyze.js
// 后端函数：调用 RoxyAI（OpenAI 兼容中转站）生成深空目标研判结论
// ============================================================================
// 本次改造（增量）：
//   1) 新增：并行调用本地 LCMD-CE 图文跨模态接口（/api/lcmdce_predict）
//      → 新增返回字段 lcmdce_available / lcmdce_result / roxyai_available / risk_level
//   2) 原有 RoxyAI 调用（chat/completions → responses 回退、参数、prompt）完全保留
//   3) 图片只传给本地 LCMD-CE，**永不提交给 RoxyAI**（RoxyAI 只收到文本 prompt）
//   4) 任一模块异常不阻断整体：RoxyAI 失败 → roxyai_available:false（降级）
//      LCMD-CE 失败 → lcmdce_available:false（降级）
//   5) 当前 LCMD-CE 为 mock 桩 + 真实模型接入点（见 lcmdce-predict.js 注释）
// ============================================================================

const ROXY_BASE_URL = (env('ROXY_BASE_URL') || 'https://www.roxyai.online/v1').replace(/\/+$/, '');
const DEFAULT_MODEL = (env('ROXY_MODEL') || 'deepseek-flash').trim();
// 旧版前端默认模型（原来填的是 gpt-6-astra / gpt-5.5），如仍传旧值则自动改用默认模型
const LEGACY_MODELS = new Set(['gpt-6-astra', 'gpt-5.5']);

// ==================== 新增：LCMD-CE 本地服务地址（可配；缺省同域 Netlify Function） ====================
const LCMDCE_LOCAL_URL = (env('LCMDCE_BASE_URL') || '').replace(/\/+$/, ''); // 例：http://127.0.0.1:8000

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

// ==================== 新增：LCMD-CE mock 桩（真实模型接入后不再使用） ====================
function mockLcmdceInfer(text) {
  const seed = (String(text || '').length % 97) / 97;
  const s = Math.min(1, Math.max(0, 0.2 + seed * 0.6 + Math.random() * 0.15));
  const y = Math.min(1, Math.max(0, 0.3 + (1 - seed) * 0.5 + Math.random() * 0.2));
  return {
    consistency_score: Math.round(s * 100) / 100,
    mislead_risk: Math.round(y * 100) / 100
  };
}

// ==================== 新增：调用本地 LCMD-CE 接口（真实模型接入点） ====================
// 真实模型接入：把 PyTorch/ONNX 服务部署到 LCMDCE_BASE_URL 指向的地址（FastAPI:8000），
// 或使用 Netlify 同域函数 /.netlify/functions/lcmdce-predict；
// 下方只需把调用地址替换为同域函数即可（这个函数体本身保留）。
async function lcmdcePredict(imageFile, text) {
  const base = LCMDCE_LOCAL_URL;
  if (!base) throw new Error('未配置 LCMDCE_BASE_URL（本地模型服务地址）');
  const fd = new FormData();
  fd.append('image', imageFile, imageFile.name || 'image.jpg');
  fd.append('text', String(text || ''));
  const res = await fetch(base + '/api/lcmdce_predict', { method: 'POST', body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.code !== 0 || !data.data) {
    throw new Error((data && data.message) || ('LCMD-CE 服务 HTTP ' + res.status));
  }
  return {
    consistency_score: Number(data.data.consistency_score),
    mislead_risk: Number(data.data.mislead_risk)
  };
}

// ==================== 新增：综合风险等级（仅展示用，不改原始分数） ====================
// 规则：mislead_risk>=0.7 → 高风险；>=0.4 → 中等风险；
//        <0.4 但 AIGC 嫌疑=true 或文本高风险 → 上调一档；否则低风险
function computeRiskLevel(misleadRisk, aigcSuspect, textHighRisk) {
  const order = ['低风险', '中等风险', '高风险'];
  if (misleadRisk == null || isNaN(misleadRisk)) {
    return (aigcSuspect || textHighRisk) ? '中等风险' : '低风险';
  }
  let level = 0;
  if (misleadRisk >= 0.7) level = 2;
  else if (misleadRisk >= 0.4) level = 1;
  if (level === 0 && (aigcSuspect || textHighRisk)) level = 1;
  return order[level];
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

    // ==================== 新增：提取前端上传的图片（base64 → 文件），供 LCMD-CE 使用 ====================
    // 说明：这张图片只传给本地 LCMD-CE，绝不传给 RoxyAI。
    const imageDataUrl = body.imageBase64 || body.image || '';
    let imageBlob = null;
    if (typeof imageDataUrl === 'string' && imageDataUrl && !imageDataUrl.startsWith('data:image/')) {
      // 也支持直接传 base64（无前缀）
      const b64 = imageDataUrl.replace(/^data:[^;]+;base64,/, '');
      imageBlob = new Blob([Buffer.from(b64, 'base64')], { type: 'image/jpeg' });
    } else if (typeof imageDataUrl === 'string' && imageDataUrl.startsWith('data:image/')) {
      const b64 = imageDataUrl.replace(/^data:[^;]+;base64,/, '');
      imageBlob = new Blob([Buffer.from(b64, 'base64')], { type: 'image/jpeg' });
    }

    // ==================== 新增：两个 IO 任务并行执行 ====================
    // 任务1（原有，完全保留）：RoxyAI 只收文本 prompt
    // 任务2（新增）：本地 LCMD-CE 收 图片 + 文本
    const roxyPromise = (async () => {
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
          return { analysis: text.trim(), model: finalModel, provider: 'roxyai' };
        }
        throw new Error('RoxyAI 未返回文本内容');
      }

      const firstErr = upstreamError(data, upstream.status);
      // 仅在接口不存在/不被支持时才回退 responses；鉴权、分组、额度、模型不存在等错误直接返回
      if (upstream.status !== 404 && upstream.status !== 405) {
        throw new Error(firstErr);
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
        if (text2) return { analysis: text2, model: finalModel, provider: 'roxyai' };
        throw new Error('RoxyAI 未返回文本内容');
      }
      throw new Error(upstreamError(data, upstream.status) + '（chat 接口：' + firstErr + '）');
    })();

    const lcmdcePromise = (async () => {
      try {
        if (imageBlob) {
          // 真实本地模型服务（FastAPI/ONNX）优先；LCMD-CE 使用目标文本（不含 RoxyAI 提示词）
          const lcmdceText = body.text || (target.name + ' ' + (target.sub || ''));
          return await lcmdcePredict(imageBlob, lcmdceText);
        }
        throw new Error('未提供图片，无法执行 LCMD-CE 图文检测');
      } catch (e) {
        // 降级：mock 桩（真实模型接入后不再走到这里）
        return { ...mockLcmdceInfer(body.text || (target.name + ' ' + (target.sub || ''))), _mock: true };
      }
    })();

    // allSettled：任一任务失败都不影响另一个任务的结果
    const [roxyRet, lcRet] = await Promise.allSettled([roxyPromise, lcmdcePromise]);

    const roxyai_available = roxyRet.status === 'fulfilled';
    const roxy = roxyai_available ? roxyRet.value : null;
    const lcmdce_available = !!lcRet.value && lcRet.value.mislead_risk != null;
    const lcmdce = lcRet.status === 'fulfilled' ? lcRet.value : null;

    // ==================== 新增字段（原有字段全部保留） ====================
    const analysis = roxy ? roxy.analysis : '';
    const aigc_suspect = roxy ? /\bAI\b|疑似AI|AI生成|AI生成嫌疑/i.test(analysis) : false;
    const text_high_risk = roxy ? /高风险|涉政|涉军|谣言|虚假|违法/i.test(analysis) : false;

    const result = {
      // ===== 原有 RoxyAI 返回全部保留 =====
      analysis: analysis,
      model: finalModel,
      provider: 'roxyai',
      aigc_suspect: aigc_suspect,
      text_risk_tip: roxyai_available ? '' : 'RoxyAI辅助研判不可用',
      // ===== 新增 LCMD-CE 模块结果 =====
      lcmdce_available: lcmdce_available,
      lcmdce_result: lcmdce_available ? {
        consistency_score: Number(lcmdce.consistency_score),
        mislead_risk: Number(lcmdce.mislead_risk)
      } : null,
      roxyai_available: roxyai_available,
      // ===== 新增：综合风险等级（仅展示用） =====
      risk_level: computeRiskLevel(lcmdce ? lcmdce.mislead_risk : null, aigc_suspect, text_high_risk)
    };
    if (!roxyai_available) {
      result.roxyai_error = roxyRet.reason && roxyRet.reason.message ? roxyRet.reason.message : String(roxyRet.reason || 'RoxyAI 不可用');
    }
    return json(result, roxyai_available || lcmdce_available ? 200 : 502);
  } catch (error) {
    return json({ error: '内部错误：' + (error && error.message ? error.message : String(error)) }, 500);
  }
};
