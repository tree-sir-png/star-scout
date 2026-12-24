// netlify/functions/lcmdce-predict.js
// ============================================================================
// 新增：LCMD-CE 本地图文跨模态检测接口（Netlify Function v2 版本）
//   POST /api/lcmdce_predict  →  /netlify/functions/lcmdce-predict
//   form-data: image（图片二进制）, text（文本）
//   返回：{ code:0, data:{ consistency_score:0~1, mislead_risk:0~1 } }
//
// ⚠ 当前为 mock 模拟桩：返回随机合法 0~1 数值，未运行真实模型。
//    【真实模型接入点】见文件底部 `realLcmdceInfer` 注释：
//      把 PyTorch/ONNX 模型放到 Netlify Function 里体积太大，
//      推荐做法：本函数通过 LCMDCE_REMOTE_URL 转发到自建 GPU/本地服务（FastAPI），
//      或改为同域调用本地服务。只有把 realLcmdceInfer 实现/转发好后，才会用真实结果。
// ============================================================================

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

// ==================== mock 桩（真实模型接入后不再使用） ====================
function mockLcmdceInfer(text) {
  const seed = (String(text || '').length % 97) / 97;
  const s = Math.min(1, Math.max(0, 0.2 + seed * 0.6 + Math.random() * 0.15));
  const y = Math.min(1, Math.max(0, 0.3 + (1 - seed) * 0.5 + Math.random() * 0.2));
  return {
    consistency_score: Math.round(s * 100) / 100,
    mislead_risk: Math.round(y * 100) / 100
  };
}

// ==================== 真实模型接入点（PyTorch / ONNX 远程服务） ====================
// 约定：把本地 FastAPI 服务部署到可访问地址后，设置环境变量 LCMDCE_REMOTE_URL
//   例如 LCMDCE_REMOTE_URL=http://127.0.0.1:8000  （本地调试）
// 或 LCMDCE_REMOTE_URL=https://xxx   （自建 GPU 服务）
// 本函数转发 form-data 到 POST {LCMDCE_REMOTE_URL}/api/lcmdce_predict：
//   - 服务端可用 PyTorch（model.eval() + torch.no_grad）或 ONNXRuntime 推理
//   - 返回 {"code":0,"data":{"consistency_score":s,"mislead_risk":y_hat}}
async function realLcmdceInfer(imageFile, text) {
  const base = (env('LCMDCE_REMOTE_URL') || '').replace(/\/+$/, '');
  if (!base) throw new Error('未配置 LCMDCE_REMOTE_URL（本地模型服务地址）');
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

export default async (req, context) => {
  if (req.method !== 'POST') return json({ code: 1, message: 'Method not allowed' }, 405);
  try {
    const form = await req.formData().catch(() => null);
    if (!form) return json({ code: 1, message: '需要 form-data 请求' }, 400);

    const image = form.get('image');
    const text = String(form.get('text') || '');
    if (!image || typeof image === 'string') return json({ code: 1, message: '缺少图片文件 image' }, 400);
    const filename = (image.name || '').toLowerCase();
    const allowedExt = ['.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp'];
    if (!allowedExt.some(ext => filename.endsWith(ext))) {
      return json({ code: 1, message: '不支持的图片格式：' + filename }, 400);
    }
    if (image.size > 10 * 1024 * 1024) return json({ code: 1, message: '图片过大（>10MB）' }, 400);

    // 真实模型优先；未配置或失败时自动回退 mock 桩
    let result, mockFlag = false, mockMsg = '';
    try {
      result = await realLcmdceInfer(image, text);
    } catch (e) {
      mockFlag = true;
      mockMsg = (e && e.message) ? e.message : '未接入真实模型';
      result = mockLcmdceInfer(text);
    }
    return json({
      code: 0,
      data: result,
      mock: mockFlag,
      message: mockFlag ? ('当前为 mock 模拟结果（' + mockMsg + '）') : ''
    });
  } catch (error) {
    return json({ code: 1, message: 'LCMD-CE 处理失败：' + (error && error.message ? error.message : String(error)) }, 500);
  }
};
