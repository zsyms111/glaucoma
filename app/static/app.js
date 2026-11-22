/* 明眸 · 青光眼筛查智能体 前端（原生 JS，无框架） */
let caseId = null, S = null;                    // S = 最近一次服务器状态
const $ = s => document.querySelector(s);
const $$ = s => document.querySelectorAll(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const SVGNS = 'http://www.w3.org/2000/svg';

async function api(url, body, isForm) {
  const opt = { method: body === undefined ? 'GET' : 'POST' };
  if (body !== undefined) {
    if (isForm) { body.append('case_id', caseId || ''); opt.body = body; }
    else { opt.headers = { 'Content-Type': 'application/json' }; opt.body = JSON.stringify({ ...body, case_id: caseId }); }
  } else if (caseId) url += (url.includes('?') ? '&' : '?') + 'case_id=' + caseId;
  const r = await fetch(url, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function busy(on, text) { $('#busy').hidden = !on; if (text) $('#busyText').textContent = text; }

/* =================== 影像查看器：缩放 / 平移 / 图层 / 拖动中心 =================== */
const V = { s: 1, tx: 0, ty: 0, W: 0, H: 0, layers: { disc: true, cup: true, sectors: false, marks: true }, opacity: 1 };
const viewer = $('#viewer'), stage = $('#stage'), svg = $('#svg');

function applyT() { stage.style.transform = `translate(${V.tx}px,${V.ty}px) scale(${V.s})`; drawSvg(); }
function fit() {
  if (!V.W) return;
  const r = viewer.getBoundingClientRect();
  V.s = Math.min(r.width / V.W, r.height / V.H) * 0.98;
  V.tx = (r.width - V.W * V.s) / 2; V.ty = (r.height - V.H * V.s) / 2; applyT();
}
function zoomTo(cx, cy, radius) {                 // 以图像坐标 (cx,cy) 为中心放大到可见 radius
  const r = viewer.getBoundingClientRect();
  V.s = Math.min(r.width, r.height) / (radius * 2);
  V.tx = r.width / 2 - cx * V.s; V.ty = r.height / 2 - cy * V.s; applyT();
}
function toImg(ev) {
  const r = viewer.getBoundingClientRect();
  return [(ev.clientX - r.left - V.tx) / V.s, (ev.clientY - r.top - V.ty) / V.s];
}
viewer.addEventListener('wheel', ev => {
  if (!V.W) return; ev.preventDefault();
  const r = viewer.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const k = Math.exp(-ev.deltaY * 0.0015), ns = Math.min(Math.max(V.s * k, 0.05), 8);
  V.tx = mx - (mx - V.tx) * ns / V.s; V.ty = my - (my - V.ty) * ns / V.s; V.s = ns; applyT();
}, { passive: false });

let drag = null;                                  // {mode:'pan'|'centre', x0, y0, moved}
viewer.addEventListener('mousedown', ev => {
  if (!V.W || ev.button !== 0) return;
  const onCentre = ev.target.classList && ev.target.classList.contains('centre');
  drag = { mode: onCentre ? 'centre' : 'pan', x0: ev.clientX, y0: ev.clientY, tx: V.tx, ty: V.ty, moved: false };
  if (!onCentre) viewer.classList.add('panning');
});
window.addEventListener('mousemove', ev => {
  if (!drag) return;
  const dx = ev.clientX - drag.x0, dy = ev.clientY - drag.y0;
  if (Math.hypot(dx, dy) > 4) drag.moved = true;
  if (drag.mode === 'pan') { V.tx = drag.tx + dx; V.ty = drag.ty + dy; applyT(); }
  else if (drag.moved) { const [x, y] = toImg(ev); drag.pt = [x, y]; drawSvg([x, y]); }
});
window.addEventListener('mouseup', async ev => {
  if (!drag) return;
  const d = drag; drag = null; viewer.classList.remove('panning');
  if (d.mode === 'centre' && d.moved && d.pt) {            // 拖动中心点 → 直接重新分析
    await reanalyze(d.pt[0], d.pt[1], '已拖动中心点');
  } else if (d.mode === 'pan' && !d.moved && ev.target.closest('#viewer')) {   // 单击 → 设定视盘中心
    const [x, y] = toImg(ev);
    if (x < 0 || y < 0 || x > V.W || y > V.H) return;
    if (S && S.metrics) await reanalyze(x, y, '已重新点击视盘中心');
    else { render(await api('/api/click', { x, y })); sysMsg(`已标记视盘中心 (${Math.round(x)}, ${Math.round(y)})，点"▶ 分析"或对智能体说"帮我分析"`); }
  }
});
async function reanalyze(x, y, why) {
  busy(true, 'PSTF-Net 重新分析中…');
  try {
    const body = x === undefined ? {} : { x, y };
    const r = await api('/api/segment', body);
    render(r.state);
    const m = r.state.metrics;
    sysMsg(`${why || '已分析'}：` + (m && m.ok ? `vCDR ${m.vCDR}，${r.result.inference_ms != null ? `用时 ${(r.result.inference_ms / 1000).toFixed(1)} s，` : ''}${r.state.risk ? r.state.risk['风险等级'] : ''}（已同步给智能体）` : (m ? m.reason : r.result.error)));
  } catch (e) { sysMsg('分析失败：' + e.message); }
  busy(false);
}

function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent && parent.appendChild(e); return e;
}
function sectorAngles(m) {                          // 图像坐标 y 向下：下方 I = 90°
  const a = { I: 90, S: 270 };
  if (m.nasal_angle_deg !== null && m.nasal_angle_deg !== undefined) { a.N = m.nasal_angle_deg; a.T = (m.nasal_angle_deg + 180) % 360; }
  return a;
}
function drawSvg(dragPt) {
  svg.innerHTML = '';
  if (!V.W) return;
  svg.setAttribute('width', V.W); svg.setAttribute('height', V.H); svg.setAttribute('viewBox', `0 0 ${V.W} ${V.H}`);
  const u = 1 / V.s;                                // 1 屏幕像素对应的图像像素
  const m = S && S.metrics;
  if (V.layers.sectors && m && m.ok) {
    const [cx, cy] = m.disc_centre_px, R = m.disc_radius_px * 1.45, ang = sectorAngles(m);
    for (const [k, deg] of Object.entries(ang)) {
      const a0 = (deg - 45) * Math.PI / 180, a1 = (deg + 45) * Math.PI / 180;
      el('path', { d: `M${cx},${cy} L${cx + R * Math.cos(a0)},${cy + R * Math.sin(a0)} A${R},${R} 0 0 1 ${cx + R * Math.cos(a1)},${cy + R * Math.sin(a1)} Z`,
        class: 'sector', 'data-k': k, 'stroke-width': 1.5 * u }, svg);
      const lx = cx + R * 1.12 * Math.cos(deg * Math.PI / 180), ly = cy + R * 1.12 * Math.sin(deg * Math.PI / 180);
      const t = el('text', { x: lx, y: ly, class: 'sector-label', 'font-size': 15 * u, 'stroke-width': 3 * u }, svg);
      t.textContent = `${k} ${m.rim_width_ratio[k] ?? ''}`;
    }
    svg.querySelectorAll('.sector').forEach(p => {
      p.addEventListener('mouseenter', () => hlSector(p.dataset.k, true));
      p.addEventListener('mouseleave', () => hlSector(p.dataset.k, false));
    });
  }
  if (!V.layers.marks) return;
  if (S && S.decision && S.decision.locator_centre) {
    const [x, y] = S.decision.locator_centre;
    el('circle', { cx: x, cy: y, r: 9 * u, class: 'loc', 'stroke-width': 1.5 * u }, svg).appendChild(title('AI 定位器（VM-UNet）给出的中心'));
  }
  if (S && S.click) {
    const [x, y] = S.click, r = 9 * u;
    const g = el('g', { class: 'click', 'stroke-width': 2 * u }, svg);
    el('line', { x1: x - r, y1: y, x2: x + r, y2: y }, g); el('line', { x1: x, y1: y - r, x2: x, y2: y + r }, g);
    g.appendChild(title(S.click_source === '医生点击' ? '医生点击位置' : '自动建议位置'));
  }
  const c = dragPt || (S && S.centre_used);
  if (c) el('circle', { cx: c[0], cy: c[1], r: 7 * u, class: 'centre', 'stroke-width': 1.5 * u }, svg)
    .appendChild(title('PSTF-Net 实际使用的极坐标中心 —— 可拖动，松开后自动重新分析'));
}
function title(t) { const e = document.createElementNS(SVGNS, 'title'); e.textContent = t; return e; }
function hlSector(k, on) {
  svg.querySelectorAll(`.sector[data-k="${k}"]`).forEach(p => p.classList.toggle('hl', on));
  $$(`.rim div[data-k="${k}"]`).forEach(d => d.classList.toggle('hl', on));
}
function applyLayers() {
  $('#lyDisc').style.display = V.layers.disc ? '' : 'none';
  $('#lyCup').style.display = V.layers.cup ? '' : 'none';
  $('#lyDisc').style.opacity = $('#lyCup').style.opacity = V.opacity;
  $$('.tog').forEach(b => b.classList.toggle('on', V.layers[b.dataset.layer]));
  drawSvg();
}
$$('.tog').forEach(b => b.onclick = () => { V.layers[b.dataset.layer] = !V.layers[b.dataset.layer]; applyLayers(); renderLegend(S); });
$('#opacity').oninput = e => { V.opacity = e.target.value / 100; applyLayers(); };
$('#btnFit').onclick = fit;
$('#btnFull').onclick = () => document.fullscreenElement ? document.exitFullscreen() : $('#viewWrap').requestFullscreen();
document.addEventListener('fullscreenchange', () => {       // 进出全屏后重新适应窗口
  $('#btnFull').textContent = document.fullscreenElement ? '✕ 退出全屏' : '⛶ 全屏';
  requestAnimationFrame(fit);
});
$('#btnZoomDisc').onclick = () => {
  const m = S && S.metrics;
  if (m && m.ok) zoomTo(m.disc_centre_px[0], m.disc_centre_px[1], m.disc_radius_px * 2.4);
  else if (S && S.click) zoomTo(S.click[0], S.click[1], Math.min(V.W, V.H) / 8);
};
$('#btnAnalyze').onclick = () => S && S.image_name ? reanalyze(undefined, undefined, '分析完成') : sysMsg('请先上传图像');
window.addEventListener('resize', fit);

/* =================== 状态渲染 =================== */
function render(st) {
  const newImage = !S || st.case_id !== S.case_id || (st.image && S.image !== st.image);
  S = st; caseId = st.case_id;
  const b = $('#llmBadge');
  b.textContent = '大模型：' + st.llm; b.className = 'badge' + (st.llm.startsWith('DeepSeek') ? '' : ' off');

  if (st.image) {
    $('#ph').hidden = true; stage.hidden = false;
    if (newImage || V.W !== st.size[0]) {
      V.W = st.size[0]; V.H = st.size[1];
      for (const id of ['#imgBase', '#lyDisc', '#lyCup']) { $(id).width = V.W; $(id).height = V.H; }
      $('#imgBase').src = st.image; fit();
    }
  } else { $('#ph').hidden = false; stage.hidden = true; V.W = 0; }
  if (st.layers) { $('#lyDisc').src = st.layers.disc; $('#lyCup').src = st.layers.cup; }
  else if (st.image !== undefined) { $('#lyDisc').removeAttribute('src'); $('#lyCup').removeAttribute('src'); }
  applyLayers();

  // 中心决策提示
  const dc = $('#decision');
  if (!st.image_name) { dc.textContent = '① 上传图像　② 点击视盘中心　③ 在右侧对话，或点"▶ 分析"'; dc.className = 'decision'; }
  else if (st.decision) { dc.textContent = '视盘中心：' + st.decision.decision + (st.decision.agree_px != null ? `（点击与 AI 定位相距 ${st.decision.agree_px} px）` : ''); dc.className = 'decision' + (st.decision.warning ? ' warn' : ''); }
  else if (st.click) { dc.textContent = `视盘中心：${st.click_source}（尚未分析）`; dc.className = 'decision'; }
  else { dc.textContent = '请在图上点击视盘中心（也可以直接分析，AI 会自动定位）'; dc.className = 'decision'; }

  renderLegend(st); renderNote(st);
  renderQuality(st.quality); renderPatient(st.patient); renderMetrics(st.metrics); renderRisk(st.risk); renderPlan(st);
  renderReport(st); renderSuggest(st.suggestions); refreshCases();
}

function renderLegend(st) {                        // 图上常驻图例：只列出当前图上实际画出的标记
  const box = $('#legend'), rows = [];
  if (st && st.image && V.layers.marks) {
    if (st.centre_used) rows.push('<i class="centre"></i>分析中心 <span class="sub">PSTF-Net 实际使用，可拖动</span>');
    if (st.click) rows.push(`<i class="click"></i>${st.click_source === '医生点击' ? '医生点击位置' : '自动建议位置'}`);
    if (st.decision && st.decision.locator_centre) rows.push('<i class="loc"></i>AI 定位（VM-UNet）');
  }
  box.innerHTML = rows.join('<br>'); box.hidden = !rows.length;
}
let noteDismissed = null;                           // 关掉的提示不再弹出，直到决策内容变化
function renderNote(st) {
  const box = $('#vNote'), d = st && st.decision;
  const text = d && d.warning ? d.decision : '';
  const key = st && (st.case_id + '|' + text + '|' + (st.centre_used || ''));
  if (!text || key === noteDismissed) { box.hidden = true; return; }
  const tip = /改用 AI 定位/.test(text) ? '黄点为改用后的分析中心；如确认点击处才是视盘，可直接拖动黄点过去'
    : '请放大核对黄点是否落在视盘中央，可直接拖动黄点调整';
  box.innerHTML = `<b>⚠ ${esc(text)}</b><br>${tip}<button class="x" title="关闭">×</button>`;
  box.hidden = false;
  box.querySelector('.x').onclick = ev => { ev.stopPropagation(); noteDismissed = key; box.hidden = true; };
}
function renderQuality(q) {
  const box = $('#quality');
  if (!q) { box.innerHTML = ''; return; }
  box.innerHTML = q.ok ? `<span class="ok">✔ 图像质量合格</span> <span class="sub">亮度 ${q.brightness} · 清晰度 ${q.sharpness}</span>`
    : `<span class="bad">⚠ ${q.issues.map(esc).join('<br>⚠ ')}</span>`;
}

let patientTimer = null;
// 表单字段：[元素, 字段名, 类型]；tri = 未知/有/无 三态（禁忌证"没问过"与"没有"必须区分）
const PF = [['#pAge', 'age', 'num'], ['#pIop', 'iop', 'num'], ['#pNote', 'note', 'text'],
  ['#pFam', 'family_history', 'chk'], ['#pMyo', 'high_myopia', 'chk'],
  ['#pCfm', 'confirmed', 'chk'], ['#pAng', 'angle', 'text'], ['#pMd', 'vf_md', 'num'], ['#pMeds', 'n_meds', 'num'],
  ['#pBase', 'iop_baseline', 'num'], ['#pAst', 'asthma_copd', 'tri'], ['#pCar', 'cardiac_contra', 'tri'],
  ['#pCat', 'cataract', 'tri'], ['#pLpi', 'prior_lpi', 'chk'], ['#pAcu', 'acute_symptoms', 'chk']];
function renderPatient(p) {
  let txTouched = false;
  for (const [id, k, t] of PF) {
    const e = $(id);
    if (t === 'chk') { if (e.checked !== !!p[k]) { e.checked = !!p[k]; flash(e); if (k !== 'family_history' && k !== 'high_myopia') txTouched = true; } continue; }
    const nv = t === 'tri' ? (p[k] === true ? '1' : p[k] === false ? '0' : '') : String(p[k] ?? '');
    if (String(e.value) !== nv && document.activeElement !== e) { e.value = nv; if (nv !== '') { flash(e); if (!['age', 'iop', 'note'].includes(k)) txTouched = true; } }
  }
  if (txTouched) $('#txForm').open = true;            // 智能体从对话里填了治疗信息 → 自动展开给医生看
}
function flash(e) { e.classList.remove('flash'); void e.offsetWidth; e.classList.add('flash'); }
function patientFromForm() {
  const out = {};
  for (const [id, k, t] of PF) {
    const e = $(id);
    out[k] = t === 'chk' ? e.checked : t === 'tri' ? (e.value === '' ? null : e.value === '1') : (e.value === '' ? null : e.value);
  }
  return out;
}
for (const [id, , t] of PF) {
  $(id).addEventListener(t === 'chk' || t === 'tri' || id === '#pAng' ? 'change' : 'input', () => {
    clearTimeout(patientTimer);
    patientTimer = setTimeout(async () => {
      const st = await api('/api/patient', { patient: patientFromForm() });
      S = { ...S, ...st }; renderRisk(st.risk); renderPlan(st); renderSuggest(st.suggestions); refreshCases();
    }, 500);
  });
}

function renderPlan(st) {
  const box = $('#planCard'), k = st && st.plan;
  box.classList.add('plan');
  const head = '<h3>辅助诊疗方案 <span class="sub">指南规则 · 须医生决策</span></h3>';
  if (!k || (!(st.metrics && st.metrics.ok) && !(st.patient && (st.patient.confirmed || st.patient.acute_symptoms)))) {
    box.innerHTML = head + '<div class="empty">分析后可按指南生成阶梯方案</div>'; return;
  }
  if (k['阶段'] === '急诊') { box.innerHTML = head + `<div class="urgent">⚠ ${esc(k['当前建议'])}</div>`; return; }
  const t = k['目标眼压'];
  box.innerHTML = head + `<div><span class="stage-tag">${esc(k['阶段'])}</span>
      <span class="sub">${esc(k['房角类型'])} · ${esc(k['病情分期'])}</span></div>
    <div class="advice">${esc(k['当前建议'])}</div>
    ${t && t['目标上限_mmHg'] != null ? `<div class="tgt">目标眼压上限 <b>${t['目标上限_mmHg']}</b> mmHg <span class="sub">${esc(t['规则'])}</span></div>` : ''}
    ${k['阶梯方案'].length ? `<ol class="ladder">${k['阶梯方案'].map(s => `<li class="${s['当前'] ? 'cur' : ''}"><b>${s['当前'] ? '▶ ' : ''}${esc(s['层级'])}</b>　${esc(s['措施'])}<span class="when">适用：${esc(s['适用'])}</span></li>`).join('')}</ol>` : ''}
    ${k['用药注意'].map(c => `<div class="caut">⚠ ${esc(c)}</div>`).join('')}
    ${k['尚缺信息'].length ? `<div class="miss">还缺（左侧"治疗评估信息"或直接对话补充）：<ul>${k['尚缺信息'].map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>` : ''}
    <button class="sm ghost" id="btnAskPlan">让智能体讲解方案</button>
    <details><summary>依据来源（${k['依据来源'].length}）</summary>${k['依据来源'].map(esc).join('<br>')}</details>`;
  $('#btnAskPlan').onclick = () => send('按现在的情况该怎么治疗？还缺什么信息？');
}

function renderMetrics(m) {
  const box = $('#metricCard');
  if (!m) { box.innerHTML = '<h3>形态学指标</h3><div class="empty">尚未分析</div>'; return; }
  if (!m.ok) { box.innerHTML = `<h3>形态学指标</h3><div style="color:var(--red)">${esc(m.reason)}</div>`; return; }
  const pos = v => Math.min(Math.max(v, 0), 1) * 100;
  const rim = m.rim_width_ratio;
  const thin = m.isnt_too_thin || [];                // 违反 ISNT 顺序、比应有的窄的象限
  box.innerHTML = `<h3>形态学指标 <span class="sub">${esc(m.eye_laterality)}</span></h3>
    <div class="mrow"><span>垂直杯盘比 vCDR</span><b>${m.vCDR}</b></div>
    <div class="gauge"><span class="mk" style="left:${pos(m.vCDR)}%">${m.vCDR}</span>
      ${[0.5, 0.6, 0.7].map(t => `<span class="tk" style="left:${t * 100}%">${t}</span>`).join('')}</div>
    <div class="mrow"><span>水平杯盘比 hCDR</span><b>${m.hCDR}</b></div>
    <div class="mrow"><span>面积杯盘比 aCDR</span><b>${m.aCDR}</b></div>
    <div class="mrow"><span>ISNT 规则</span><b>${m.isnt_rule_satisfied === null ? '无法判断' : m.isnt_rule_satisfied ? '满足' : '不满足'}</b></div>
    <div class="sub" style="margin:4px 0 0">四象限盘沿宽度（/视盘半径，悬停联动影像）${thin.length ? '；<span style="color:var(--red)">红框</span> = 比 ISNT 顺序应有的窄' : ''}</div>
    <div class="rim">${['I', 'S', 'N', 'T'].map(k => `<div data-k="${k}" class="${thin.includes(k) ? 'thin' : ''}"><b>${rim[k] ?? '—'}</b><small>${{ I: '下方', S: '上方', N: '鼻侧', T: '颞侧' }[k]}</small></div>`).join('')}</div>
    ${S && S.seg_perf ? `<div class="perf">⏱ 定位 + 分割 ${(S.seg_perf.ms / 1000).toFixed(2)} s <span>${S.seg_perf.device}${S.seg_perf.tta ? ' · 4 向 TTA' : ''} · 本机推理</span></div>` : ''}
    ${m.quality_warnings.length ? `<div style="color:var(--red);font-size:12px">⚠ ${m.quality_warnings.map(esc).join('；')}</div>` : ''}`;
  box.querySelectorAll('.rim div').forEach(d => {
    d.onmouseenter = () => { if (!V.layers.sectors) { V.layers.sectors = true; V._autoSec = true; applyLayers(); } hlSector(d.dataset.k, true); };
    d.onmouseleave = () => { hlSector(d.dataset.k, false); if (V._autoSec) { V.layers.sectors = false; V._autoSec = false; applyLayers(); } };
  });
}

function markOverflow() {                            // 卡片内容超出高度时显示"向下滚动查看更多"
  document.querySelectorAll('.cards .card').forEach(c => {
    const upd = () => c.classList.toggle('more', c.scrollHeight - c.scrollTop - c.clientHeight > 4);
    if (!c._mo) { c.addEventListener('scroll', upd); c._mo = true; }
    upd();
  });
}
new ResizeObserver(() => markOverflow()).observe(document.querySelector('.cards'));
new MutationObserver(() => requestAnimationFrame(markOverflow)).observe(document.querySelector('.cards'), { childList: true, subtree: true });

function renderRisk(k) {
  const box = $('#riskCard');
  if (!k) { box.innerHTML = '<h3>风险分层</h3><div class="empty">尚未评估</div>'; return; }
  const p = (S && S.patient) || {};
  box.innerHTML = `<h3>风险分层 <span class="sub">规则透明 · 需医生复核</span></h3>
    <div class="lv ${k['风险等级']}">${k['风险等级']} <span style="font-size:13px">（${k['总分']} 分）</span></div>
    <div>${esc(k['处理建议'])}</div>
    <ul class="items">${k['评分明细'].filter(i => i['加分'] > 0).map(i => `<li><span>${esc(i['因素'])}：${esc(i['数值'])}<span class="sub">${esc(i['规则'])}</span></span><span>+${i['加分']}</span></li>`).join('') || '<li class="empty">无加分项</li>'}</ul>
    ${k['缺失信息'].length ? `<div class="empty">待补充：${k['缺失信息'].join('、')}（左侧表单或直接对话）</div>` : ''}
    <div class="whatif"><h4>🔬 假设分析 <span class="sub">仅模拟，不修改病例</span></h4>
      <label>眼压 <input id="wIop" type="range" min="10" max="40" step="1" value="${p.iop ?? 16}"><b id="wIopV">${p.iop ?? 16}</b> mmHg</label>
      <label>年龄 <input id="wAge" type="range" min="20" max="90" step="1" value="${p.age ?? 50}"><b id="wAgeV">${p.age ?? 50}</b> 岁</label>
      <label><input id="wFam" type="checkbox" ${p.family_history ? 'checked' : ''}> 有家族史</label>
      <div class="res" id="wRes">拖动滑条查看风险变化</div></div>`;
  let t = null;
  const run = () => {
    $('#wIopV').textContent = $('#wIop').value; $('#wAgeV').textContent = $('#wAge').value;
    clearTimeout(t);
    t = setTimeout(async () => {
      try {
        const r = await api('/api/whatif', { patient: { iop: +$('#wIop').value, age: +$('#wAge').value, family_history: $('#wFam').checked } });
        const cur = S.risk, d = r['总分'] - cur['总分'];
        $('#wRes').innerHTML = `假设 → <span class="${r['风险等级']}">${r['风险等级']}（${r['总分']} 分）</span>` +
          (d ? `<span class="sub">较当前 ${d > 0 ? '+' : ''}${d} 分</span>` : '<span class="sub">与当前一致</span>');
      } catch (e) { $('#wRes').textContent = e.message; }
    }, 150);
  };
  ['#wIop', '#wAge', '#wFam'].forEach(id => $(id).addEventListener('input', run));
}

function renderReport(st) {
  const box = $('#reportCard');
  if (!st.metrics || !st.metrics.ok) { box.innerHTML = '<h3>报告与复核</h3><div class="empty">分析后可让智能体生成报告</div>'; return; }
  if (!st.report) {
    box.innerHTML = `<h3>报告与复核</h3><div class="empty">尚未生成报告</div>
      <button class="sm" id="btnAskReport" style="margin-top:8px">让智能体起草报告</button>`;
    $('#btnAskReport').onclick = () => send('请生成筛查报告');
    return;
  }
  const rv = st.review;
  box.innerHTML = `<h3>报告与复核 <a href="/reports/${st.report}" target="_blank">打开报告 ↗</a></h3>
    ${rv ? `<div class="stampbox signed">✔ ${esc(rv.doctor)} 医生已复核签发 · ${rv.time}${rv.edited ? '（修改过结论）' : ''}</div>`
         : `<div class="stampbox draft">草稿 · 待医生复核签发</div>`}
    <div class="review"><div class="sub" style="margin:0 0 3px">筛查结论（可修改）</div>
      <textarea id="rvText">${esc(st.conclusion)}</textarea>
      <div class="row"><input id="rvDoc" placeholder="复核医生姓名" value="${esc(rv ? rv.doctor : (localStorage.doctor || ''))}">
      <button class="sm" id="btnSign">${rv ? '重新签发' : '✔ 复核签发'}</button></div></div>`;
  $('#btnSign').onclick = async () => {
    try {
      localStorage.doctor = $('#rvDoc').value;
      const s2 = await api('/api/review', { doctor: $('#rvDoc').value, conclusion: $('#rvText').value });
      S = { ...S, ...s2 }; renderReport(S); renderSuggest(s2.suggestions); refreshCases();
      sysMsg(`报告已由 ${s2.review.doctor} 医生签发`);
    } catch (e) { sysMsg('签发失败：' + e.message); }
  };
}

function renderSuggest(list) {
  const box = $('#suggest'); box.innerHTML = '';
  (list || []).forEach(q => { const b = document.createElement('button'); b.textContent = q; b.onclick = () => send(q); box.appendChild(b); });
}

async function refreshCases() {
  const rows = await api('/api/cases');
  const ul = $('#caseList');
  ul.innerHTML = rows.length ? '' : '<li class="empty">暂无</li>';
  rows.forEach(r => {
    const li = document.createElement('li'); li.className = r.case_id === caseId ? 'cur' : '';
    li.innerHTML = `<span class="nm" title="${esc(r.image_name)}">${esc(r.image_name)}</span>
      <span>${r.level ? `<span class="tag ${r.level}">${r.level}</span>` : '<span class="tag">未评估</span>'}${r.signed ? ' ✔' : ''}</span>`;
    li.onclick = async () => { if (r.case_id === caseId) return; caseId = r.case_id; const st = await api('/api/state'); S = null; render(st); rebuildChat(st.chat_log); };
    ul.appendChild(li);
  });
}

/* =================== 对话：流式步骤 + 数值溯源 =================== */
function addMsg(role, html) {
  const d = document.createElement('div'); d.className = 'msg ' + role; d.innerHTML = html;
  $('#chat').appendChild(d); $('#chat').scrollTop = 1e9; return d;
}
function sysMsg(t) { addMsg('sys', esc(t)); }
function capabilityCard() {
  addMsg('cap', `<h4>您好，我是青光眼筛查智能助手</h4>
    <div class="two"><div><b>我能做</b><ul><li>定位并分割视盘、视杯（PSTF-Net）</li><li>计算杯盘比、四象限盘沿、ISNT</li>
    <li>结合病史做透明的风险分层</li><li>解答青光眼相关问题</li><li>起草筛查报告，供医生复核签发</li></ul></div>
    <div class="no"><b>我不能做</b><ul><li>确诊青光眼</li><li>替代眼压、视野、OCT 检查</li><li>分析非眼底彩照图像</li>
    <li>编造数值 —— 回答中的数字都可悬停查看出处</li></ul></div></div>`);
}
function rebuildChat(log) {
  $('#chat').innerHTML = ''; capabilityCard();
  (log || []).forEach(m => m.role === 'user' ? addMsg('user', esc(m.text)) : m.role === 'system' ? sysMsg(m.text) : addMsg('bot', fmt(m.text, null)));
}
function fmt(text, fc) {                              // 轻量排版 + 数值内联溯源（位置由后端 spans 给出）
  const spans = (fc && fc.spans) || [];
  let raw = '', pos = 0;
  spans.forEach((sp, k) => { raw += text.slice(pos, sp.start) + `\u0001${k}\u0002`; pos = sp.end; });
  raw += text.slice(pos);
  let h = esc(raw).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
  return h.replace(/\u0001(\d+)\u0002/g, (_, k) => { const sp = spans[+k], s = esc(text.slice(sp.start, sp.end));
    return `<span class="cite${sp.status === 'ok' ? '' : ' bad'}" data-src="${esc(sp.source)}">${s}</span>`; });
}
function stepLi(ul, cls, html) { const li = document.createElement('li'); li.className = cls; li.innerHTML = html; ul.appendChild(li); return li; }

async function send(text) {
  text = (text || '').trim(); if (!text) return;
  addMsg('user', esc(text)); $('#msg').value = '';
  const bot = addMsg('bot', ''); const ul = document.createElement('ul'); ul.className = 'steps'; bot.appendChild(ul);
  const body = document.createElement('div'); bot.appendChild(body);
  let think = stepLi(ul, 'think run', '正在理解问题…');
  const running = {}; let live = '';
  $('#btnSend').disabled = true; $('#suggest').innerHTML = '';
  try {
    const resp = await fetch('/api/chat_stream', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, case_id: caseId }) });
    if (!resp.ok) throw new Error((await resp.json()).error);
    const reader = resp.body.getReader(), dec = new TextDecoder(); let buf = '';
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf('\n\n')) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith('data: ')) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === 'thinking') {
          if (think) think.remove();
          think = stepLi(ul, 'think run', ev.step === 1 ? '规划中：决定调用哪些工具…' : `整合结果，第 ${ev.step} 轮推理…`);
        } else if (ev.type === 'text') {             // 最终回答逐字显示
          if (think) { think.remove(); think = null; }
          live += ev.delta; body.innerHTML = fmt(live, null) + '<span class="caret"></span>';
        } else if (ev.type === 'text_reset') {
          live = ''; body.innerHTML = '';
          if (ev.reason) { if (think) think.remove(); think = stepLi(ul, 'think run', esc(ev.reason) + '…'); }
        } else if (ev.type === 'tool_start') {
          if (think) { think.remove(); think = null; }
          running[ev.tool] = stepLi(ul, 'run', `<b>${esc(ev.label)}</b> <span class="s">执行中…</span>`);
          if (ev.tool === 'segment_optic_disc') busy(true, 'PSTF-Net 分割中…');
        } else if (ev.type === 'tool_end') {
          const li = running[ev.tool] || stepLi(ul, '', '');
          li.className = ev.ok ? 'ok' : 'err';
          li.innerHTML = `<b>${esc(ev.label)}</b> <span class="s">${esc(ev.summary)}</span><span class="ms">${(ev.ms / 1000).toFixed(1)}s</span>`;
          delete running[ev.tool]; busy(false);
        } else if (ev.type === 'final') {
          if (think) { think.remove(); think = null; }
          // 把完整参数/结果挂到对应步骤上，点击展开
          const done = [...ul.querySelectorAll('li.ok,li.err')];
          ev.trace.forEach((t, k) => { if (done[k]) done[k].innerHTML = `<details><summary>${done[k].innerHTML}</summary><pre>${esc(JSON.stringify({ 参数: t.args, 结果: t.result }, null, 2))}</pre></details>`; });
          if (!ev.trace.length) ul.remove();
          const fc = ev.fact_check;
          body.innerHTML = fmt(ev.reply, fc) +
            (fc.checked ? ((fc.unverified.length + fc.mismatch.length) ? `<div class="fc bad">⚠ ${fc.unverified.length + fc.mismatch.length} 个数值未通过校验（标红，悬停查看原因），请核对</div>`
              : `<div class="fc ok">✔ 回答中 ${fc.checked} 个数值均可溯源${ev.corrected ? '（已自动修正 1 次）' : ''}（悬停查看出处）</div>`) : '') +
            `<div class="meta">${ev.mode === 'llm' ? '大模型智能体' : '离线模板'}${ev.error ? ' · ' + esc(ev.error) + '，已自动降级' : ''}${ev.usage && ev.usage.total_tokens ? ' · ' + ev.usage.total_tokens + ' tokens' : ''}</div>`;
          render(ev.state);
        } else if (ev.type === 'error') {
          body.innerHTML = `<span style="color:var(--red)">出错：${esc(ev.message)}</span>`;
        }
        $('#chat').scrollTop = 1e9;
      }
    }
  } catch (e) { body.innerHTML = `<span style="color:var(--red)">出错：${esc(e.message)}</span>`; }
  busy(false); $('#btnSend').disabled = false;
}

/* =================== 上传 / 其他 =================== */
async function uploadFile(f) {
  const fd = new FormData(); fd.append('file', f);
  const st = await api('/api/upload', fd, true); S = null; render(st); rebuildChat([]);
  sysMsg(`已载入 ${f.name}，请在图上点击视盘中心`);
}
$('#file').addEventListener('change', ev => { if (ev.target.files[0]) uploadFile(ev.target.files[0]); ev.target.value = ''; });
for (const zone of [$('#drop'), viewer]) {
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add(zone === viewer ? 'drag-over' : 'hover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over', 'hover'));
  zone.addEventListener('drop', e => { e.preventDefault(); zone.classList.remove('drag-over', 'hover'); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); });
}
$('#sample').addEventListener('change', async ev => {
  if (!ev.target.value) return;
  const fd = new FormData(); fd.append('sample', ev.target.value);
  const st = await api('/api/upload', fd, true); S = null; render(st); rebuildChat([]);
  sysMsg(`已载入示例病例 ${ev.target.value}，请在图上点击视盘中心`); ev.target.value = '';
});
$('#btnSend').onclick = () => send($('#msg').value);
$('#msg').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send($('#msg').value); } });
$('#btnNew').onclick = async () => { caseId = null; S = null; render(await api('/api/new', {})); rebuildChat([]); };
$('#btnCfg').onclick = async () => {
  const c = await api('/api/config');
  $('#cfgInfo').textContent = `模型：${c.model}　接口：${c.base_url}　API Key：${c.key_set ? '已配置（尾号 ' + c.key_tail + '）' : '未配置'}`;
  $('#cfgMask').hidden = false;
};
$('#cfgClose').onclick = () => $('#cfgMask').hidden = true;
$('#cfgSave').onclick = async () => { await api('/api/config', { api_key: $('#cfgKey').value }); $('#cfgKey').value = ''; $('#cfgMask').hidden = true; render(await api('/api/state')); };

(async () => {
  const s = await api('/samples');
  s.forEach(n => { const o = document.createElement('option'); o.value = n; o.textContent = n; $('#sample').appendChild(o); });
  render(await api('/api/new', {})); rebuildChat([]);
})();

/* 演示模式：地址栏加 #demo 自动走一遍流程（录制演示视频 / 自动截图用） */
if (location.hash === '#demo') setTimeout(async () => {
  const fd = new FormData(); fd.append('sample', '病例A_T0010.jpg');
  const st = await api('/api/upload', fd, true); S = null; render(st); rebuildChat([]);
  await reanalyze(undefined, undefined, '分析完成');
  await send('患者 68 岁，眼压 25 mmHg，母亲有青光眼，请评估风险');
  $('#btnZoomDisc').click(); V.layers.sectors = true; applyLayers();
}, 800);
