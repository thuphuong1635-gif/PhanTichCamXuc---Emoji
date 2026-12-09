const $ = s => document.querySelector(s);
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const ICON = ['😡', '😐', '😊'], NAMES = ['Tiêu cực', 'Trung lập', 'Tích cực'];

document.querySelectorAll('.tab').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === b.dataset.tab));
  if (b.dataset.tab === 'metrics') loadMetrics();
});
document.querySelectorAll('.emo').forEach(b => b.onclick = () => {
  const t = $('#text'); t.value += (t.value && !t.value.endsWith(' ') ? ' ' : '') + b.dataset.e; t.focus();
});
document.querySelectorAll('.chip').forEach(b => b.onclick = () => { $('#text').value = b.dataset.s; $('#form').requestSubmit(); });

$('#form').onsubmit = async e => {
  e.preventDefault();
  const btn = $('.go'); btn.disabled = true;
  const body = {text: $('#text').value, model: $('#model').value, variant: $('#variant').value};
  try {
    const r = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const d = await r.json();
    if (!r.ok) { $('#out').className = 'card result'; $('#out').innerHTML = `<h2>Kết quả</h2><p class="placeholder">${esc(d.error)}</p>`; return; }
    render(d);
  } finally { btn.disabled = false; }
};

function render(d) {
  const bars = d.probs.map((p, i) => `<div class="bar k${i}"><span>${NAMES[i]}</span><div class="tr"><div class="fl" style="width:${p}%"></div></div><span class="pc">${p.toFixed(1)}%</span></div>`).join('');
  const rows = d.compare.map(c => `<tr><td>${esc(c.variant)}</td><td><span class="pill p${c.k}">${c.label}</span></td><td class="n">${c.probs[0]}%</td><td class="n">${c.probs[1]}%</td><td class="n">${c.probs[2]}%</td></tr>`).join('');
  $('#out').className = 'card result';
  $('#out').innerHTML = `
    <h2>Kết quả</h2>
    <div class="verdict v${d.k}"><span class="ic">${ICON[d.k]}</span><div><div class="lb">${d.label}</div><div class="cf">Độ tin cậy ${d.confidence}%</div></div></div>
    <div class="bars">${bars}</div>
    <h3>Sau khi xử lý emoji</h3>
    <div class="flow"><div class="step">${esc(d.emoji_text) || '(rỗng)'}</div></div>
    <h3>So sánh 3 cách xử lý emoji</h3>
    <div class="tw"><table><thead><tr><th>Cách xử lý</th><th>Nhãn</th><th class="n">Tiêu cực</th><th class="n">Trung lập</th><th class="n">Tích cực</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

let MET = null;
async function loadMetrics() {
  if (MET) return;
  MET = await (await fetch('/api/metrics')).json();
  const best = Math.max(...MET.map(m => m.acc_raw));
  $('#mt tbody').innerHTML = MET.map((m, i) => `<tr data-i="${i}"><td>${esc(m.model)}</td><td>${esc(m.variant)}</td><td class="n"><b>${m.acc.toFixed(1)}%</b>${m.acc_raw === best ? ' ★' : ''}</td><td class="n">${m.f1.toFixed(1)}%</td><td class="n">${m.acc_emoji.toFixed(1)}%</td></tr>`).join('');
  document.querySelectorAll('#mt tbody tr').forEach(tr => tr.onclick = () => showCM(+tr.dataset.i));
  showCM(MET.findIndex(m => m.mk === 'LR' && m.var === 'sent'));
}
function showCM(i) {
  document.querySelectorAll('#mt tbody tr').forEach((tr, j) => tr.classList.toggle('sel', j === i));
  const m = MET[i], cm = m.cm;
  $('#cmtitle').textContent = `Ma trận nhầm lẫn: ${m.model} · ${m.variant}`;
  const mx = Math.max(...cm.flat());
  const cell = (v, r, c) => { const a = r === c ? 0.15 + 0.7 * v / mx : 0.05 + 0.5 * v / mx; const col = r === c ? '30,132,73' : '192,57,43'; return `<td class="c" style="background:rgba(${col},${a.toFixed(2)})">${v}</td>`; };
  $('#cm').innerHTML = `<div class="tw"><table class="cmt"><tr><th></th><th colspan="3">Dự đoán</th></tr><tr><th>Thực tế</th>${NAMES.map(n => `<th>${n}</th>`).join('')}</tr>${cm.map((row, r) => `<tr><th>${NAMES[r]}</th>${row.map((v, c) => cell(v, r, c)).join('')}</tr>`).join('')}</table></div>`;
}
