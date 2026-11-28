"""Render a standalone comparison HTML page embedding the registry data.

The output must open directly in a browser without CDN or network access.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CLASSES = ("non_gland", "non_cancer", "GP3", "GP4", "GP5")

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<title>Experiment registry</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       margin: 1rem; color: #222; }
h1 { font-size: 1.3rem; margin-bottom: 0.3rem; }
.toolbar { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center;
           margin: 0.6rem 0 1rem; }
.toolbar label { font-size: 0.85rem; }
.toolbar select, .toolbar input { font-size: 0.85rem; padding: 2px 4px; }
table { border-collapse: collapse; font-size: 0.82rem; width: 100%; margin-bottom: 1rem; }
th, td { border: 1px solid #d0d0d0; padding: 3px 6px; text-align: left; vertical-align: top; }
th { background: #f3f3f3; cursor: pointer; user-select: none; }
th.sorted-asc::after { content: " \\25B2"; }
th.sorted-desc::after { content: " \\25BC"; }
tr.selected { background: #fffbd1; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.unknown { color: #a94442; font-style: italic; }
.detail { margin: 0.8rem 0; padding: 0.6rem; background: #f8f8f8;
          border: 1px solid #ddd; border-radius: 4px; }
.detail h2 { font-size: 1rem; margin: 0 0 0.4rem; }
.diff { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; }
.diff .col { background: white; padding: 0.4rem; border: 1px solid #e0e0e0; }
.diff h3 { font-size: 0.95rem; margin: 0 0 0.3rem; }
.diff table { font-size: 0.78rem; }
.diff .differ { background: #fff3cd; }
details { margin: 0.2rem 0; }
.badge { font-size: 0.7rem; padding: 1px 5px; border-radius: 3px; background: #eef;
         color: #224; margin-left: 0.3rem; }
.badge.rev { background: #fde8d0; color: #8a3f0a; }
.badge.reeval { background: #e0efd4; color: #2d5c13; }
.badge.incomplete { background: #fbe0e0; color: #8a1a1a; }
.notice { font-size: 0.78rem; color: #666; margin-bottom: 0.4rem; }
</style>
</head>
<body>
<h1>Experiment registry</h1>
<div class="notice">
  保存元環境と取り込み処理環境を区別します。hold-outとCVは別評価として並べ、単一の総合順位は作りません。
</div>
<div class="toolbar">
  <label>source: <select id="filter-source"><option value="">(all)</option></select></label>
  <label>sampling: <select id="filter-sampling"><option value="">(all)</option></select></label>
  <label>model: <select id="filter-model"><option value="">(all)</option></select></label>
  <label>eval: <select id="filter-split"><option value="">(all)</option></select></label>
  <label>status: <select id="filter-status"><option value="">(all)</option></select></label>
  <label>search: <input id="filter-search" type="text" placeholder="name / id"></label>
  <span class="notice" id="counter"></span>
</div>
<table id="experiments">
<thead>
<tr>
  <th data-key="experiment_name">experiment</th>
  <th data-key="source_id">source</th>
  <th data-key="sampling_method">sampling</th>
  <th data-key="input_size_px" class="num">input px</th>
  <th data-key="crop_start_step_px" class="num">step px</th>
  <th data-key="model_name">model</th>
  <th data-key="encoder">encoder</th>
  <th data-key="evaluation_split">eval</th>
  <th data-key="inference_tile_size_px" class="num">infer tile</th>
  <th data-key="validation_mode">val mode</th>
  <th data-key="status">status</th>
  <th data-key="foreground_macro_iou" class="num">fg macro IoU</th>
  __IOU_HEADERS__
  <th data-key="images_evaluated" class="num">img</th>
  <th data-key="cases_evaluated" class="num">case</th>
</tr>
</thead>
<tbody id="rows"></tbody>
</table>
<div class="detail" id="selection">
  <h2>選択 (0 / 2): クリックで最大2件選び、方法と結果の差を表示します</h2>
  <div class="diff" id="diff"></div>
</div>
<script id="registry-data" type="application/json">__DATA__</script>
<script>__SCRIPT__</script>
</body>
</html>
"""


_SCRIPT = r"""
const DATA = JSON.parse(document.getElementById('registry-data').textContent);
const CLASSES = ['non_gland', 'non_cancer', 'GP3', 'GP4', 'GP5'];
const state = { sortKey: 'experiment_name', sortAsc: true, selected: [] };

function populateFilter(id, key) {
  const select = document.getElementById(id);
  const values = new Set();
  DATA.forEach(r => { if (r[key]) values.add(r[key]); });
  Array.from(values).sort().forEach(v => {
    const opt = document.createElement('option');
    opt.value = v; opt.textContent = v;
    select.appendChild(opt);
  });
  select.addEventListener('change', render);
}

function filtered() {
  const source = document.getElementById('filter-source').value;
  const sampling = document.getElementById('filter-sampling').value;
  const model = document.getElementById('filter-model').value;
  const split = document.getElementById('filter-split').value;
  const status = document.getElementById('filter-status').value;
  const search = document.getElementById('filter-search').value.toLowerCase();
  return DATA.filter(r => (
    (!source || r.source_id === source) &&
    (!sampling || r.sampling_method === sampling) &&
    (!model || r.model_name === model) &&
    (!split || r.evaluation_split === split) &&
    (!status || r.status === status) &&
    (!search || (r.experiment_name || '').toLowerCase().includes(search) ||
      (r.experiment_id || '').toLowerCase().includes(search))
  ));
}

function sortRows(rows) {
  const key = state.sortKey;
  const sign = state.sortAsc ? 1 : -1;
  return rows.slice().sort((a, b) => {
    const av = a[key], bv = b[key];
    if (av == null && bv == null) return 0;
    if (av == null) return 1;
    if (bv == null) return -1;
    if (typeof av === 'number' && typeof bv === 'number') return sign * (av - bv);
    return sign * String(av).localeCompare(String(bv));
  });
}

function formatNumber(v) {
  if (v == null) return '<span class="unknown">unknown</span>';
  if (typeof v === 'number') return v.toFixed(4);
  return String(v);
}

function badge(record) {
  const parts = [];
  if (record.kind === 're_evaluation') parts.push('<span class="badge reeval">re-eval</span>');
  if (record.revision_of) parts.push('<span class="badge rev">rev' + record.revision_index + '</span>');
  if (record.status && record.status !== 'complete')
    parts.push('<span class="badge incomplete">' + record.status + '</span>');
  return parts.join('');
}

function render() {
  const tbody = document.getElementById('rows');
  tbody.innerHTML = '';
  const rows = sortRows(filtered());
  rows.forEach(r => {
    const tr = document.createElement('tr');
    tr.dataset.id = r.experiment_id;
    if (state.selected.includes(r.experiment_id)) tr.classList.add('selected');
    const cells = [
      (r.experiment_name || '') + badge(r),
      r.source_id || '',
      r.sampling_method || '<span class="unknown">unknown</span>',
      formatNumber(r.input_size_px),
      formatNumber(r.crop_start_step_px),
      r.model_name || '<span class="unknown">unknown</span>',
      r.encoder || '',
      r.evaluation_split || '',
      formatNumber(r.inference_tile_size_px),
      r.validation_mode || '',
      r.status || '',
      formatNumber(r.foreground_macro_iou),
    ];
    CLASSES.forEach(c => cells.push(formatNumber(r['iou_' + c])));
    cells.push(formatNumber(r.images_evaluated));
    cells.push(formatNumber(r.cases_evaluated));
    cells.forEach((text, idx) => {
      const td = document.createElement('td');
      td.innerHTML = text;
      if (idx >= 3 && idx <= 4) td.classList.add('num');
      if (idx >= 8 && idx <= 9) td.classList.add('num');
      if (idx >= 11) td.classList.add('num');
      td.classList.remove('num');
      if ([3, 4, 8, 11, 12, 13, 14, 15, 16, 17, 18].includes(idx)) td.classList.add('num');
      tr.appendChild(td);
    });
    tr.addEventListener('click', () => toggleSelection(r.experiment_id));
    tbody.appendChild(tr);
  });
  document.getElementById('counter').textContent = rows.length + ' / ' + DATA.length + ' 件';
  renderDiff();
  renderSortMarkers();
}

function renderSortMarkers() {
  document.querySelectorAll('th').forEach(th => {
    th.classList.remove('sorted-asc', 'sorted-desc');
    if (th.dataset.key === state.sortKey)
      th.classList.add(state.sortAsc ? 'sorted-asc' : 'sorted-desc');
  });
}

function toggleSelection(id) {
  const idx = state.selected.indexOf(id);
  if (idx >= 0) state.selected.splice(idx, 1);
  else {
    state.selected.push(id);
    if (state.selected.length > 2) state.selected.shift();
  }
  render();
}

function findDetail(id) { return DETAILS.find(d => d.experiment_id === id); }

function diffTable(a, b, fields, title) {
  const rows = fields.map(([label, path]) => {
    const va = pick(a, path), vb = pick(b, path);
    const differ = JSON.stringify(va) !== JSON.stringify(vb) ? ' differ' : '';
    return '<tr class="' + differ.trim() + '"><th>' + label +
      '</th><td>' + fmt(va) + '</td><td>' + fmt(vb) + '</td></tr>';
  });
  return '<h3>' + title + '</h3><table><tr><th></th><th>A</th><th>B</th></tr>' +
    rows.join('') + '</table>';
}

function pick(obj, path) {
  return path.split('.').reduce((acc, k) => (acc == null ? null : acc[k]), obj);
}

function fmt(v) {
  if (v == null) return '<span class="unknown">unknown</span>';
  if (typeof v === 'number') return v.toFixed(6);
  if (typeof v === 'object') return '<code>' + JSON.stringify(v) + '</code>';
  return String(v);
}

function renderDiff() {
  const box = document.getElementById('diff');
  const header = document.querySelector('#selection h2');
  header.textContent = '選択 (' + state.selected.length + ' / 2): クリックで最大2件選び、方法と結果の差を表示します';
  if (state.selected.length < 2) { box.innerHTML = ''; return; }
  const a = findDetail(state.selected[0]);
  const b = findDetail(state.selected[1]);
  if (!a || !b) { box.innerHTML = ''; return; }
  const methodFields = [
    ['experiment_id', 'experiment_id'],
    ['source_id', 'source_id'],
    ['sampling.method', 'sampling.method'],
    ['sampling.input_size_px', 'sampling.input_size_px'],
    ['sampling.crop_start_step_px', 'sampling.crop_start_step_px'],
    ['model_name', 'model_and_training.model_name'],
    ['encoder', 'model_and_training.encoder'],
    ['epochs', 'model_and_training.epochs'],
    ['optimizer', 'model_and_training.optimizer'],
    ['learning_rate', 'model_and_training.learning_rate'],
    ['class_weighting', 'model_and_training.class_weighting'],
    ['normalization', 'model_and_training.normalization'],
    ['inference.tile_size_px', 'inference.tile_size_px'],
    ['inference.validation_mode', 'inference.validation_mode'],
  ];
  const resultFields = [
    ['results.status', 'results.status'],
    ['results.evaluation_split', 'results.evaluation_split'],
    ['foreground_macro_iou', 'results.primary.primary_case_mean_foreground_macro_iou'],
  ].concat(CLASSES.map(c => ['iou.' + c, 'results.primary.primary_case_mean_iou.' + c]));
  box.innerHTML =
    '<div class="col"><h3>A: ' + a.experiment_id + '</h3></div>' +
    '<div class="col"><h3>B: ' + b.experiment_id + '</h3></div>' +
    '<div class="col" style="grid-column: 1 / span 2">' +
      diffTable(a, b, methodFields, '方法・条件') +
      diffTable(a, b, resultFields, '結果') +
    '</div>';
}

['filter-source', 'filter-sampling', 'filter-model', 'filter-split', 'filter-status']
  .forEach((id, idx) => populateFilter(id, ['source_id', 'sampling_method', 'model_name', 'evaluation_split', 'status'][idx]));
document.getElementById('filter-search').addEventListener('input', render);
document.querySelectorAll('th').forEach(th => {
  th.addEventListener('click', () => {
    const key = th.dataset.key;
    if (!key) return;
    if (state.sortKey === key) state.sortAsc = !state.sortAsc;
    else { state.sortKey = key; state.sortAsc = true; }
    render();
  });
});
render();
"""


def _summary_row(record: dict[str, Any]) -> dict[str, Any]:
    sampling = record.get("sampling") or {}
    model = record.get("model_and_training") or {}
    inference = record.get("inference") or {}
    results = record.get("results") or {}
    primary = results.get("primary") or {}
    iou = primary.get("primary_case_mean_iou") or {}
    row: dict[str, Any] = {
        "experiment_id": record["experiment_id"],
        "experiment_name": record.get("experiment_name"),
        "source_id": record.get("source_id"),
        "kind": record.get("kind"),
        "sampling_method": sampling.get("method"),
        "input_size_px": sampling.get("input_size_px"),
        "crop_start_step_px": sampling.get("crop_start_step_px"),
        "model_name": model.get("model_name"),
        "encoder": model.get("encoder"),
        "evaluation_split": results.get("evaluation_split"),
        "inference_tile_size_px": inference.get("tile_size_px"),
        "validation_mode": inference.get("validation_mode"),
        "status": results.get("status"),
        "foreground_macro_iou": primary.get("primary_case_mean_foreground_macro_iou"),
        "images_evaluated": results.get("images_evaluated"),
        "cases_evaluated": results.get("cases_evaluated"),
        "revision_of": record.get("revision_of"),
        "revision_index": record.get("revision_index"),
    }
    for c in CLASSES:
        row[f"iou_{c}"] = iou.get(c)
    return row


def write_comparison_html(registry_dir: Path, records: dict[str, dict[str, Any]]) -> Path:
    summaries = [_summary_row(r) for r in records.values()]
    summaries.sort(key=lambda r: r["experiment_id"])
    data_json = json.dumps(summaries, ensure_ascii=False)
    details_json = json.dumps(list(records.values()), ensure_ascii=False)
    iou_headers = "\n  ".join(f'<th data-key="iou_{c}" class="num">IoU {c}</th>' for c in CLASSES)
    script = "const DETAILS = " + details_json + ";\n" + _SCRIPT
    html = (
        _HTML_TEMPLATE.replace("__IOU_HEADERS__", iou_headers)
        .replace("__DATA__", data_json)
        .replace("__SCRIPT__", script)
    )
    target = registry_dir / "comparison.html"
    target.write_text(html, encoding="utf-8")
    return target
