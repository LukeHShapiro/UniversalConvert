/* UniversalConvert interface. Plain JavaScript, no libraries, no network access. */
(function () {
  'use strict';

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var TOKEN = ($('meta[name="uc-token"]') || {}).content || '';
  var MM_PER_IN = 25.4;

  var NAMES = {
    png: 'PNG', jpeg: 'JPEG', webp: 'WebP', bmp: 'BMP', tiff: 'TIFF', gif: 'GIF',
    avif: 'AVIF', ico: 'ICO', pdf: 'PDF', svg: 'SVG', dxf: 'DXF',
    'laser:sketch': 'Laser: sketch', 'laser:clean': 'Laser: clean lines', 'laser:tone': 'Laser: tone layers', 'laser:hatch': 'Laser: hatch lines', 'laser:lines': 'Laser: line drawing',
    'laser:regions': 'Laser: flat regions', 'laser:outline': 'Laser: outline'
  };
  var DETAIL_SCALE = { tone: 0.6, hatch: 1.2, regions: 0.6, outline: 0.2 };
  // Styles that split the picture into grey bands, and so share the grey controls.
  var BAND_MODES = ['tone', 'hatch', 'regions'];
  var STEPS = ['natural', 'even', 'balanced'];

  var S = {
    native: false,
    units: 'in',
    prefs: {},
    engDefaults: null,
    neural: { available: false, device: null, reason: null },
    subject: { available: false, reason: null },
    files: [],
    nextId: 1,
    outMode: 'same',
    outDir: '',
    opts: { quality: 90, lossless: false, dpi: 300, frames: 'all', maxw: null, maxh: null, grey: false, overwrite: 'rename', dxf: 'mm' },
    running: false,
    batch: null,
    jobRows: [],
    poll: null,
    lastBatchOutputs: []
  };

  // ------------------------------------------------------------------ helpers
  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === 'class') el.className = v;
        else if (k === 'text') el.textContent = v;
        else if (k.slice(0, 2) === 'on') el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? '' : v);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var c = arguments[i];
      if (c === null || c === undefined) continue;
      el.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    }
    return el;
  }
  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function baseName(p) { return String(p).split(/[\\/]/).pop(); }
  function dirName(p) {
    var m = String(p).match(/^(.*)[\\/][^\\/]*$/);
    return m ? m[1] : '';
  }
  function plural(n, one, many) { return n + ' ' + (n === 1 ? one : (many || one + 's')); }
  function friendlyName(t) { return NAMES[t] || String(t).toUpperCase(); }

  var api = {
    call: function (method, path, body, signal) {
      var init = { method: method, headers: { 'X-UC-Token': TOKEN }, signal: signal };
      if (body !== undefined) {
        init.headers['Content-Type'] = 'application/json';
        init.body = JSON.stringify(body);
      }
      return fetch(path, init).then(function (resp) {
        return resp.json().catch(function () { return {}; }).then(function (data) {
          if (!resp.ok) throw new Error(data.error || 'Something went wrong. Please try again.');
          return data;
        });
      }, function (err) {
        if (err && err.name === 'AbortError') throw err;
        throw new Error('The app is not responding. Close this window and open it again.');
      });
    },
    get: function (path) { return api.call('GET', path); },
    post: function (path, body, signal) { return api.call('POST', path, body || {}, signal); }
  };

  function notice(text) { $('#notice').textContent = text || ''; }

  function savePrefs(changes) {
    Object.keys(changes).forEach(function (k) { S.prefs[k] = changes[k]; });
    return api.post('/api/prefs', changes).then(function (p) { S.prefs = p; }, function (e) { notice(e.message); });
  }

  // ------------------------------------------------------------------ file list
  function modeOf(target) { return target.indexOf('laser:') === 0 ? target.slice(6) : null; }

  function defaultTarget(f) {
    var pick = function (list) { for (var i = 0; i < list.length; i++) if (f.targets.indexOf(list[i]) >= 0) return list[i]; return f.targets[0] || ''; };
    var bulk = $('#all-target').dataset.last;
    if (bulk && f.targets.indexOf(bulk) >= 0) return bulk;
    if (f.kind === 'dxf') return pick(['svg', 'pdf', 'png']);
    return pick(['png', 'jpeg', 'pdf']);
  }

  function addDescribed(items) {
    var seen = {};
    S.files.forEach(function (f) { seen[f.path.toLowerCase()] = true; });
    var added = 0, bad = 0, dup = 0;
    items.forEach(function (it) {
      if (seen[it.path.toLowerCase()]) { dup++; return; }
      seen[it.path.toLowerCase()] = true;
      var f = it;
      f.id = S.nextId++;
      f.target = f.error ? '' : defaultTarget(f);
      f.engrave = null;
      f.status = '';
      f.warnings = [];
      f.outputs = [];
      f.failure = null;
      S.files.push(f);
      $('#list').appendChild(renderRow(f));
      if (f.error) bad++; else added++;
    });
    return { added: added, bad: bad, dup: dup };
  }

  function addPaths(paths) {
    paths = (paths || []).map(String).filter(function (p) { return p.trim(); });
    if (!paths.length) return Promise.resolve();
    notice('Reading files');
    return api.post('/api/describe', { paths: paths, recursive: $('#recursive').checked }).then(function (r) {
      var res = addDescribed(r.files || []);
      var parts = [];
      if (res.added) parts.push('Added ' + plural(res.added, 'file') + '.');
      if (res.bad) parts.push(plural(res.bad, 'file') + ' cannot be converted.');
      if (res.dup) parts.push(plural(res.dup, 'file') + ' already in the list.');
      if (!parts.length) parts.push('No files that can be converted were found there.');
      notice(parts.join(' '));
      refreshAll();
    }, function (e) { notice(e.message); });
  }

  function renderRow(f) {
    var li = h('li', { class: 'row', 'data-id': f.id });
    f.el = li;
    li.appendChild(h('span', { class: 'name', title: f.path, text: f.name }));
    li.appendChild(h('span', { class: 'type', text: f.format }));
    if (f.error) {
      li.classList.add('bad');
      li.appendChild(h('span', { class: 'reason', text: f.error }));
    } else {
      li.appendChild(h('span', { class: 'detail', text: f.detail }));
      var sel = h('select', { 'aria-label': 'Convert ' + f.name + ' to' });
      f.targets.forEach(function (t) { sel.appendChild(h('option', { value: t, text: friendlyName(t) })); });
      sel.value = f.target;
      sel.addEventListener('change', function () { f.target = sel.value; refreshRow(f); });
      f.sel = sel;
      li.appendChild(h('div', { class: 'to' }, h('span', { class: 'muted', 'aria-hidden': 'true', text: 'to' }), sel));
      f.optsBtn = h('button', { type: 'button', class: 'btn small opts', text: 'Engraving options', onclick: function () { openEngrave(f); } });
      li.appendChild(f.optsBtn);
      f.statusEl = h('div', { class: 'status' });
      li.appendChild(f.statusEl);
    }
    var rm = h('button', { type: 'button', class: 'btn icon rm', 'aria-label': 'Remove ' + f.name, title: 'Remove', text: '×',
      onclick: function () { removeRow(f); } });
    f.rmBtn = rm;
    li.appendChild(rm);
    refreshRow(f);
    return li;
  }

  function statusLabel(f) {
    return { queued: 'Waiting', working: 'Converting', done: 'Done', skipped: 'Skipped' }[f.status] || (f.status === 'error' ? (f.failure || 'Could not convert this file.') : '');
  }

  function refreshRow(f) {
    if (f.error) return;
    var laser = f.target.indexOf('laser:') === 0;
    f.optsBtn.hidden = !laser;
    f.sel.disabled = S.running;
    f.optsBtn.disabled = S.running;
    f.rmBtn.disabled = S.running;
    var li = f.el;
    li.className = 'row' + (f.status ? ' has-status st-' + f.status : '');
    var box = f.statusEl;
    box.textContent = '';
    if (f.status) {
      box.appendChild(h('span', { class: 'state', text: statusLabel(f) }));
      var notes = [];
      if (f.status === 'done' && f.outputs.length) {
        notes.push(f.outputs.length <= 3 ? 'Saved ' + f.outputs.map(baseName).join(', ') : 'Saved ' + plural(f.outputs.length, 'file'));
      }
      if (f.status === 'skipped' && !f.warnings.length && S.opts.overwrite === 'skip') notes.push('A file with that name already exists.');
      f.warnings.forEach(function (w) { notes.push(w); });
      if (notes.length) {
        var ul = h('ul', { class: 'notes' });
        notes.forEach(function (n) { ul.appendChild(h('li', { text: n })); });
        box.appendChild(ul);
      }
    }
  }

  function removeRow(f) {
    if (S.running) return;
    S.files = S.files.filter(function (g) { return g !== f; });
    f.el.remove();
    refreshAll();
  }

  function convertible() { return S.files.filter(function (f) { return !f.error && f.target; }); }

  function refreshAll() {
    var hasFiles = S.files.length > 0;
    $('#drop').classList.toggle('empty', !hasFiles);
    var title = $('#drop-title');
    title.textContent = 'Drop files or folders here';
    // Union of targets, in the order the engine lists them.
    var all = $('#all-target');
    var order = Object.keys(NAMES);
    var union = {};
    convertible().forEach(function (f) { f.targets.forEach(function (t) { union[t] = true; }); });
    var keep = all.value;
    all.textContent = '';
    all.appendChild(h('option', { value: '', text: 'Choose a type' }));
    order.filter(function (t) { return union[t]; }).forEach(function (t) { all.appendChild(h('option', { value: t, text: friendlyName(t) })); });
    all.value = '';
    all.disabled = S.running || !Object.keys(union).length;
    $('#convert-btn').disabled = S.running || !convertible().length;
    $('#options-btn').disabled = S.running;
    S.files.forEach(refreshRow);
  }

  // ------------------------------------------------------------------ bottom bar
  function setOutMode(mode) {
    S.outMode = mode;
    $('#save-to').value = mode;
    var custom = mode === 'custom';
    $('#choose-folder').hidden = !(custom && S.native);
    $('#folder-label').hidden = !(custom && S.native && S.outDir);
    $('#folder-input').hidden = !(custom && !S.native);
    $('#folder-label').textContent = S.outDir ? baseName(S.outDir) || S.outDir : '';
    $('#folder-label').title = S.outDir || '';
    $('#folder-input').value = S.outDir || '';
  }

  function pickFolder() {
    return api.post('/api/pick', { kind: 'folder' }).then(function (r) {
      var p = (r.paths || [])[0];
      if (p) { S.outDir = p; }
      return !!p;
    }, function (e) { notice(e.message); return false; });
  }

  function persistOut() { savePrefs({ out_dir: S.outMode === 'custom' && S.outDir ? S.outDir : null }); }

  function readOptions() {
    var q = $('#o-quality');
    S.opts.quality = parseInt(q.value, 10) || 90;
    $('#o-quality-out').textContent = S.opts.quality;
    S.opts.lossless = $('#o-lossless').checked;
    S.opts.dpi = parseFloat($('#o-dpi').value) || 300;
    S.opts.frames = document.querySelector('input[name="o-frames"]:checked').value;
    var w = parseInt($('#o-maxw').value, 10), hh = parseInt($('#o-maxh').value, 10);
    S.opts.maxw = w > 0 ? w : null;
    S.opts.maxh = hh > 0 ? hh : null;
    S.opts.grey = $('#o-grey').checked;
    S.opts.overwrite = document.querySelector('input[name="o-overwrite"]:checked').value;
    S.opts.dxf = $('#o-dxf').value;
  }

  function writeOptions() {
    $('#o-quality').value = S.opts.quality;
    $('#o-quality-out').textContent = S.opts.quality;
    $('#o-lossless').checked = S.opts.lossless;
    $('#o-dpi').value = S.opts.dpi;
    document.querySelector('input[name="o-frames"][value="' + S.opts.frames + '"]').checked = true;
    $('#o-maxw').value = S.opts.maxw || '';
    $('#o-maxh').value = S.opts.maxh || '';
    $('#o-grey').checked = S.opts.grey;
    document.querySelector('input[name="o-overwrite"][value="' + S.opts.overwrite + '"]').checked = true;
    $('#o-dxf').value = S.opts.dxf;
  }

  function apiOptions() {
    return {
      quality: S.opts.quality, lossless: S.opts.lossless, dpi: S.opts.dpi, scale: null,
      max_width_px: S.opts.maxw, max_height_px: S.opts.maxh, grey: S.opts.grey,
      frames: S.opts.frames, overwrite: S.opts.overwrite, dxf_unit: S.opts.dxf
    };
  }

  // ------------------------------------------------------------------ converting
  function startConvert() {
    var rows = convertible();
    if (!rows.length || S.running) return;
    if (S.outMode === 'custom' && !(S.outDir || '').trim()) { notice('Choose a folder to save into, or save next to each file.'); return; }
    var options = apiOptions();
    var jobs = rows.map(function (f) {
      var laser = f.target.indexOf('laser:') === 0;
      return { path: f.path, target: f.target, frame: 0, options: options, engrave: laser ? (f.engrave || S.prefs.engrave || null) : null };
    });
    rows.forEach(function (f) { f.status = 'queued'; f.outputs = []; f.warnings = []; f.failure = null; });
    S.jobRows = rows;
    S.running = true;
    notice('');
    refreshAll();
    showProgress({ total: rows.length, done: 0 }, true);
    api.post('/api/convert', { jobs: jobs, out_dir: S.outMode === 'custom' ? S.outDir : null }).then(function (r) {
      S.batch = r.batch;
      pollBatch();
    }, function (e) {
      S.running = false;
      rows.forEach(function (f) { f.status = ''; });
      $('#progress').hidden = true;
      notice(e.message);
      refreshAll();
    });
  }

  function showProgress(p, running) {
    $('#progress').hidden = false;
    $('#progress-bar').max = Math.max(1, p.total);
    $('#progress-bar').value = p.done;
    $('#cancel-btn').hidden = !running;
    $('#cancel-btn').disabled = false;
    $('#open-btn').hidden = running || !S.lastBatchOutputs.length;
    if (running) $('#progress-text').textContent = 'Converting ' + Math.min(p.total, p.done + 1) + ' of ' + p.total;
  }

  function pollBatch() {
    var tick = function () {
      api.get('/api/progress?batch=' + encodeURIComponent(S.batch)).then(function (p) {
        p.items.forEach(function (it, i) {
          var f = S.jobRows[i];
          if (!f) return;
          f.status = it.status;
          f.outputs = it.outputs || [];
          f.warnings = it.warnings || [];
          f.failure = it.error;
          refreshRow(f);
        });
        if (p.finished) { finishBatch(p); return; }
        showProgress(p, true);
        S.poll = setTimeout(tick, 350);
      }, function (e) {
        S.running = false;
        notice(e.message);
        refreshAll();
      });
    };
    tick();
  }

  function finishBatch(p) {
    S.running = false;
    var counts = { done: 0, error: 0, skipped: 0 };
    var outs = [];
    p.items.forEach(function (it) {
      counts[it.status] = (counts[it.status] || 0) + 1;
      (it.outputs || []).forEach(function (o) { outs.push(o); });
    });
    S.lastBatchOutputs = outs;
    var text = counts.done + ' converted';
    if (counts.error) text += ', ' + counts.error + ' failed';
    if (counts.skipped) text += ', ' + counts.skipped + ' skipped';
    if (p.cancelled) text = 'Stopped. ' + text;
    $('#progress-text').textContent = text;
    showProgress(p, false);
    refreshAll();
  }

  function outputFolder() {
    if (S.outMode === 'custom' && S.outDir) return S.outDir;
    var tally = {}, best = '', n = 0;
    S.lastBatchOutputs.forEach(function (o) {
      var d = dirName(o);
      tally[d] = (tally[d] || 0) + 1;
      if (tally[d] > n) { n = tally[d]; best = d; }
    });
    return best;
  }

  // ------------------------------------------------------------------ engraving panel
  var E = { row: null, settings: null, timer: null, busy: false, dirty: false, open: false, showOriginal: false, look: 'result',
            wmm: null, hmm: null, cache: [], layers: [], seq: 0,
            zoom: 1, panX: 0, panY: 0, base: null, isBase: true, sharpTimer: null, bigTok: 0, drag: null };

  // Preview size asked for by default, the zoom limits and the largest preview the server makes.
  var BASE_PX = 900, ZOOM_MIN = 1, ZOOM_MAX = 8, ZOOM_STEP = 1.25, MAX_PREVIEW_PX = 4000;

  function U() { return S.units === 'mm' ? 1 : MM_PER_IN; }
  function fmtLen(mm) { return S.units === 'mm' ? (Math.round(mm * 10) / 10).toString() : (Math.round(mm / MM_PER_IN * 100) / 100).toString(); }
  function unitWord() { return S.units === 'mm' ? 'mm' : 'in'; }

  function cleanSettings(s) {
    s = clone(s);
    var lv = s.tone.levels;
    s.hatch.levels = lv;
    s.regions.levels = lv;
    s.hatch.crosshatch_levels = Math.min(s.hatch.crosshatch_levels, lv - 1);
    return s;
  }

  // Saved settings may come from an older version: lay them over the engine's
  // defaults so every style has every field.
  function withDefaults(base, saved) {
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return base;
    Object.keys(saved).forEach(function (k) {
      if (base && typeof base[k] === 'object' && base[k] !== null && !Array.isArray(base[k])) base[k] = withDefaults(base[k], saved[k]);
      else base[k] = saved[k];
    });
    return base;
  }

  // Make what the panel shows true of the settings: a list of grey steps from
  // a preset becomes "best fit", and the line finder is one of the two choices.
  function normaliseSettings(s) {
    BAND_MODES.forEach(function (m) {
      if (STEPS.indexOf(s[m].thresholds) < 0) s[m].thresholds = 'natural';
    });
    var l = s.lines;
    if (l.engine === 'auto') l.engine = S.neural.available ? 'neural' : 'classic';
    if (l.engine === 'neural' && !S.neural.available) l.engine = 'classic';
    return s;
  }

  function lenToField(mm) {
    return S.units === 'mm' ? Math.round(mm * 100) / 100 : Math.round(mm / MM_PER_IN * 1000) / 1000;
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function setOut(id, text) { $(id).textContent = text; }

  function spacingToField(mm) {
    return S.units === 'mm' ? Math.round(mm * 1000) / 1000 : Math.round(MM_PER_IN / mm * 10) / 10;
  }
  function fieldToSpacing(v) { return S.units === 'mm' ? v : MM_PER_IN / v; }

  function writeControls() {
    var s = E.settings;
    document.querySelector('input[name="e-mode"][value="' + s.mode + '"]').checked = true;
    // The grey controls show the chosen style's own values.
    var band = BAND_MODES.indexOf(s.mode) >= 0 ? s[s.mode] : s.tone;
    var active = document.activeElement;
    $('#e-levels').value = s.tone.levels;
    setOut('#e-levels-out', s.tone.levels);
    $('#e-steps-' + band.thresholds).checked = true;
    $('#e-stack').checked = band.stacking === 'cumulative';
    $('#e-sharp').checked = band.smoothing === 'edge';
    $('#e-outline-regions').checked = !!band.outline;
    $('#e-letters').checked = !!s.tone.keep_letters_empty;
    if (active !== $('#e-minfeat')) $('#e-minfeat').value = lenToField(band.min_feature_mm);
    $('#e-minfeat').max = lenToField(5);
    if (active !== $('#e-region')) $('#e-region').value = lenToField(s.regions.region_mm);
    $('#e-region').min = lenToField(0.2); $('#e-region').max = lenToField(50);
    var mg = Math.round(s.regions.merge * 100);
    $('#e-merge').value = mg; setOut('#e-merge-out', mg);
    $('#e-engine-' + s.lines.engine).checked = true;
    $('#e-engine-neural').disabled = !S.neural.available;
    $('#e-neural-reason').hidden = S.neural.available;
    $('#e-neural-reason').textContent = S.neural.available ? '' : (S.neural.reason || 'The neural line finder is not available.');
    var ld = Math.round(s.lines.detail * 100);
    $('#e-ldetail').value = ld; setOut('#e-ldetail-out', ld);
    $('#e-two').checked = !!s.lines.two_layers;
    var sh = Math.round(s.lines.shadows * 100);
    $('#e-shadows').value = sh; setOut('#e-shadows-out', sh === 0 ? 'Off' : sh);
    $('#e-centre').checked = !!s.outline.centerline;
    var cl = s.clean;
    var subjectOk = !!S.subject.available;
    $('#e-subject').checked = subjectOk && !!cl.subject_only;
    $('#e-subject').disabled = !subjectOk;
    $('#e-subject-reason').hidden = subjectOk;
    $('#e-subject-reason').textContent = subjectOk ? '' : (S.subject.reason || 'The subject finder is not available, so the whole picture is traced.');
    var cd = Math.round(cl.detail * 100);
    $('#e-cdetail').value = cd; setOut('#e-cdetail-out', cd === 0 ? 'None' : cd);
    $('#e-coutline').checked = !!cl.outline;
    $('#e-features').checked = !!cl.features;
    $('#e-fillfeat').checked = !!cl.fill_features;
    $('#e-fillfeat').disabled = !cl.features;
    $('#e-merge-doubles').checked = cl.merge_doubles_mm > 0;
    $('#e-straighten').checked = cl.straighten_mm > 0;
    var scale = DETAIL_SCALE[s.mode];
    var d = scale ? Math.max(0, Math.min(100, Math.round((1 - s[s.mode].smooth_mm / scale) * 100))) : 0;
    $('#e-detail').value = d; setOut('#e-detail-out', d);
    var lc = Math.round(s.prep.local_contrast * 100);
    $('#e-localc').value = lc; setOut('#e-localc-out', lc);
    var b = Math.round(s.prep.brightness * 100), c = Math.round(s.prep.contrast * 100);
    $('#e-bright').value = b; setOut('#e-bright-out', b);
    $('#e-contrast').value = c; setOut('#e-contrast-out', c);
    $('#e-invert').checked = !!s.prep.invert;
    var inch = S.units !== 'mm';
    $('#e-sp-dark-label').textContent = inch ? 'Lines per inch in darkest areas' : 'Line spacing in darkest areas';
    $('#e-sp-light-label').textContent = inch ? 'Lines per inch in lightest areas' : 'Line spacing in lightest areas';
    document.querySelectorAll('.sp-unit').forEach(function (el) { el.textContent = inch ? 'lines per inch' : 'mm'; });
    $('#e-sp-dark').value = spacingToField(s.hatch.spacing_dark_mm);
    $('#e-sp-light').value = spacingToField(s.hatch.spacing_light_mm);
    $('#e-angle').value = s.hatch.angle_deg;
    $('#e-cross').value = s.hatch.crosshatch_levels;
    $('#e-cross').max = s.tone.levels - 1;
    var f = s.export.formats;
    $('#e-fmt-svg').checked = f.indexOf('svg') >= 0;
    $('#e-fmt-dxf').checked = f.indexOf('dxf') >= 0;
    $('#e-fmt-pdf').checked = f.indexOf('pdf') >= 0;
    $('#e-split').checked = !!s.export.split_layers;
    $('#e-preview-png').checked = !!s.export.preview_png;
    document.querySelectorAll('.unit-label').forEach(function (el) { el.textContent = unitWord(); });
    showGroups();
    writeSize();
  }

  function showGroups() {
    var m = E.settings.mode;
    $('#grp-clean').hidden = m !== 'clean';
    $('#row-localc').hidden = m === 'clean';
    $('#grp-bands').hidden = BAND_MODES.indexOf(m) < 0;
    $('#row-letters').hidden = !(m === 'tone' && E.logo);
    $('#grp-hatch').hidden = m !== 'hatch';
    $('#grp-regions').hidden = m !== 'regions';
    $('#grp-lines').hidden = m !== 'lines';
    $('#grp-outline').hidden = m !== 'outline';
    // Lines have their own Detail slider; the picture's smoothing one does not apply.
    $('#row-detail').hidden = !DETAIL_SCALE[m];
    // Sketch is one picture: no style controls, no file-format choices, no layers.
    var sk = m === 'sketch';
    if (sk) ['#grp-clean', '#grp-bands', '#grp-hatch', '#grp-regions', '#grp-lines', '#grp-outline', '#row-localc'].forEach(function (id) { $(id).hidden = true; });
    $('#grp-files').hidden = sk;
    // no layers to list: the layers panel goes and the preview takes its room
    $('#eng-layers').hidden = sk;
    $('.eng-body').classList.toggle('no-layers', sk);
    $('#e-look').hidden = sk;
  }

  function writeSize() {
    var w = E.settings.prep.width_mm, hh = E.settings.prep.height_mm;
    var active = document.activeElement;
    if (E.wmm && E.hmm) {
      if (active !== $('#e-width')) $('#e-width').value = fmtLen(E.wmm);
      if (active !== $('#e-height')) $('#e-height').value = fmtLen(E.hmm);
    } else {
      if (w && active !== $('#e-width')) $('#e-width').value = fmtLen(w);
      if (hh && active !== $('#e-height')) $('#e-height').value = fmtLen(hh);
    }
  }

  function readControls(source) {
    var s = E.settings;
    var mode = document.querySelector('input[name="e-mode"]:checked').value;
    var modeChanged = mode !== s.mode;
    // What the grey controls show belongs to the style that was showing them.
    var shown = s.mode;
    s.mode = mode;
    var lv = parseInt($('#e-levels').value, 10);
    s.tone.levels = lv; s.hatch.levels = lv; s.regions.levels = lv;
    setOut('#e-levels-out', lv);
    var stk = $('#e-stack').checked ? 'cumulative' : 'separate';
    BAND_MODES.forEach(function (m) { s[m].stacking = stk; });
    if (BAND_MODES.indexOf(shown) >= 0) {
      var band = s[shown];
      var steps = document.querySelector('input[name="e-steps"]:checked');
      if (steps) band.thresholds = steps.value;
      band.smoothing = $('#e-sharp').checked ? 'edge' : 'blur';
      band.outline = $('#e-outline-regions').checked;
      if (shown === 'tone') s.tone.keep_letters_empty = $('#e-letters').checked;
      if (source === 'e-minfeat') {
        var mf = parseFloat($('#e-minfeat').value);
        if (mf >= 0) band.min_feature_mm = clamp(Math.round(mf * U() * 1000) / 1000, 0, 5);
      }
    }
    if (source === 'e-region') {
      var rg = parseFloat($('#e-region').value);
      if (rg > 0) s.regions.region_mm = clamp(Math.round(rg * U() * 1000) / 1000, 0.2, 50);
    }
    s.regions.merge = parseInt($('#e-merge').value, 10) / 100;
    setOut('#e-merge-out', $('#e-merge').value);
    var eng = document.querySelector('input[name="e-engine"]:checked');
    if (eng) s.lines.engine = eng.value;
    s.lines.detail = parseInt($('#e-ldetail').value, 10) / 100;
    setOut('#e-ldetail-out', $('#e-ldetail').value);
    s.lines.two_layers = $('#e-two').checked;
    s.lines.shadows = parseInt($('#e-shadows').value, 10) / 100;
    setOut('#e-shadows-out', s.lines.shadows === 0 ? 'Off' : $('#e-shadows').value);
    if (mode !== 'clean') s.prep.local_contrast = parseInt($('#e-localc').value, 10) / 100;
    setOut('#e-localc-out', $('#e-localc').value);
    s.outline.centerline = $('#e-centre').checked;
    var cl = s.clean, dc = (S.engDefaults || {}).clean || {};
    if (!$('#e-subject').disabled) cl.subject_only = $('#e-subject').checked;
    cl.detail = parseInt($('#e-cdetail').value, 10) / 100;
    setOut('#e-cdetail-out', cl.detail === 0 ? 'None' : $('#e-cdetail').value);
    cl.outline = $('#e-coutline').checked;
    cl.features = $('#e-features').checked;
    cl.fill_features = $('#e-fillfeat').checked;
    $('#e-fillfeat').disabled = !cl.features;
    // On means the engine's own distance (or one a saved preset chose); off means 0.
    cl.merge_doubles_mm = $('#e-merge-doubles').checked ? (cl.merge_doubles_mm > 0 ? cl.merge_doubles_mm : dc.merge_doubles_mm) : 0;
    cl.straighten_mm = $('#e-straighten').checked ? (cl.straighten_mm > 0 ? cl.straighten_mm : dc.straighten_mm) : 0;
    if (source === 'e-detail' && DETAIL_SCALE[mode]) {
      var d = parseInt($('#e-detail').value, 10);
      s[mode].smooth_mm = Math.round(DETAIL_SCALE[mode] * (1 - d / 100) * 1000) / 1000;
    }
    setOut('#e-detail-out', $('#e-detail').value);
    s.prep.brightness = parseInt($('#e-bright').value, 10) / 100;
    s.prep.contrast = parseInt($('#e-contrast').value, 10) / 100;
    setOut('#e-bright-out', $('#e-bright').value);
    setOut('#e-contrast-out', $('#e-contrast').value);
    s.prep.invert = $('#e-invert').checked;

    if (source === 'e-sp-dark' || source === 'e-sp-light') {
      var dv = parseFloat($('#e-sp-dark').value), lv2 = parseFloat($('#e-sp-light').value);
      if (dv > 0 && lv2 > 0) {
        var dm = fieldToSpacing(dv), lm = fieldToSpacing(lv2);
        if (dm > lm) { if (source === 'e-sp-dark') lm = dm; else dm = lm; }
        s.hatch.spacing_dark_mm = Math.round(dm * 1000) / 1000;
        s.hatch.spacing_light_mm = Math.round(lm * 1000) / 1000;
        $('#e-sp-dark').value = spacingToField(s.hatch.spacing_dark_mm);
        $('#e-sp-light').value = spacingToField(s.hatch.spacing_light_mm);
      }
    }
    var ang = parseFloat($('#e-angle').value);
    if (!isNaN(ang)) s.hatch.angle_deg = ang;
    var cr = parseInt($('#e-cross').value, 10);
    if (!isNaN(cr)) s.hatch.crosshatch_levels = Math.max(0, Math.min(cr, lv - 1));
    s.hatch.crosshatch_levels = Math.min(s.hatch.crosshatch_levels, lv - 1);
    $('#e-cross').max = lv - 1;

    var fmts = [];
    ['svg', 'dxf', 'pdf'].forEach(function (k) { if ($('#e-fmt-' + k).checked) fmts.push(k); });
    if (!fmts.length) {
      var back = source && source.indexOf('e-fmt-') === 0 ? source.slice(6) : 'svg';
      $('#e-fmt-' + back).checked = true;
      fmts = [back];
    }
    s.export.formats = fmts;
    s.export.split_layers = $('#e-split').checked;
    s.export.preview_png = $('#e-preview-png').checked;

    if (source === 'e-width' || source === 'e-height') {
      var v = parseFloat($('#' + source).value);
      if (v > 0) {
        var mm = v * U();
        var ratio = E.wmm && E.hmm ? E.wmm / E.hmm : null;
        if (source === 'e-width') {
          s.prep.width_mm = mm; s.prep.height_mm = null;
          if (ratio) { E.wmm = mm; E.hmm = mm / ratio; }
        } else {
          s.prep.height_mm = mm; s.prep.width_mm = null;
          if (ratio) { E.hmm = mm; E.wmm = mm * ratio; }
        }
        writeSize();
      }
    }
    if (modeChanged) { writeControls(); }
    showGroups();
    // Detail for a mode comes from that mode's own smoothing.
  }

  function setStatus(text) { setOut('#e-status', text); $('#e-stage').classList.toggle('busy', !!text); }

  function schedulePreview(delay) {
    if (!E.open) return;
    E.bigTok++;
    clearTimeout(E.sharpTimer);
    clearTimeout(E.timer);
    setStatus('Updating');
    E.timer = setTimeout(runPreview, delay === undefined ? 300 : delay);
  }

  function cacheKey(view) { return JSON.stringify([E.row.path, cleanSettings(E.settings), view]); }

  // ---- zoom and pan of the preview
  function stagePad() {
    var cs = getComputedStyle($('#e-stage'));
    return { x: (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0),
             y: (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0) };
  }

  // The size, at 100%, of the picture on show: the first preview's pixels, shrunk to fit the stage.
  function layoutImage() {
    var img = $('#e-img'), st = $('#e-stage');
    if (!E.base || img.hidden || !st.clientWidth) return;
    var pad = stagePad();
    var bw = Math.max(1, st.clientWidth - pad.x), bh = Math.max(1, st.clientHeight - pad.y);
    var fit = Math.min(1, bw / E.base.w, bh / E.base.h);
    img.style.width = (E.base.w * fit) + 'px';
    img.style.height = (E.base.h * fit) + 'px';
  }

  function clampPan() {
    var img = $('#e-img'), st = $('#e-stage');
    var mx = Math.max(0, (img.offsetWidth * E.zoom - st.clientWidth) / 2);
    var my = Math.max(0, (img.offsetHeight * E.zoom - st.clientHeight) / 2);
    E.panX = clamp(E.panX, -mx, mx);
    E.panY = clamp(E.panY, -my, my);
  }

  function applyView() {
    var img = $('#e-img'), st = $('#e-stage');
    if (E.zoom <= ZOOM_MIN + 1e-6) { E.zoom = ZOOM_MIN; E.panX = 0; E.panY = 0; }
    clampPan();
    img.style.transform = E.zoom === 1 && !E.panX && !E.panY ? '' : 'translate(' + E.panX + 'px, ' + E.panY + 'px) scale(' + E.zoom + ')';
    setOut('#e-zoom-fit', Math.round(E.zoom * 100) + '%');
    $('#e-zoom-out').disabled = E.zoom <= ZOOM_MIN;
    $('#e-zoom-in').disabled = E.zoom >= ZOOM_MAX - 1e-6;
    st.classList.toggle('zoomed', E.zoom > ZOOM_MIN);
    st.classList.toggle('dragging', !!E.drag);
  }

  // Zoom to z, keeping the point at (cx, cy), measured from the stage's centre, where it is.
  function zoomTo(z, cx, cy) {
    if (!E.open) return;
    z = clamp(z, ZOOM_MIN, ZOOM_MAX);
    var k = z / E.zoom;
    E.panX = cx - (cx - E.panX) * k;
    E.panY = cy - (cy - E.panY) * k;
    E.zoom = z;
    applyView();
    scheduleSharp();
  }

  function resetView() {
    E.zoom = ZOOM_MIN; E.panX = 0; E.panY = 0; E.drag = null;
    applyView();
    scheduleSharp();
  }

  function stagePoint(ev) {
    var st = $('#e-stage'), r = st.getBoundingClientRect();
    return { x: ev.clientX - r.left - st.clientLeft - st.clientWidth / 2,
             y: ev.clientY - r.top - st.clientTop - st.clientHeight / 2 };
  }

  // The preview size the current zoom needs, in pixels along the longer side.
  function neededPx() {
    var st = $('#e-stage');
    var want = Math.max(st.clientWidth, st.clientHeight) * E.zoom * (window.devicePixelRatio || 1);
    return Math.min(MAX_PREVIEW_PX, Math.ceil(want / 100) * 100);
  }

  // The size to ask the server for when the settings change.
  function previewPx() { return E.zoom > ZOOM_MIN ? Math.max(BASE_PX, neededPx()) : BASE_PX; }

  function currentView() { return E.showOriginal ? 'original' : (E.settings.mode === 'sketch' ? 'result' : E.look); }

  function scheduleSharp() {
    clearTimeout(E.sharpTimer);
    if (!E.open) return;
    E.sharpTimer = setTimeout(sharpen, 350);
  }

  // Once the zoom is still: if the picture on show has fewer pixels than the stage
  // is showing, ask for a larger one and swap it in. One request at a time.
  function sharpen() {
    if (!E.open || E.busy || !E.base) return;
    var img = $('#e-img');
    if (img.hidden || !img.naturalWidth) return;
    var view = currentView(), key = cacheKey(view), entry = null;
    for (var i = 0; i < E.cache.length; i++) if (E.cache[i].key === key) entry = E.cache[i];
    if (!entry) return;
    var need = neededPx();
    var showing = Math.max(img.offsetWidth, img.offsetHeight) * E.zoom * (window.devicePixelRatio || 1);
    if (entry.asked >= need || Math.max(img.naturalWidth, img.naturalHeight) >= showing) return;
    var tok = ++E.bigTok, seq = E.seq;
    api.post('/api/engrave/preview', { path: E.row.path, frame: 0, settings: cleanSettings(E.settings), view: view, max_px: need }).then(function (r) {
      if (tok !== E.bigTok || seq !== E.seq || !E.open || cacheKey(view) !== key) return;
      entry.r = r; entry.asked = need;
      var pre = new Image();
      var swap = function () {
        if (tok !== E.bigTok || seq !== E.seq || !E.open || cacheKey(currentView()) !== key) return;
        applyPreview(r, view, need);
      };
      pre.src = r.image;
      if (pre.decode) pre.decode().then(swap, swap); else swap();
    }, function () { /* the picture on show stays; nothing to report */ });
  }

  function applyPreview(r, view, asked) {
    var img = $('#e-img');
    E.isBase = !asked || asked <= BASE_PX;
    img.src = r.image;
    img.hidden = false;
    $('#e-empty').hidden = true;
    $('#e-error').textContent = '';
    E.wmm = r.width_mm; E.hmm = r.height_mm;
    setOut('#e-size', fmtLen(r.width_mm) + ' x ' + fmtLen(r.height_mm) + ' ' + unitWord());
    writeSize();
    if (view !== 'original') { renderLayers(r.layers || []); E.logo = !!r.logo; showGroups(); }
    showEngineNote(r, view);
    if (E.zoom > ZOOM_MIN) scheduleSharp();
  }

  // Under the preview: which line finder drew it, or why it fell back.
  function showEngineNote(r, view) {
    var text = '';
    if (view !== 'original' && (E.settings.mode === 'clean' || E.settings.mode === 'sketch')) {
      text = (r.notes || []).join(' ');
    } else if (view !== 'original' && E.settings.mode === 'lines') {
      if (r.engine_note) text = r.engine_note;
      else if (r.engine === 'neural') {
        if (r.device) S.neural.device = r.device;
        text = 'Drawn with the neural line finder' + (r.device ? ' on the ' + r.device : '');
      }
    }
    var el = $('#e-engine-note');
    el.textContent = text;
    el.hidden = !text;
  }

  function renderLayers(layers) {
    var ol = $('#e-layers');
    ol.textContent = '';
    layers.forEach(function (l) {
      var li = h('li', null,
        h('span', { class: 'chip', style: 'background:' + l.color, 'aria-hidden': 'true' }),
        h('span', { text: l.name.replace(/\s*-\s*\d+% dark$/, '') }),
        h('span', { class: 'pct', text: l.dark === null || l.dark === undefined ? '' : l.dark + '% dark' }));
      ol.appendChild(li);
    });
    setOut('#e-layers-note', layers.length ? plural(layers.length, 'layer') + (E.settings.mode === 'clean' ? '' : ', lightest first') : 'No layers for this picture with these settings.');
  }

  function runPreview() {
    if (!E.open) return;
    if (E.busy) { E.dirty = true; return; }
    var view = currentView();
    var key = cacheKey(view);
    for (var i = 0; i < E.cache.length; i++) {
      if (E.cache[i].key === key) { applyPreview(E.cache[i].r, view, E.cache[i].asked); setStatus(''); return; }
    }
    E.busy = true; E.dirty = false;
    var seq = E.seq, px = previewPx();
    api.post('/api/engrave/preview', { path: E.row.path, frame: 0, settings: cleanSettings(E.settings), view: view, max_px: px }).then(function (r) {
      // A slow line drawing may finish after the panel was closed and opened for another picture.
      if (seq !== E.seq) return;
      E.cache.push({ key: key, r: r, asked: px });
      if (E.cache.length > 8) E.cache.shift();
      if (E.open) applyPreview(r, view, px);
    }, function (e) {
      if (seq === E.seq) $('#e-error').textContent = e.message;
    }).then(function () {
      E.busy = false;
      if (E.dirty && E.open) runPreview(); else setStatus('');
    });
  }

  function openEngrave(f) {
    E.row = f;
    var s = withDefaults(clone(S.engDefaults), clone(f.engrave || S.prefs.engrave || {}));
    s.mode = modeOf(f.target) || 'sketch';
    E.settings = normaliseSettings(cleanSettings(s));
    E.seq++;
    E.open = true; E.showOriginal = false; E.look = 'result'; E.wmm = null; E.hmm = null; E.cache = []; E.logo = false;
    // A different picture starts at 100%.
    clearTimeout(E.sharpTimer); E.bigTok++;
    E.base = null; E.drag = null; E.zoom = ZOOM_MIN; E.panX = 0; E.panY = 0;
    $('#e-img').style.width = ''; $('#e-img').style.height = '';
    applyView();
    $('#e-toggle').textContent = 'Show original';
    $('#e-toggle').setAttribute('aria-pressed', 'false');
    document.querySelector('input[name="e-look"][value="result"]').checked = true;
    $('#e-look').disabled = false;
    $('#e-img').hidden = true;
    $('#e-empty').hidden = false;
    $('#e-error').textContent = '';
    $('#e-size').textContent = '';
    $('#e-engine-note').hidden = true;
    $('#e-layers').textContent = '';
    $('#e-layers-note').textContent = '';
    $('#engrave-file').textContent = f.name;
    writeControls();
    document.body.classList.add('engraving');
    $('#engrave-dlg').showModal();
    schedulePreview(0);
  }

  function finishEngrave() {
    if (!E.open) return;
    E.open = false;
    clearTimeout(E.timer);
    document.body.classList.remove('engraving');
    var f = E.row;
    var s = cleanSettings(E.settings);
    f.engrave = s;
    f.target = 'laser:' + s.mode;
    if (f.sel) f.sel.value = f.target;
    refreshRow(f);
    savePrefs({ engrave: s });
  }

  function useForAll() {
    var base = cleanSettings(E.settings);
    var n = 0;
    S.files.forEach(function (g) {
      if (g.error || g.target.indexOf('laser:') !== 0) return;
      var c = clone(base);
      c.mode = modeOf(g.target);
      g.engrave = c;
      n++;
    });
    notice('These settings now apply to ' + plural(n, 'picture') + '.');
  }

  // ------------------------------------------------------------------ settings and wiring
  function applyUnits(units) {
    S.units = units;
    document.querySelector('input[name="units"][value="' + units + '"]').checked = true;
  }

  function redescribe() {
    var paths = S.files.filter(function (f) { return !f.error; }).map(function (f) { return f.path; });
    if (!paths.length) return Promise.resolve();
    return api.post('/api/describe', { paths: paths, recursive: false }).then(function (r) {
      var by = {};
      (r.files || []).forEach(function (d) { by[d.path.toLowerCase()] = d; });
      S.files.forEach(function (f) {
        var d = by[f.path.toLowerCase()];
        if (d && !d.error) { f.detail = d.detail; if (f.el) f.el.querySelector('.detail').textContent = d.detail; }
      });
    }, function () {});
  }

  function wireZoom() {
    var st = $('#e-stage'), img = $('#e-img');
    img.addEventListener('load', function () {
      if (E.isBase || !E.base) E.base = { w: img.naturalWidth, h: img.naturalHeight };
      layoutImage();
      applyView();
    });
    // The preview area changes size when the window does, and also when the
    // layers panel comes or goes with the style, so watch the area itself.
    var relayout = function () {
      if (!E.open) return;
      layoutImage(); applyView(); scheduleSharp();
    };
    if (window.ResizeObserver) new ResizeObserver(relayout).observe(st);
    else window.addEventListener('resize', relayout);
    $('#e-zoom-in').addEventListener('click', function () { zoomTo(E.zoom * ZOOM_STEP, 0, 0); });
    $('#e-zoom-out').addEventListener('click', function () { zoomTo(E.zoom / ZOOM_STEP, 0, 0); });
    $('#e-zoom-fit').addEventListener('click', resetView);

    st.addEventListener('wheel', function (ev) {
      if (img.hidden) return;
      ev.preventDefault();
      var dy = ev.deltaMode === 1 ? ev.deltaY * 33 : ev.deltaY;
      var p = stagePoint(ev);
      zoomTo(E.zoom * Math.pow(ZOOM_STEP, -clamp(dy, -120, 120) / 100), p.x, p.y);
    }, { passive: false });

    st.addEventListener('pointerdown', function (ev) {
      if (ev.button !== 0 || E.zoom <= ZOOM_MIN || img.hidden) return;
      E.drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, px: E.panX, py: E.panY };
      try { st.setPointerCapture(ev.pointerId); } catch (e) { /* the drag still works inside the stage */ }
      applyView();
      ev.preventDefault();
      st.focus({ preventScroll: true });
    });
    st.addEventListener('pointermove', function (ev) {
      if (!E.drag || ev.pointerId !== E.drag.id) return;
      E.panX = E.drag.px + (ev.clientX - E.drag.x);
      E.panY = E.drag.py + (ev.clientY - E.drag.y);
      applyView();
    });
    var endDrag = function (ev) {
      if (!E.drag || ev.pointerId !== E.drag.id) return;
      E.drag = null;
      applyView();
    };
    st.addEventListener('pointerup', endDrag);
    st.addEventListener('pointercancel', endDrag);
    st.addEventListener('lostpointercapture', endDrag);
    st.addEventListener('dblclick', function () { resetView(); });

    st.addEventListener('keydown', function (ev) {
      if (ev.ctrlKey || ev.metaKey || ev.altKey || img.hidden) return;
      var k = ev.key, step = 40, handled = true;
      if (k === '+' || k === '=') zoomTo(E.zoom * ZOOM_STEP, 0, 0);
      else if (k === '-' || k === '_') zoomTo(E.zoom / ZOOM_STEP, 0, 0);
      else if (k === '0') resetView();
      else if (E.zoom > ZOOM_MIN && k === 'ArrowLeft') E.panX += step;
      else if (E.zoom > ZOOM_MIN && k === 'ArrowRight') E.panX -= step;
      else if (E.zoom > ZOOM_MIN && k === 'ArrowUp') E.panY += step;
      else if (E.zoom > ZOOM_MIN && k === 'ArrowDown') E.panY -= step;
      else handled = false;
      if (!handled) return;
      ev.preventDefault();
      applyView();
    });
  }

  function wire() {
    $('#settings-btn').addEventListener('click', function () { $('#settings-dlg').showModal(); });
    document.querySelectorAll('input[name="units"]').forEach(function (r) {
      r.addEventListener('change', function () {
        if (!r.checked) return;
        applyUnits(r.value);
        savePrefs({ units: r.value }).then(redescribe);
      });
    });
    $('#options-btn').addEventListener('click', function () { writeOptions(); $('#options-dlg').showModal(); });
    $('#options-dlg').addEventListener('input', function () { readOptions(); });
    $('#options-dlg').addEventListener('change', function () {
      readOptions();
      if (S.prefs.overwrite !== S.opts.overwrite) savePrefs({ overwrite: S.opts.overwrite });
    });

    $('#add-files').addEventListener('click', function () {
      api.post('/api/pick', { kind: 'files' }).then(function (r) { return addPaths(r.paths || []); }, function (e) { notice(e.message); });
    });
    $('#add-folder').addEventListener('click', function () {
      api.post('/api/pick', { kind: 'folder' }).then(function (r) { return addPaths(r.paths || []); }, function (e) { notice(e.message); });
    });
    $('#path-form').addEventListener('submit', function (ev) {
      ev.preventDefault();
      var text = $('#path-input').value.trim().replace(/^"(.*)"$/, '$1');
      if (!text) { notice('Paste the path of a file or folder first.'); return; }
      $('#path-input').value = '';
      addPaths([text]);
    });

    $('#all-target').addEventListener('change', function () {
      var t = this.value;
      if (!t) return;
      this.dataset.last = t;
      S.files.forEach(function (f) {
        if (!f.error && f.targets.indexOf(t) >= 0) { f.target = t; f.sel.value = t; refreshRow(f); }
      });
      this.value = '';
      this.blur();
    });

    $('#save-to').addEventListener('change', function () {
      var mode = this.value;
      if (mode === 'custom' && S.native) {
        pickFolder().then(function (ok) {
          setOutMode(ok || S.outDir ? 'custom' : 'same');
          persistOut();
        });
        return;
      }
      setOutMode(mode);
      persistOut();
    });
    $('#choose-folder').addEventListener('click', function () {
      pickFolder().then(function () { setOutMode('custom'); persistOut(); });
    });
    $('#folder-input').addEventListener('change', function () { S.outDir = this.value.trim(); persistOut(); });
    $('#folder-input').addEventListener('input', function () { S.outDir = this.value.trim(); });

    $('#convert-btn').addEventListener('click', startConvert);
    $('#cancel-btn').addEventListener('click', function () {
      this.disabled = true;
      api.post('/api/cancel', { batch: S.batch }).catch(function () {});
      $('#progress-text').textContent = 'Stopping after the current file';
    });
    $('#open-btn').addEventListener('click', function () {
      var dir = outputFolder();
      if (!dir) return;
      if (!S.native) { notice('Your files were saved in ' + dir); }
      api.post('/api/open', { path: dir }).catch(function (e) { notice(e.message); });
    });

    // drag and drop
    var drop = $('#drop');
    ['dragenter', 'dragover'].forEach(function (n) {
      window.addEventListener(n, function (ev) { ev.preventDefault(); drop.classList.add('over'); });
    });
    window.addEventListener('dragleave', function (ev) { if (!ev.relatedTarget) drop.classList.remove('over'); });
    window.addEventListener('drop', function (ev) {
      ev.preventDefault();
      drop.classList.remove('over');
      if (!S.native) notice('Dropping files only works in the app window. Paste the path of the file or folder instead.');
    });

    // engraving panel
    var panel = $('#eng-settings');
    var onChange = function (ev) {
      var id = ev.target.id || '';
      readControls(id);
      E.cache = E.cache.length > 16 ? [] : E.cache;
      schedulePreview(300);
    };
    panel.addEventListener('input', onChange);
    panel.addEventListener('change', function (ev) {
      if (ev.target.type === 'radio' || ev.target.type === 'checkbox') { /* input already fired */ }
    });
    $('#e-toggle').addEventListener('click', function () {
      E.showOriginal = !E.showOriginal;
      this.textContent = E.showOriginal ? 'Show result' : 'Show original';
      this.setAttribute('aria-pressed', E.showOriginal ? 'true' : 'false');
      document.querySelectorAll('input[name="e-look"]').forEach(function (r) { r.disabled = E.showOriginal; });
      schedulePreview(0);
    });
    document.querySelectorAll('input[name="e-look"]').forEach(function (r) {
      r.addEventListener('change', function () { if (r.checked) { E.look = r.value; schedulePreview(0); } });
    });
    wireZoom();
    $('#e-done').addEventListener('click', function () { $('#engrave-dlg').close(); });
    $('#e-all').addEventListener('click', useForAll);
    $('#engrave-dlg').addEventListener('close', finishEngrave);
  }

  function init() {
    wire();
    return api.get('/api/state').then(function (st) {
      S.native = !!st.native;
      S.prefs = st.prefs || {};
      S.engDefaults = st.engrave_defaults;
      S.neural = st.neural || S.neural;
      S.subject = st.subject || S.subject;
      applyUnits(S.prefs.units === 'mm' ? 'mm' : 'in');
      S.opts.overwrite = S.prefs.overwrite || 'rename';
      writeOptions();
      $('#native-add').hidden = !S.native;
      $('#path-form').hidden = S.native;
      if (S.prefs.out_dir) { S.outDir = S.prefs.out_dir; setOutMode('custom'); } else { setOutMode('same'); }
      refreshAll();
    }, function (e) { notice(e.message); });
  }

  window.uc = {
    addPaths: addPaths,
    state: S,
    ready: null
  };
  window.uc.ready = init();
})();
