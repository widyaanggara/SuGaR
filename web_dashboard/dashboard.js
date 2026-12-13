let activeFilter = 'ALL';
let cachedStatus = {};
let totalModels = 18;
let lastJobId = '';
let selectedLogId = null;
let selectedLogRequest = 0;
let selectedLogLoading = false;
let heldLogElement = null;
let liveLogLines = [];
document.addEventListener('pointerup', () => { heldLogElement = null; });
document.addEventListener('pointercancel', () => { heldLogElement = null; });

function logSelectionActive(element) {
  if (heldLogElement === element.id) return true;
  const selection = window.getSelection?.();
  if (!selection || selection.isCollapsed) return false;
  for (let i = 0; i < selection.rangeCount; i++) {
    if (selection.getRangeAt(i).intersectsNode(element)) return true;
  }
  return false;
}
let lastQueueSignature = null;
let lastGridSignature = null;
let cachedMetrics = [];
let metricExperiment = 'baseline';
// Methods shown in the results summary and table; any combination, remembered per browser.
const METRIC_METHOD_ORDER = ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'];
let selectedMetricMethods = new Set(METRIC_METHOD_ORDER);
try {
  const saved = JSON.parse(window.localStorage?.getItem('metric-methods-v1') || 'null');
  if (Array.isArray(saved)) selectedMetricMethods = new Set(saved.filter(method => METRIC_METHOD_ORDER.includes(method)));
} catch (_) { /* Blocked storage: show every method. */ }
const metricMethods = {baseline: ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'], scaffold_anchor: ['3DGS_scaffold_anchor', 'SuGaR_scaffold_anchor', '2DGS_scaffold_anchor', 'RaDe-GS_scaffold_anchor']};
let editingModel = null;
let modelNameSaving = false;
let deletingModel = null;
let modelDeleting = false;
function openDeleteModel(cls, mdl) {
  if (isFilePreview || modelDeleting || !cachedStatus[cls]?.[mdl]) return;
  deletingModel = {class_name: cls, model_id: mdl};
  $('deleteModelTarget').textContent = `${modelName(cls, mdl)} — ${cls}/${mdl}`;
  $('deleteModelError').textContent = '';
  $('deleteModelScope').value = '';
  updateDeleteModelScope();
  $('deleteModelDialog').showModal();
  $('deleteModelCancel').focus();
}

function closeDeleteModel() {
  if (modelDeleting) return;
  $('deleteModelDialog').close();
  deletingModel = null;
}

function updateDeleteModelScope() {
  const scope = $('deleteModelScope').value;
  const labels = {sugar: 'SuGaR', '2dgs': '2DGS', radegs: 'RaDe-GS'};
  $('deleteModelDescription').textContent = scope === 'all'
    ? 'Menghapus seluruh foto/video input, COLMAP, LiDAR, hasil semua metode dan ablasi, evaluasi, log, antrean, nama serta pengaturan patung ini. Slot kembali kosong.'
    : scope === 'results' ? 'Menghapus seluruh hasil 3DGS, SuGaR, 2DGS dan RaDe-GS pada patung ini, termasuk ablasi, checkpoint, mesh, evaluasi, log dan pekerjaan terkait. Foto/video, COLMAP, LiDAR, batas patung, nama, pengaturan dan anchor Scaffold tetap tersimpan. Untuk training ulang, pilih mulai dari hasil COLMAP.'
    : labels[scope] ? `Menghapus hasil ${labels[scope]} baseline dan ablasi, beserta evaluasi, log dan pekerjaan metode tersebut. Antrean pipeline lengkap yang menunggu untuk patung ini juga dibatalkan. Foto, COLMAP, LiDAR, nama dan hasil metode lain tetap tersimpan.`
    : 'Pilih jenis penghapusan di atas.';
  $('deleteModelSubmit').disabled = modelDeleting || !scope;
}

async function deleteModel() {
  if (!deletingModel || modelDeleting) return;
  const scope = $('deleteModelScope').value;
  if (!['all', 'results', 'sugar', '2dgs', 'radegs'].includes(scope)) {
    $('deleteModelError').textContent = 'Pilih jenis penghapusan terlebih dahulu.';
    return;
  }
  const target = deletingModel;
  const confirmation = `${target.class_name}/${target.model_id}`;
  modelDeleting = true;
  for (const id of ['deleteModelSubmit', 'deleteModelCancel', 'deleteModelScope']) $(id).disabled = true;
  $('deleteModelError').textContent = 'Menghapus data, tunggu hingga selesai...';
  try {
    const result = await api('/api/model/delete', {...target, confirmation, scope});
    geometryInputs.clear();
    selectedLogId = null;
    selectedLogRequest++;
    $('deleteModelDialog').close();
    deletingModel = null;
    showToast(result.message);
    await refreshAll();
  } catch (error) {
    $('deleteModelError').textContent = error.message;
  } finally {
    modelDeleting = false;
    for (const id of ['deleteModelSubmit', 'deleteModelCancel', 'deleteModelScope']) $(id).disabled = false;
  }
}
let queueSelection = null;
let selectedQueueAction = 'full_pipeline';
let queueSubmitting = false;
let calibrationSaving = false;
const geometryInputs = new Map();
const queueActions = ['full_pipeline', 'colmap', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate', 'extract_frames'];

const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmtN = value => Number.isFinite(parseFloat(value)) ? parseFloat(value).toFixed(4) : '-';
const fmtSec = seconds => [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, Math.floor(seconds) % 60].map(n => String(n).padStart(2, '0')).join(':');
const actionLabel = action => ({full_pipeline: 'Pipeline lengkap', colmap: 'Rekonstruksi COLMAP',
  '2dgs': '2DGS + evaluasi', radegs: 'RaDe-GS + evaluasi', '3dgs': 'Training 3DGS', sugar: 'Training SuGaR',
  sugar_quality: 'Optimasi SuGaR', extract_frames: 'Ekstraksi frame',
  evaluate_visual: 'Evaluasi visual', evaluate: 'Evaluasi geometri'}[action] || action || '');
const settingsTabs = ['resolution', 'colmap', 'scaffold', 'dgs', 'sugar', 'training', 'lidar'];
const isFilePreview = window.location?.protocol === 'file:' || window.location?.search === '?preview=1';
const previewMessage = 'Pratinjau desain lokal. Data penelitian dan eksekusi pipeline tersedia melalui dashboard yang berjalan di server.';

function defaultModelName(mdl) {
  return mdl.startsWith('model_') ? 'Model ' + mdl.slice(6) : 'Benchmark ' + mdl.split('_').at(-1);
}

function modelName(cls, mdl) {
  return cachedStatus[cls]?.[mdl]?.display_name || defaultModelName(mdl);
}

function modelIdentityHtml(cls, mdl, displayName = modelName(cls, mdl)) {
  return `<span>${esc(displayName)}</span><small class="model-reference">${esc(cls)}/${esc(mdl)}</small>`;
}

function editModelName(cls, mdl) {
  if (modelNameSaving || !cachedStatus[cls]?.[mdl]) return;
  editingModel = {class_name: cls, model_id: mdl};
  $('modelNameTarget').textContent = `${cls} / ${mdl}`;
  $('modelNameInput').value = cachedStatus[cls][mdl].custom_name || '';
  $('modelNameInput').placeholder = defaultModelName(mdl);
  $('modelNameError').textContent = '';
  $('modelNameDialog').showModal();
  $('modelNameInput').focus();
}

function closeModelName() {
  if (!modelNameSaving) {
    $('modelNameDialog').close();
    editingModel = null;
  }
}

async function saveModelName() {
  if (!editingModel || modelNameSaving) return;
  const target = editingModel;
  modelNameSaving = true;
  $('modelNameSave').disabled = true;
  $('modelNameCancel').disabled = true;
  $('modelNameInput').disabled = true;
  $('modelNameError').textContent = '';
  try {
    const result = await api('/api/model-name', {...target, display_name: $('modelNameInput').value.trim()});
    const info = cachedStatus[target.class_name]?.[target.model_id];
    if (info) {
      info.display_name = result.display_name;
      info.custom_name = result.custom_name;
    }
    renderGrid(cachedStatus);
    renderMetrics();
    $('modelNameDialog').close();
    editingModel = null;
    showToast(`Nama disimpan: ${result.display_name}`);
    await pollLogs();
  } catch (error) {
    $('modelNameError').textContent = error.message;
  } finally {
    modelNameSaving = false;
    $('modelNameSave').disabled = false;
    $('modelNameCancel').disabled = false;
    $('modelNameInput').disabled = false;
  }
}

function switchSettingsTab(name, focus = false) {
  if (!settingsTabs.includes(name)) return;
  for (const tab of settingsTabs) {
    const active = tab === name;
    $('tab-' + tab).setAttribute('aria-selected', String(active));
    $('tab-' + tab).tabIndex = active ? 0 : -1;
    $('pane-' + tab).hidden = !active;
  }
  if (focus) $('tab-' + name).focus();
}

function initializeNavigation() {
  const compact = window.matchMedia?.('(max-width: 850px)');
  const orientTabs = () => $('settingsTabList').setAttribute('aria-orientation', compact?.matches ? 'horizontal' : 'vertical');
  orientTabs();
  compact?.addEventListener?.('change', orientTabs);
  for (const [index, name] of settingsTabs.entries()) {
    $('tab-' + name).onkeydown = event => {
      let next;
      if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (index + 1) % settingsTabs.length;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (index + settingsTabs.length - 1) % settingsTabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = settingsTabs.length - 1;
      if (next !== undefined) { event.preventDefault(); switchSettingsTab(settingsTabs[next], true); }
    };
  }
  switchSettingsTab('resolution');
  const links = document.querySelectorAll('.side-nav a');
  links.forEach(link => { link.onclick = () => links.forEach(item => {
    item.classList.toggle('active', item === link);
    if (item === link) item.setAttribute('aria-current', 'location');
    else item.removeAttribute('aria-current');
  }); });
}

async function logout() {
  try {
    await api('/api/logout', {});
    window.location.reload();
  } catch (error) { showToast(error.message); }
}

async function api(path, data) {
  if (isFilePreview) throw new Error(previewMessage);
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  });
  if (response.status === 401) {
    window.location.reload();  // The server answers with the login page.
    throw new Error('Sesi berakhir. Silakan masuk kembali.');
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

const scaffoldControlIds = ['scaffold_voxel_size', 'scaffold_feat_dim', 'scaffold_n_offsets'];
const settingControls = ['gpuId', 'refinementTime', 'meshTriangles', 'resumeCompleted',
  'colmapMaxImageSize', 'imageDownscale', 'imageMaxSize', 'colmapDevice', 'colmapMatcher',
  'colmapMaxFeatures', 'colmapSequentialOverlap', 'sourceWidth', 'sourceHeight',
  'gaussiansPerTriangle', 'regularization', 'evaluationMethod', 'sugarMeshExport', 'sugarDiagnostics',
  'qualityGaussians', 'qualityIterations', 'qualityPoissonDepth', 'qualityForeground', 'qualityBackground',
  'qualityStatueFocus', 'qualityStatuePoissonDepth',
  'queueScaffoldRepo', 'queueScaffoldPython', 'queueScaffoldIterations', 'queueScaffoldResolution', ...scaffoldControlIds];
let presets = {};
const sugarControlIds = {vertices: 'meshTriangles', gaussians_per_triangle: 'gaussiansPerTriangle',
  refinement_time: 'refinementTime', regularization: 'regularization'};

function readExperimentSettings() {
  return {
    ...Object.fromEntries(scaffoldControlIds.map(id => [id, Number($(id).value)])),
    gpu: Number($('gpuId').value), refinement_time: $('refinementTime').value,
    vertices: Number($('meshTriangles').value), resume: $('resumeCompleted').checked,
    gaussians_per_triangle: Number($('gaussiansPerTriangle').value),
    regularization: $('regularization').value,
    sugar_mesh_export: $('sugarMeshExport').value || 'obj',
    sugar_diagnostics: $('sugarDiagnostics').value === 'coarse',
    colmap_max_image_size: Number($('colmapMaxImageSize').value),
    image_downscale: Number($('imageDownscale').value),
    image_max_size: Number($('imageMaxSize').value),
    colmap_device: $('colmapDevice').value,
    colmap_matcher: $('colmapMatcher').value,
    colmap_max_features: Number($('colmapMaxFeatures').value),
    colmap_sequential_overlap: Number($('colmapSequentialOverlap').value),
    evaluation_method: $('evaluationMethod').value
  };
}

function renderSettingsSummary() {
  const values = readExperimentSettings();
  const device = {auto: 'Otomatis', cpu: 'CPU', cuda: 'CUDA'}[values.colmap_device];
  const validSize = value => Number.isInteger(value) && value >= 256 && value <= 16384;
  $('summaryGpu').textContent = Number.isInteger(values.gpu) && values.gpu >= 0 ? `GPU ${values.gpu}` : 'Periksa GPU ID';
  $('summaryColmap').textContent = device && validSize(values.colmap_max_image_size) ? `${device} / maks. ${values.colmap_max_image_size} px` : 'Periksa pengaturan COLMAP';
  $('summaryTraining').textContent = [1, 2, 4, 8].includes(values.image_downscale) && (values.image_max_size === 0 || validSize(values.image_max_size)) ?
    `${values.image_downscale}× / ${values.image_max_size ? 'maks. ' + values.image_max_size + ' px' : 'tanpa batas tambahan'}` : 'Periksa resolusi training';
}

function applyPreset(name) {
  if (presets[name]) {
    for (const [key, value] of Object.entries(presets[name].values)) $(sugarControlIds[key]).value = String(value);
  }
  $('settingsPreset').value = presets[name] ? name : 'custom';
  updateSettings(false);
}

// The values actually sent with new jobs, shown compactly under the preset description.
function renderPresetChips() {
  const box = $('presetChips');
  if (!box) return;
  const iterations = {short: '2.000', medium: '7.000', long: '15.000'}[$('refinementTime').value] || $('refinementTime').value;
  const chips = [
    ['Target mesh', Number($('meshTriangles').value).toLocaleString('id-ID') + ' segitiga/komponen'],
    ['Gaussian/segitiga', $('gaussiansPerTriangle').value],
    ['Refinement', iterations + ' iterasi'],
    ['Regularisasi', $('regularization').value]];
  box.innerHTML = chips.map(([name, value]) => `<span class="preset-chip"><span>${esc(name)}</span>${esc(value)}</span>`).join('')
    + '<span class="preset-chip preset-chip-accent">Mesh fokus patung</span>';
}

function updateSettings(custom = true) {
  if (custom) $('settingsPreset').value = 'custom';
  const preset = $('settingsPreset').value;
  $('presetDescription').textContent = presets[preset]?.description || 'Pengaturan kustom, tidak diklaim sebagai preset resmi. Pakai nilai yang sama untuk semua patung.';
  renderPresetChips();
  $('colmapSequentialOverlap').disabled = $('colmapMatcher').value !== 'sequential';
  const width = Number($('sourceWidth').value), height = Number($('sourceHeight').value);
  const downscale = Number($('imageDownscale').value), cap = Number($('imageMaxSize').value);
  const colmapCap = Number($('colmapMaxImageSize').value);
  if ([width, height, downscale, colmapCap].every(v => Number.isFinite(v) && v > 0) && Number.isFinite(cap) && cap >= 0) {
    const size = factor => `${Math.max(1, Math.round(width / factor))} × ${Math.max(1, Math.round(height / factor))}`;
    const trainingFactor = Math.max(downscale, cap ? Math.max(width, height) / cap : 1);
    $('resolutionPreview').textContent = `Acuan ${width} × ${height} px → fitur COLMAP ≈ ${size(Math.max(1, Math.max(width, height) / colmapCap))} px; training & evaluasi ≈ ${size(trainingFactor)} px. Foto asli tidak diubah.`;
  } else $('resolutionPreview').textContent = 'Isi ukuran acuan dan pengaturan resolusi yang valid untuk melihat perkiraan.';
  $('dgsResolutionSummary').textContent = $('resolutionPreview').textContent + ' Ukuran 1600 x 900 berlaku untuk acuan 16:9 dengan batas 1600 px dan downscale 1.';
  renderSettingsSummary();
  try {
    const values = Object.fromEntries(settingControls.map(id => [id, id === 'resumeCompleted' ? $(id).checked : $(id).value]));
    window.localStorage?.setItem('sugar-experiment-settings-v1', JSON.stringify({...values, settingsPreset: preset}));
  } catch (_) { /* The dashboard also works when browser storage is unavailable. */ }
}

function initializeSettings() {
  try {
    const saved = JSON.parse(window.localStorage?.getItem('sugar-experiment-settings-v1') || 'null');
    if (saved && typeof saved === 'object') {
      for (const id of [...settingControls, 'settingsPreset']) if (Object.hasOwn(saved, id)) {
        if (id === 'resumeCompleted') $(id).checked = saved[id] === true;
        else {
          const previous = $(id).value;
          $(id).value = String(saved[id]);
          if (!$(id).value) $(id).value = previous;
        }
      }
    }
  } catch (_) { /* Ignore corrupt/blocked browser storage. */ }
  // One-time switch to the current statue-focus recommendation, from the old default (high_poly)
  // or an older version of the recommendation. Only the four SuGaR values change; resolution,
  // COLMAP and GPU settings stay as saved. A later manual choice is respected.
  try {
    if (presets.statue_quality && !window.localStorage?.getItem('sugar-preset-statue-quality-v3')) {
      if (['official_high', 'statue_quality'].includes($('settingsPreset').value)) {
        for (const [key, value] of Object.entries(presets.statue_quality.values)) $(sugarControlIds[key]).value = String(value);
        $('settingsPreset').value = 'statue_quality';
      }
      window.localStorage?.setItem('sugar-preset-statue-quality-v3', '1');
    }
  } catch (_) { /* Browser storage may be blocked; defaults still apply. */ }
  if (!presets[$('settingsPreset').value]) $('settingsPreset').value = 'custom';
  else {
    const values = presets[$('settingsPreset').value].values;
    if (Object.entries(values).some(([key, value]) => String(value) !== $(sugarControlIds[key]).value)) {
      $('settingsPreset').value = 'custom';
    }
  }
  for (const id of settingControls) {
    const changed = () => updateSettings(Object.values(sugarControlIds).includes(id));
    $(id).oninput = changed;
    $(id).onchange = changed;
  }
  updateSettings(false);
}

let qualitySubmitting = false;

function renderQualityTargets() {
  const select = $('qualityTarget');
  const previous = select.value;
  const ready = Object.entries(cachedStatus).flatMap(([cls, models]) => Object.entries(models)
    .filter(([, info]) => info.sugar_obj && info['3dgs_7k']).map(([mdl]) => [cls, mdl]));
  select.innerHTML = ready.length ? ready.map(([cls, mdl]) =>
    `<option value="${esc(cls + '/' + mdl)}">${esc(modelName(cls, mdl))} · ${esc(cls)}/${esc(mdl)}</option>`).join('')
    : '<option value="">Belum ada hasil SuGaR baseline</option>';
  if (ready.some(([cls, mdl]) => cls + '/' + mdl === previous)) select.value = previous;
  else select.value = ready.length ? ready[0].join('/') : '';
  $('btnQueueSugarQuality').disabled = isFilePreview || qualitySubmitting || !ready.length;
}

function readQualitySettings() {
  const values = {gaussians_per_triangle: Number($('qualityGaussians').value),
    refinement_iterations: Number($('qualityIterations').value),
    poisson_depth: Number($('qualityPoissonDepth').value),
    foreground_triangles: Number($('qualityForeground').value),
    background_triangles: Number($('qualityBackground').value),
    statue_focus: $('qualityStatueFocus').value === 'on',
    statue_poisson_depth: Number($('qualityStatuePoissonDepth').value)};
  for (const key of ['foreground_triangles', 'background_triangles']) {
    if (!Number.isInteger(values[key]) || values[key] < 0 || values[key] > 20000000)
      throw new Error('Target segitiga harus bilangan bulat 0 sampai 20.000.000 (0 = tanpa decimation).');
  }
  return values;
}

async function queueSugarQuality() {
  if (qualitySubmitting) return;
  const [cls, mdl] = $('qualityTarget').value.split('/');
  if (!cls || !mdl) { $('qualityStatus').textContent = 'Pilih patung dengan hasil SuGaR baseline lengkap.'; return; }
  qualitySubmitting = true;
  $('btnQueueSugarQuality').disabled = true;
  try {
    const result = await api('/api/run', {...readExperimentSettings(), action: 'sugar_quality',
      class_name: cls, model_id: mdl, evaluation_method: 'SuGaR', sugar_quality: readQualitySettings()});
    const message = result.added.length ? `Optimasi SuGaR ${cls}/${mdl} masuk antrean.`
      : result.duplicates.length ? `Optimasi SuGaR ${cls}/${mdl} sudah ada di antrean.`
      : ((result.skipped || []).join('\n') || 'Pekerjaan tidak dapat ditambahkan.');
    $('qualityStatus').textContent = message;
    showToast(message);
    await pollLogs();
  } catch (error) { $('qualityStatus').textContent = error.message; }
  finally { qualitySubmitting = false; renderQualityTargets(); }
}

async function checkColmap() {
  $('btnCheckColmap').disabled = true;
  $('colmapCapability').textContent = 'Memeriksa build COLMAP server...';
  try {
    const info = await api('/api/colmap');
    $('colmapCapability').textContent = `${info.available ? (info.cuda ? 'CUDA tersedia pada build COLMAP. ' : 'COLMAP CPU / CUDA belum terdeteksi. ') : 'COLMAP belum tersedia. '}${info.message || ''}`;
    $('colmapCapability').title = info.version || '';
  } catch (error) { $('colmapCapability').textContent = 'Pemeriksaan COLMAP gagal: ' + error.message; }
  finally { $('btnCheckColmap').disabled = false; }
}

window.addEventListener('DOMContentLoaded', async () => {
  initializeNavigation();
  if (isFilePreview) {
    // Empty slots are design fixtures, never presented as server research data.
    cachedStatus = Object.fromEntries(['Dewa', 'Dewi', 'Mitologi', 'Penabuh', 'Pengapit', 'Punakawan', 'Raksasa', 'Wanara', 'TanksAndTemples']
      .map(cls => [cls, Object.fromEntries((cls === 'TanksAndTemples' ? ['tanks_and_temples_1', 'tanks_and_temples_2'] : ['model_01', 'model_02'])
        .map(mdl => [mdl, {images_count: 0, input_path: `datasets/${cls}/${mdl}/input/`, output_path: `outputs/{3dgs,sugar}/${cls}/${mdl}/`}]))]));
    initializeSettings();
    renderQualityTargets();
    $('previewNotice').hidden = false;
    $('previewNotice').textContent = previewMessage;
    $('settingsPreset').disabled = true;
    $('resetSugarPreset').disabled = true;
    $('presetDescription').textContent = 'Pratinjau pengaturan kustom. Preset resmi dimuat melalui dashboard server; perubahan di sini tidak mengubah pekerjaan penelitian.';
    $('btnCheckColmap').disabled = true;
    $('colmapCapability').textContent = 'Pemeriksaan build COLMAP tersedia di server.';
    $('queueSummary').textContent = 'Pratinjau lokal — data antrean server tidak dimuat';
    $('queueBody').innerHTML = '<tr><td colspan="5" class="empty-msg">Data antrean tersedia pada dashboard server.</td></tr>';
    $('kpiCompleted').textContent = '— / 18';
    $('kpiCompletedSub').textContent = 'Data server tidak dimuat di pratinjau';
    renderMetrics();
    renderGrid(cachedStatus);
    return;
  }
  try {
    const references = await api('/api/presets');
    presets = references.presets;
    const choices = $('settingsPreset');
    choices.innerHTML = '';
    for (const [key, preset] of Object.entries(presets)) {
      const option = document.createElement('option');
      option.value = key; option.textContent = preset.label;
      choices.appendChild(option);
    }
    const custom = document.createElement('option');
    custom.value = 'custom'; custom.textContent = 'Kustom / pengaturan tersimpan'; choices.appendChild(custom);
    choices.value = references.default;
    initializeSettings();
    checkColmap();
    const catalog = await api('/api/catalog');
    totalModels = catalog.total_models;
    $('kpiTotal').textContent = totalModels;
    const filters = $('filterBar');
    filters.innerHTML = '';
    for (const cls of ['ALL', ...Object.keys(catalog.classes)]) {
      const button = document.createElement('button');
      button.className = 'filter-pill' + (cls === 'ALL' ? ' active' : '');
      const count = cls === 'ALL' ? catalog.total_models : catalog.classes[cls].length;
      button.innerHTML = `${esc(cls === 'ALL' ? 'Semua' : cls === 'TanksAndTemples' ? 'Tanks & Temples' : cls)}<span class="pill-count">${count}</span>`;
      button.setAttribute('aria-label', `${cls === 'ALL' ? 'Semua kelas' : cls}, ${count} model`);
      button.dataset.filter = cls;
      button.onclick = () => filterClass(cls);
      filters.appendChild(button);
    }
    await refreshAll();
  } catch (error) { showToast(error.message); }
  setInterval(pollLogs, 2000);
  setInterval(() => { refreshStatus(false); refreshMetrics(); }, 10000);
});

async function refreshAll() {
  if (isFilePreview) { showToast(previewMessage); return; }
  lastGridSignature = null;
  await Promise.all([refreshStatus(false), refreshMetrics(), pollLogs()]);
}

async function refreshStatus(feedback) {
  try {
    cachedStatus = await api('/api/status');
    renderGrid(cachedStatus);
    renderQualityTargets();
    renderMetrics();
    const entries = Object.values(cachedStatus).flatMap(models => Object.values(models));
    const done = entries.filter(info => info.overall_status === 'Completed').length;
    $('kpiCompleted').textContent = `${done} / ${totalModels}`;
    $('kpiCompletedSub').textContent = `${totalModels - done} belum selesai training + evaluasi`;
    if (feedback) showToast('Status diperbarui');
  } catch (error) { console.error(error); }
}

function has3dResult(info) {
  return Boolean(info['3dgs_7k'] || info['3dgs_30k'] || info.sugar_mesh || info.sugar_obj
    || Object.values(info.external_methods || {}).some(method => method.trained));
}

function chip(done, yes = 'Selesai', no = 'Menunggu') {
  return `<span class="chip ${done ? 'chip-done' : 'chip-pending'}">${done ? yes : no}</span>`;
}

function geometryStatusChip(info, experiment = 'baseline') {
  const states = info.geometry_results_by_experiment?.[experiment];
  if (!states) return chip(experiment === 'baseline' && info.geometry_evaluated, 'Hasil tersedia', 'Menunggu');
  const entries = Object.entries(states);
  const available = entries.filter(([, state]) => state.available || state.current).length;
  const current = entries.filter(([, state]) => state.current).length;
  const label = current === entries.length && current > 0 ? `${current}/${entries.length} metode selesai`
    : available ? `${available}/${entries.length} hasil tersedia`
    : !info.has_gt_lidar ? 'Perlu LiDAR' : !info.geometry_settings && !info.geometry_scale_factor ? 'Atur LiDAR' : 'Menunggu';
  const detail = entries.map(([method, state]) => `${method}: ${state.current ? 'selesai, sesuai data dan pengaturan saat ini'
    : state.available ? 'hasil tersimpan; kesesuaian dengan data/pengaturan saat ini belum terverifikasi' : 'belum ada hasil'}`).join('; ');
  return `<span class="chip ${available === entries.length && available > 0 ? 'chip-done' : 'chip-pending'}" title="${esc(detail)}">${esc(label)}</span>`;
}

function renderGrid(data) {
  const signature = JSON.stringify([activeFilter, data]);
  if (signature === lastGridSignature) return;
  lastGridSignature = signature;
  $('modelGrid').innerHTML = '';
  for (const [cls, models] of Object.entries(data)) {
    if (activeFilter !== 'ALL' && activeFilter !== cls) continue;
    const card = document.createElement('div');
    card.className = 'class-card';
    let cells = '';
    for (const [mdl, info] of Object.entries(models)) {
      const target = `'${cls}','${mdl}'`;
      const modelLabel = info.display_name || defaultModelName(mdl);
      cells += `<div class="model-cell">
        <div class="model-label"><div class="model-identity"><span class="model-title">${esc(modelLabel)}</span><span class="model-code">${esc(mdl)}</span></div><div class="model-tools">${info.has_video ? chip(true, 'Video') : ''}<button type="button" class="btn-name" aria-label="Ubah nama ${esc(cls)} ${esc(mdl)}" onclick="editModelName(${target})">Ubah nama</button><button type="button" class="btn-name btn-delete-model" aria-label="Hapus data ${esc(cls)} ${esc(mdl)}" title="Hapus data patung" onclick="openDeleteModel(${target})" ${isFilePreview ? 'disabled' : ''}><svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l1 2h4v2H4V5h4l1-2Zm-3 6h12l-1 11H7L6 9Z"/><path class="trash-slots" d="M10 11v6m4-6v6"/></svg></button></div></div>
        <div class="pipeline-rows">
          <div class="pipeline-row"><span><span class="stage-index">01</span>Foto input</span>${chip(info.images_count > 0, `${info.images_count} foto`, 'Belum ada foto')}</div>
          <div class="pipeline-row"><span><span class="stage-index">02</span>COLMAP</span>${chip(info.colmap_done)}</div>
          <div class="pipeline-row"><span><span class="stage-index">03</span>3DGS</span>${chip(info['3dgs_30k'], '30k iter', info['3dgs_7k'] ? '7k iter' : 'Menunggu')}</div>
          <div class="pipeline-row"><span><span class="stage-index">04</span>SuGaR</span>${chip(info.sugar_obj, 'Refined lengkap', info.sugar_mesh ? 'Mesh kasar' : 'Menunggu')}</div>
          <div class="pipeline-row"><span><span class="stage-index">05</span>2DGS</span>${chip(info.external_methods?.['2dgs']?.evaluated, 'Evaluasi tersedia', info.external_methods?.['2dgs']?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span><span class="stage-index">06</span>RaDe-GS</span>${chip(info.external_methods?.radegs?.evaluated, 'Evaluasi tersedia', info.external_methods?.radegs?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span><span class="stage-index">07</span>Evaluasi visual</span>${chip(info.evaluated)}</div>
          <div class="pipeline-row"><span><span class="stage-index">08</span>Evaluasi geometri</span>${geometryStatusChip(info)}</div>
        </div>
        <details class="pipeline-extra"><summary>Studi ablasi Scaffold</summary><div class="pipeline-rows">
          <div class="pipeline-row"><span>Ablasi 3DGS</span>${chip(info.ablations?.['3dgs']?.evaluated, 'Evaluasi tersedia', info.ablations?.['3dgs']?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span>Ablasi SuGaR</span>${chip(info.ablations?.sugar?.evaluated, 'Evaluasi tersedia', info.ablations?.sugar?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span>Ablasi 2DGS</span>${chip(info.external_ablations?.['2dgs']?.evaluated, 'Evaluasi tersedia', info.external_ablations?.['2dgs']?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span>Ablasi RaDe-GS</span>${chip(info.external_ablations?.radegs?.evaluated, 'Evaluasi tersedia', info.external_ablations?.radegs?.trained ? 'Training selesai' : 'Menunggu')}</div>
          <div class="pipeline-row"><span>Geometri ablasi</span>${geometryStatusChip(info, 'scaffold_anchor')}</div>
        </div></details>
        <details class="dataset-path"><summary>Lihat folder input &amp; output</summary><code>${esc(info.input_path)}</code><code>${esc(info.output_path)}</code><code>${esc(`datasets/${cls}/${mdl}/ground_truth/lidar.ply`)}</code></details>
        <div class="step-buttons">
          <button class="btn btn-primary btn-sm btn-full" onclick="openQueueDialog(${target})">Antrekan model ini</button>
          <a class="btn btn-ghost btn-sm btn-full" href="/viewer?class=${encodeURIComponent(cls)}&amp;model=${encodeURIComponent(mdl)}" target="_blank" rel="noopener" title="${has3dResult(info) ? 'Buka Gaussian dan mesh di viewer 3D' : 'Belum ada hasil di server ini; file .ply/.obj dari komputer Anda tetap bisa dibuka'}">Lihat 3D</a>
        </div><div class="preview-box" id="preview-box-${cls}-${mdl}"></div></div>`;
    }
    const number = String(Object.keys(data).indexOf(cls) + 1).padStart(2, '0');
    card.innerHTML = `<div class="class-header"><div class="class-heading"><span class="class-number">${number}</span><div><div class="class-name">${esc(cls === 'TanksAndTemples' ? 'Tanks & Temples' : cls)}</div><div class="class-meta">${Object.keys(models).length} model · ${cls === 'TanksAndTemples' ? 'Benchmark rekonstruksi' : 'Tipologi Togog Bali'}</div></div></div>
      <button class="btn btn-ghost btn-sm" onclick="openQueueDialog('${cls}','')">Antrekan Kelas</button></div>
      <div class="class-body">${cells}</div>`;
    $('modelGrid').appendChild(card);
    for (const mdl of Object.keys(models)) loadPreview(cls, mdl);
  }
}

function filterClass(cls) {
  activeFilter = cls;
  document.querySelectorAll('.filter-pill').forEach(button => button.classList.toggle('active', button.dataset.filter === cls));
  renderGrid(cachedStatus);
}

function selectedModelPairs() {
  if (!queueSelection) return [];
  return Object.entries(cachedStatus).flatMap(([cls, models]) => Object.entries(models)
    .filter(([mdl]) => (!queueSelection.class_name || queueSelection.class_name === cls) &&
      (!queueSelection.model_id || queueSelection.model_id === mdl))
    .map(([mdl, info]) => ({cls, mdl, info})));
}

function openQueueDialog(cls = '', mdl = '', action = 'full_pipeline') {
  if (queueSubmitting || calibrationSaving) return;
  queueSelection = {class_name: cls, model_id: mdl};
  $('queueClass').innerHTML = '<option value="">Semua kelas</option>' + Object.keys(cachedStatus)
    .map(name => `<option value="${esc(name)}">${esc(name)}</option>`).join('');
  $('queueClass').value = cls;
  populateQueueModels(mdl);
  $('queueGeometryExperiment').value = 'baseline';
  $('queueMethod').value = $('evaluationMethod').value || 'both';
  for (const method of ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS']) {
    $('queueGeometry-' + method).checked = $('queueMethod').value === 'both'
      ? ['3DGS', 'SuGaR'].includes(method) : $('queueMethod').value === method;
  }
  $('queuePipelineStart').value = 'auto';
  $('queueMethods').value = 'all';
  $('queueApplyIcp').checked = true;
  $('queueAlignment').value = mdl ? cachedStatus[cls]?.[mdl]?.geometry_settings?.alignment_mode || 'automatic' : 'automatic';
  $('queueAllowWeak').checked = !!(mdl && cachedStatus[cls]?.[mdl]?.geometry_settings?.allow_weak_alignment);
  $('queueDialogError').textContent = '';
  geometryInputs.clear();
  renderQueueTargets();
  chooseQueueAction(action);
  $('queueDialog').showModal();
}

function populateQueueModels(mdl = '') {
  const cls = $('queueClass').value;
  $('queueModel').innerHTML = '<option value="">Semua model</option>' + (cls ? Object.keys(cachedStatus[cls] || {})
    .map(id => `<option value="${esc(id)}">${esc(modelName(cls, id))} (${esc(id)})</option>`).join('') : '');
  $('queueModel').value = mdl;
  $('queueModel').disabled = !cls;
}

function changeQueueTarget(classChanged) {
  if (queueSubmitting || calibrationSaving) return;
  if (classChanged) populateQueueModels();
  queueSelection = {class_name: $('queueClass').value, model_id: $('queueModel').value};
  renderQueueTargets();
  const single = !!queueSelection.class_name && !!queueSelection.model_id;
  chooseQueueAction(!single && !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate'].includes(selectedQueueAction)
    ? 'full_pipeline' : selectedQueueAction);
}

function geometrySources(info) {
  const experiment = $('queueGeometryExperiment').value || 'baseline';
  return info.geometry_sources_by_experiment?.[experiment] || (experiment === 'baseline' ? info.geometry_sources : {}) || {};
}

function renderQueueTargets() {
  const {class_name: cls, model_id: mdl} = queueSelection;
  const pairs = selectedModelPairs();
  $('queueDialogHeading').textContent = mdl ? 'Antrekan model ini' : 'Antrekan model';
  $('queueDialogScope').textContent = mdl ? `${modelName(cls, mdl)} · ${cls}/${mdl}` :
    cls ? `Pilih proses untuk kelas ${cls}.` : 'Atur target dan proses, lalu tambahkan ke antrean.';
  $('queueTargetCount').textContent = `${pairs.length} model dipilih`;
  $('geometryCalibrationBody').innerHTML = '';
  for (const {cls, mdl, info} of pairs) {
    const row = document.createElement('tr');
    const cell = document.createElement('td');
    cell.innerHTML = `${modelIdentityHtml(cls, mdl)}<div class="geometry-file-state">${chip(info.has_gt_lidar, 'LiDAR ada', 'LiDAR belum ada')}${['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'].map(method => chip(geometrySources(info)[method], method + ' ada', method + ' belum ada')).join('')}</div>`;
    row.appendChild(cell);
    let inputs = geometryInputs.get(`${cls}/${mdl}`);
    if (!inputs) {
      const unit = document.createElement('select');
      unit.innerHTML = '<option value="">Pilih satuan…</option><option value="m">Meter (m)</option><option value="cm">Sentimeter (cm)</option><option value="mm">Milimeter (mm)</option>';
      unit.setAttribute('aria-label', `Satuan LiDAR ${cls} ${mdl}`);
      unit.value = info.geometry_settings?.lidar_unit || '';
      unit.onchange = updateQueuePlan;
      const scale = document.createElement('input');
      scale.type = 'number'; scale.min = '0'; scale.step = 'any'; scale.placeholder = 'Hasil kalibrasi';
      scale.setAttribute('aria-label', `Skala manual ${cls} ${mdl}`);
      scale.value = String(info.geometry_settings?.scale_factor ?? info.geometry_scale_factor ?? '');
      scale.oninput = updateQueuePlan;
      inputs = {unit, scale};
      geometryInputs.set(`${cls}/${mdl}`, inputs);
    }
    for (const input of [inputs.unit, inputs.scale]) {
      const inputCell = document.createElement('td');
      inputCell.appendChild(input);
      if (input === inputs.scale) inputs.scaleCell = inputCell;
      row.appendChild(inputCell);
    }
    $('geometryCalibrationBody').appendChild(row);
  }
}

function closeQueueDialog() {
  if (queueSubmitting || calibrationSaving) return;
  $('queueDialog').close();
  queueSelection = null;
  geometryInputs.clear();
}

function chooseQueueAction(action) {
  if (!queueActions.includes(action) || queueSubmitting || calibrationSaving) return;
  const single = !!queueSelection?.class_name && !!queueSelection?.model_id;
  $('queueProcessOptions').dataset.scope = single ? 'single' : 'bulk';
  if (!single && !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate'].includes(action)) return;
  selectedQueueAction = action;
  for (const name of queueActions) {
    const button = $('queue-action-' + name);
    button.setAttribute('aria-pressed', String(name === action));
    button.disabled = !single && !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate'].includes(name);
    button.hidden = !single && !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate'].includes(name);
  }
  $('queue-action-extract_frames').hidden = !single || !selectedModelPairs()[0]?.info.has_video;
  const evaluation = ['evaluate_visual', 'evaluate'].includes(action);
  $('queueMethodOptions').hidden = !evaluation;
  $('queueVisualMethod').hidden = action === 'evaluate';
  $('queueGeometryMethods').hidden = action !== 'evaluate';
  $('queueGeometryOptions').hidden = action !== 'evaluate';
  $('queuePipelineOptions').hidden = !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs'].includes(action);
  for (const id of ['queuePipelineStartField', 'queueMethodsField', 'queueFullAdvanced']) $(id).hidden = action !== 'full_pipeline';
  $('queueActionHelp').textContent = {
    full_pipeline: 'Satu patung diselesaikan dulu sebelum lanjut ke patung berikutnya. Evaluasi geometri dijalankan terpisah.',
    colmap: 'Fitur, pencocokan, pose kamera, dan undistorsi.',
    '3dgs': 'Butuh hasil COLMAP.',
    '2dgs': '30.000 iterasi, render, mesh, dan evaluasi visual. Butuh hasil COLMAP.',
    radegs: '30.000 iterasi, render, mesh, dan evaluasi visual. Butuh hasil COLMAP.',
    sugar: 'Butuh checkpoint 3DGS 7.000 iterasi.',
    evaluate_visual: 'Dari checkpoint yang ada, tanpa training ulang.',
    evaluate: 'Ambang 2 cm dan 5 cm, tanpa training ulang.',
    extract_frames: 'Folder input harus masih kosong.'
  }[action];
  $('queueDialogError').textContent = '';
  updateQueuePlan();
}

function selectedGeometryMethods() {
  return ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'].filter(method => $('queueGeometry-' + method).checked);
}

function selectAllGeometryMethods() {
  for (const method of ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS']) $('queueGeometry-' + method).checked = true;
  updateQueuePlan();
}

function queuePlan() {
  const action = selectedQueueAction;
  const evaluation = ['evaluate_visual', 'evaluate'].includes(action);
  const methods = action === 'evaluate' ? selectedGeometryMethods() : evaluation ? ($('queueMethod').value === 'both' ? ['3DGS', 'SuGaR'] : [$('queueMethod').value]) : [''];
  const ready = [], skipped = [];
  for (const {cls, mdl, info} of selectedModelPairs()) {
    for (const method of methods) {
      let reason = '';
      if (action === 'full_pipeline' && !info.images_count && !info.has_video) reason = 'foto/video belum tersedia';
      if (action === 'full_pipeline' && $('queuePipelineStart').value === 'existing_colmap' && !info.colmap_done) reason = 'images/ hasil undistorsi dan sparse/0 COLMAP belum lengkap';
      if (action === 'colmap' && !info.images_count) reason = 'foto input belum tersedia';
      if (['3dgs', '2dgs', 'radegs'].includes(action) && !info.colmap_done) reason = 'hasil COLMAP belum lengkap';
      if (action === 'sugar' && (!info.colmap_done || ($('queueExperiment').value !== 'scaffold_anchor' && !info['3dgs_7k']))) reason = 'COLMAP dan checkpoint 3DGS 7k diperlukan';
      if (action === 'extract_frames' && (!info.has_video || info.input_count > 0)) reason = 'perlu video dan folder input kosong';
      if (action === 'evaluate_visual' && !(method === '2DGS' ? info.external_methods?.['2dgs']?.trained : method === 'RaDe-GS' ? info.external_methods?.radegs?.trained : method === '3DGS' ? info['3dgs_30k'] : info['3dgs_7k'] && info.sugar_obj)) reason = `checkpoint ${method} belum lengkap`;
      if (action === 'evaluate') {
        const inputs = geometryInputs.get(`${cls}/${mdl}`);
        const text = inputs?.scale.value.trim() || '';
        if (!info.has_gt_lidar) reason = 'ground_truth/lidar.ply belum tersedia';
        else if (!['m', 'cm', 'mm'].includes(inputs?.unit.value)) reason = 'pilih satuan koordinat LiDAR';
        else if ($('queueAlignment').value === 'manual' && (!text || !Number.isFinite(Number(text)) || Number(text) <= 0)) reason = 'isi faktor skala manual positif';
        else if (!geometrySources(info)[method]) reason = `hasil rekonstruksi ${method} belum tersedia`;
        else {
          const saved = info.geometry_resume_settings;
          const mode = $('queueAlignment').value;
          const weak = mode === 'automatic' && $('queueAllowWeak').checked;
          const sameSettings = saved?.lidar_unit === inputs.unit.value && saved?.alignment_mode === mode
            && !!saved?.allow_weak_alignment === weak
            && (mode === 'automatic' || Number(saved.scale_factor) === Number(text));
          const icp = mode === 'automatic' || $('queueApplyIcp').checked;
          const experiment = $('queueGeometryExperiment').value || 'baseline';
          if (sameSettings && info.geometry_resume_by_experiment?.[experiment]?.[String(icp)]?.[method])
            reason = `evaluasi geometri ${method} sudah selesai dan masih sesuai; dilewati`;
        }
      }
      const target = `${modelName(cls, mdl)} (${cls}/${mdl}${method ? ' · ' + method : ''})`;
      if (reason) skipped.push(`${target}: ${reason}`);
      else ready.push({cls, mdl, method});
    }
  }
  return {ready, skipped};
}

function updateQueuePlan() {
  if (!queueSelection) return;
  const {ready, skipped} = queuePlan();
  const jobCount = selectedQueueAction === 'evaluate'
    ? new Set(ready.map(item => `${item.cls}/${item.mdl}`)).size : ready.length;
  const busy = queueSubmitting || calibrationSaving;
  const manual = $('queueAlignment').value === 'manual';
  const selectedInputs = selectedModelPairs().map(({cls, mdl}) => geometryInputs.get(`${cls}/${mdl}`));
  const invalidScale = selectedQueueAction === 'evaluate' && manual && selectedInputs.some(inputs => {
    const text = inputs.scale.value.trim();
    return text && (!Number.isFinite(Number(text)) || Number(text) <= 0);
  });
  $('queuePlanSummary').textContent = isFilePreview ? 'Pratinjau lokal — tidak mengirim pekerjaan' : invalidScale ? 'Perbaiki skala manual yang tidak valid' : `${jobCount} pekerjaan siap diantrekan` + (selectedQueueAction === 'evaluate' ? ` (${ready.length} evaluasi metode; satu log per togog)` : '');
  $('queuePlanNote').textContent = skipped.length ? `${skipped.length} target dilewati; lihat alasannya di bawah.` : 'Semua target siap.';
  if (selectedQueueAction === 'evaluate' && !selectedGeometryMethods().length) $('queuePlanNote').textContent = 'Pilih setidaknya satu metode.';
  $('queueSkippedDetails').hidden = !skipped.length;
  $('queueSkippedSummary').textContent = `${skipped.length} target yang dilewati`;
  $('queueSkippedList').innerHTML = skipped.map(reason => `<li>${esc(reason)}</li>`).join('');
  $('queueDialogSubmit').disabled = isFilePreview || busy || invalidScale || !ready.length;
  $('queueDialogSubmit').textContent = queueSubmitting ? 'Menambahkan...' : `Antrekan ${jobCount} pekerjaan`;
  $('queueDialogCancel').disabled = busy;
  $('queueDialogClose').disabled = busy;
  $('queueSaveCalibration').disabled = isFilePreview || busy || invalidScale || !selectedInputs.some(inputs => inputs.unit.value && (!manual || Number(inputs.scale.value) > 0));
  $('queueMethod').disabled = busy;
  for (const method of ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS']) $('queueGeometry-' + method).disabled = busy;
  $('queueGeometrySelectAll').disabled = busy;
  $('queueGeometryExperiment').disabled = busy;
  $('queuePipelineStart').disabled = busy;
  $('queueExternalOptions').hidden = !(['2dgs', 'radegs'].includes(selectedQueueAction) || (selectedQueueAction === 'evaluate_visual' && ['2DGS', 'RaDe-GS'].includes($('queueMethod').value)));
  const scaffoldSelected = $('queueExperiment').value === 'scaffold_anchor';
  $('queueScaffoldOptions').hidden = !scaffoldSelected;
  $('queueExperiment').disabled = busy;
  $('queueMethods').disabled = busy;
  for (const id of ['queueScaffoldRepo', 'queueScaffoldPython', 'queueScaffoldIterations', 'queueScaffoldResolution']) $(id).disabled = busy;
  $('queuePipelineHelp').textContent = $('queuePipelineStart').value === 'existing_colmap'
    ? 'COLMAP tidak dijalankan ulang; target tanpa images/ dan sparse/0 dilewati.'
    : 'COLMAP lengkap, termasuk hasil teman, langsung dipakai. Tahap yang sudah selesai dan cocok dilewati.';
  if ($('queueMethods').value === 'without_sugar') $('queuePipelineHelp').textContent +=
    ' SuGaR bisa dijalankan belakangan tanpa melatih ulang 3DGS.';
  $('queueApplyIcp').disabled = busy;
  if (selectedQueueAction !== 'full_pipeline') $('queuePipelineHelp').textContent = 'Training metode yang dipilih dari hasil COLMAP.';
  if (scaffoldSelected) $('queuePipelineHelp').textContent = selectedQueueAction === 'full_pipeline'
    ? 'COLMAP → Scaffold-GS → anchor bersama → metode pilihan. Output ablasi disimpan terpisah.'
    : 'Hasil COLMAP → siapkan/pakai ulang anchor Scaffold → metode yang dipilih. SuGaR menyiapkan 3DGS ablasi terlebih dahulu. Output terpisah dari baseline.';
  $('queueAlignment').disabled = busy;
  $('queueAllowWeak').disabled = busy;
  $('queueWeakOption').hidden = manual;
  $('queueClass').disabled = busy;
  $('queueModel').disabled = busy || !queueSelection.class_name;
  $('geometryScaleHeading').hidden = !manual;
  $('queueIcpOption').hidden = !manual;
  $('queueAlignmentNote').textContent = manual ? 'Faktor manual mengubah unit rekonstruksi ke meter. Satuan LiDAR tetap wajib dipilih.' : 'Skala dicari otomatis dan evaluasi berhenti jika penyelarasan gagal. Tetap periksa overlay.';
  for (const inputs of selectedInputs) {
    inputs.unit.disabled = busy;
    inputs.scale.disabled = busy;
    inputs.scaleCell.hidden = !manual;
  }
  const single = !!queueSelection.class_name && !!queueSelection.model_id;
  for (const action of queueActions) $('queue-action-' + action).disabled = busy ||
    (!single && !['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs', 'evaluate_visual', 'evaluate'].includes(action));
}

async function persistQueueCalibration() {
  const mode = $('queueAlignment').value;
  const entries = selectedModelPairs().flatMap(({cls, mdl}) => {
    const inputs = geometryInputs.get(`${cls}/${mdl}`);
    const text = inputs.scale.value.trim();
    if (!inputs.unit.value || (mode === 'manual' && !text)) return [{class_name: cls, model_id: mdl, clear: true}];
    if (mode === 'manual' && (!Number.isFinite(Number(text)) || Number(text) <= 0)) throw new Error(`Skala ${cls}/${mdl} harus positif.`);
    return [{class_name: cls, model_id: mdl, lidar_unit: inputs.unit.value, alignment_mode: mode,
      ...(mode === 'automatic' && $('queueAllowWeak').checked ? {allow_weak_alignment: true} : {}),
      ...(mode === 'manual' ? {scale_factor: Number(text)} : {})}];
  });
  if (!entries.some(entry => !entry.clear)) throw new Error('Pilih satuan LiDAR untuk setidaknya satu model.');
  const result = await api('/api/geometry-settings', {settings: entries});
  for (const {cls, mdl, info} of selectedModelPairs()) info.geometry_settings = result.settings[cls]?.[mdl] ?? null;
  return result;
}

async function saveQueueCalibration() {
  if (queueSubmitting || calibrationSaving || !queueSelection || isFilePreview) return;
  calibrationSaving = true;
  updateQueuePlan();
  try {
    await persistQueueCalibration();
    $('queueDialogError').textContent = '';
    showToast('Pengaturan LiDAR per model disimpan di server.');
  } catch (error) { $('queueDialogError').textContent = error.message; }
  finally { calibrationSaving = false; updateQueuePlan(); }
}

async function submitQueueDialog() {
  if (!queueSelection || queueSubmitting || calibrationSaving || isFilePreview) return;
  if (!queuePlan().ready.length) { $('queueDialogError').textContent = 'Belum ada model yang siap untuk proses ini.'; return; }
  const action = selectedQueueAction;
  const payload = {...readExperimentSettings(), ...queueSelection, action,
    pipeline_start: action === 'full_pipeline' ? $('queuePipelineStart').value : 'auto',
    experiment: action === 'evaluate' ? $('queueGeometryExperiment').value : ['full_pipeline', '3dgs', 'sugar', '2dgs', 'radegs'].includes(action) ? $('queueExperiment').value : 'baseline',
    skip_sugar: action === 'full_pipeline' && $('queueMethods').value === 'without_sugar',
    include_external: true,
    python_2dgs: ($('queuePython2dgs').value || '').trim(),
    python_radegs: ($('queuePythonRadegs').value || '').trim(),
    external_python: ($('queueExternalPython').value || '').trim(),
    external_resolution: Number($(action === 'full_pipeline' ? 'queueFullResolution' : 'queueExternalResolution').value || -1),
    scaffold_repo: $('queueScaffoldRepo').value.trim(),
    scaffold_python: $('queueScaffoldPython').value.trim(),
    scaffold_iterations: Number($('queueScaffoldIterations').value),
    scaffold_resolution: Number($('queueScaffoldResolution').value),
    evaluation_method: ['evaluate_visual', 'evaluate'].includes(action) ? $('queueMethod').value : 'SuGaR',
    geometry_settings_required: action === 'evaluate',
    group_geometry: action === 'evaluate',
    ...(action === 'evaluate' ? {evaluation_methods: selectedGeometryMethods()} : {}),
    apply_icp: $('queueAlignment').value === 'automatic' || $('queueApplyIcp').checked};
  queueSubmitting = true;
  updateQueuePlan();
  $('queueDialogError').textContent = '';
  try {
    if (action === 'evaluate') await persistQueueCalibration();
    const result = await api('/api/run', payload);
    const skipped = result.skipped || result.skipped_empty || [];
    showToast(`${result.added.length} pekerjaan ditambahkan; ${result.duplicates.length} sudah di antrean; ${skipped.length} target dilewati.`);
    if (result.added.length || result.duplicates.length) {
      $('queueDialog').close();
      queueSelection = null;
      geometryInputs.clear();
    } else $('queueDialogError').textContent = skipped.join('\n') || 'Belum ada pekerjaan yang dapat ditambahkan.';
    await pollLogs();
  } catch (error) { $('queueDialogError').textContent = error.message; }
  finally { queueSubmitting = false; updateQueuePlan(); }
}

async function triggerRun(action, cls, mdl) {
  if (action === 'evaluate') { openQueueDialog(cls, mdl, action); return; }
  const payload = {action, class_name: cls, model_id: mdl, ...readExperimentSettings()};
  if (!['evaluate', 'evaluate_visual'].includes(action)) payload.evaluation_method = 'SuGaR';
  try {
    const results = [];
    if (action === 'evaluate_visual') {
      for (const method of ['3DGS', 'SuGaR']) results.push(await api('/api/run', {...payload, evaluation_method: method}));
    } else results.push(await api('/api/run', payload));
    const added = results.reduce((n, result) => n + result.added.length, 0);
    const skipped = results.reduce((n, result) => n + result.skipped_empty.length, 0);
    showToast(`${added} pekerjaan masuk antrean${skipped ? `; ${skipped} dataset kosong dilewati` : ''}.`);
    await pollLogs();
  } catch (error) { showToast(error.message); }
}

async function queueControl(action, data = {}) {
  try {
    const response = await api('/api/queue/' + action, data);
    showToast(response.message || `${response.cancelled} pekerjaan dibatalkan.`);
    await pollLogs();
  } catch (error) { showToast(error.message); }
}

async function triggerStop() {
  try { showToast((await api('/api/stop', {})).message); await pollLogs(); }
  catch (error) { showToast(error.message); }
}

async function pollLogs() {
  try {
    const data = await api('/api/queue');
    if (queueSelection) updateQueuePlan();
    $('btnStop').disabled = !data.is_running;
    $('jobStrip').classList.toggle('hidden', !data.is_running);
    $('jobLabel').textContent = actionLabel(data.action);
    const activeJob = data.jobs.find(job => ['RUNNING', 'STOPPING'].includes(job.status));
    $('jobTarget').textContent = activeJob ? `${modelName(activeJob.class_name, activeJob.model_id)} · ${activeJob.class_name}/${activeJob.model_id}` : data.target || '';
    $('jobTimer').textContent = fmtSec(data.elapsed_seconds);
    $('termStatus').textContent = data.status.toLowerCase();
    $('termStatus').className = 'chip ' + (data.status === 'COMPLETED' ? 'chip-done' : data.status === 'FAILED' ? 'chip-warn' : 'chip-partial');
    $('queueSummary').textContent = `${data.paused ? 'Dijeda' : 'Aktif'} · ${data.counts.RUNNING || 0} berjalan · ${data.counts.QUEUED || 0} menunggu · ${data.counts.COMPLETED || 0} selesai · ${data.counts.FAILED || 0} gagal`;
    $('btnPause').textContent = data.paused ? 'Lanjutkan Antrean' : 'Jeda Antrean';
    $('btnPause').onclick = () => queueControl(data.paused ? 'resume' : 'pause');
    const waiting = data.jobs.filter(j => ['RUNNING', 'STOPPING', 'QUEUED'].includes(j.status));
    waiting.sort((a, b) => {
      if (Number.isFinite(a.queue_position) && Number.isFinite(b.queue_position)) return a.queue_position - b.queue_position;
      const rank = job => ['RUNNING', 'STOPPING'].includes(job.status) ? 0 : job.recovery ? 1 : 2;
      return rank(a) - rank(b) || (a.recovery_requested_at ?? a.created_at ?? 0) - (b.recovery_requested_at ?? b.created_at ?? 0);
    });
    const jobs = [...waiting,
                  ...data.jobs.filter(j => !['RUNNING', 'STOPPING', 'QUEUED'].includes(j.status)).reverse().slice(0, 30)];
    const queueSignature = JSON.stringify(jobs.map(job => [job.id, job.status, job.error, job.recovery, modelName(job.class_name, job.model_id)]));
    // Keep buttons in the DOM while the timer ticks, so polling cannot swallow a click.
    if (queueSignature !== lastQueueSignature) {
      $('queueBody').innerHTML = '';
      for (const job of jobs) {
        const row = document.createElement('tr');
        const failed = ['FAILED', 'INTERRUPTED', 'CANCELLED'].includes(job.status);
        const statusClass = job.status === 'COMPLETED' ? 'chip-done' : failed ? 'chip-error' :
          ['RUNNING', 'STOPPING'].includes(job.status) ? 'chip-partial' : 'chip-pending';
        row.innerHTML = `<td>${modelIdentityHtml(job.class_name, job.model_id)}</td><td>${esc(actionLabel(job.action))}${job.evaluation_methods ? '<small class="model-reference">Metode: ' + esc(job.evaluation_methods.join(', ')) + '</small>' : job.action.includes('evaluate') ? ' · ' + esc(job.evaluation_method) : ''}${job.experiment === 'scaffold_anchor' ? '<small class="model-reference">Ablasi anchor Scaffold-GS</small>' : ''}${job.pipeline_start === 'existing_colmap' ? '<small class="model-reference">Mulai dari hasil COLMAP</small>' : ''}${job.recovery ? '<small class="model-reference">Prioritas pemulihan checkpoint</small>' : ''}</td>
          <td><span class="chip ${statusClass}">${esc(job.status)}</span></td>
          <td id="job-duration-${esc(job.id)}">${job.started_at ? fmtSec((job.finished_at || Date.now() / 1000) - job.started_at) : '-'}</td><td></td>`;
        const logButton = document.createElement('button');
        logButton.className = 'btn btn-ghost btn-sm';
        logButton.textContent = 'Log';
        logButton.onclick = () => showJobLogs(job.id);
        row.lastElementChild.appendChild(logButton);
        if (job.status === 'QUEUED' || failed) {
          const button = document.createElement('button');
          button.className = 'btn btn-ghost btn-sm';
          button.textContent = failed ? 'Antrekan Ulang' : 'Batalkan';
          if (failed) button.title = 'Pulihkan checkpoint yang cocok dan prioritaskan setelah pekerjaan aktif selesai.';
          button.onclick = failed ? async () => {
            try {
              const result = await api('/api/queue/retry', {job_id: job.id});
              showToast(result.already_running ? 'Model ini sudah berjalan.' : 'Pemulihan diprioritaskan setelah pekerjaan aktif selesai. Jika antrean dijeda, klik Lanjutkan Antrean.');
              await pollLogs();
            } catch (error) { showToast(error.message); }
          } : () => queueControl('cancel', {job_id: job.id});
          row.lastElementChild.appendChild(button);
        }
        if (!['RUNNING', 'STOPPING'].includes(job.status)) {
          const remove = document.createElement('button');
          remove.className = 'btn btn-ghost btn-sm';
          remove.textContent = 'Hapus';
          remove.title = 'Hapus dari daftar antrean. Hasil training dan file log tetap tersimpan.';
          remove.onclick = () => queueControl('remove', {job_id: job.id});
          row.lastElementChild.appendChild(remove);
        }
        if (job.error) row.title = job.error;
        $('queueBody').appendChild(row);
      }
      if (!jobs.length) $('queueBody').innerHTML = '<tr><td colspan="5" class="empty-msg"><strong>Antrean masih kosong</strong>Pilih model di bawah untuk memulai rekonstruksi pertama.</td></tr>';
      lastQueueSignature = queueSignature;
    }
    for (const job of jobs) {
      const duration = $(`job-duration-${job.id}`);
      if (duration) duration.textContent = job.started_at ? fmtSec((job.finished_at || Date.now() / 1000) - job.started_at) : '-';
    }
    if (data.logs.length) renderLogs(data.logs);
    if (selectedLogId) await refreshSelectedJobLogs();
    const signature = data.jobs.map(j => j.id + j.status).join();
    if (signature !== lastJobId) { lastJobId = signature; refreshStatus(false); refreshMetrics(); }
  } catch (error) { console.error(error); }
}

async function showJobLogs(id) {
  selectedLogId = id;
  selectedLogRequest++;
  $('jobLogTitle').textContent = 'Log pekerjaan';
  $('jobLogStatus').textContent = 'Memuat...';
  $('jobLogContent').textContent = 'Memuat log...';
  if (!$('jobLogDialog').open) $('jobLogDialog').showModal();
  await refreshSelectedJobLogs(true);
}

async function refreshSelectedJobLogs(force = false) {
  if (!selectedLogId || (selectedLogLoading && !force)) return;
  const id = selectedLogId;
  const request = selectedLogRequest;
  selectedLogLoading = true;
  try {
    const data = await api(`/api/jobs/${id}/logs`);
    if (selectedLogId !== id || request !== selectedLogRequest) return;
    $('jobLogTitle').textContent = `${modelName(data.job.class_name, data.job.model_id)} · ${data.job.class_name}/${data.job.model_id} · ${data.job.action}`;
    $('jobLogStatus').textContent = `${data.job.status} · diperbarui otomatis setiap 2 detik · 300 baris terakhir`;
    const content = $('jobLogContent');
    if (!logSelectionActive(content)) {
      const text = data.logs.length ? data.logs.join('\n') : 'Belum ada log untuk pekerjaan ini.';
      if (content.textContent !== text) content.textContent = text;
      if ($('jobLogFollow').checked) content.scrollTop = content.scrollHeight;
    }
  } catch (error) {
    if (selectedLogId === id && request === selectedLogRequest) {
      $('jobLogStatus').textContent = 'Gagal memuat log';
      if (!logSelectionActive($('jobLogContent'))) $('jobLogContent').textContent = error.message;
    }
  } finally {
    if (selectedLogId === id && request === selectedLogRequest) selectedLogLoading = false;
  }
}
function closeJobLogs() { selectedLogId = null; selectedLogRequest++; selectedLogLoading = false; $('jobLogDialog').close(); }
function showLiveLogs() { closeJobLogs(); $('termLabel').textContent = 'output'; pollLogs(); }

function renderLogs(logs) {
  liveLogLines = logs;
  renderLiveLogFullscreen();
  if (logSelectionActive($('termBody'))) return;
  $('termBody').innerHTML = '';
  for (const line of logs) {
    const div = document.createElement('div');
    div.className = 'log-line' + (/ERROR|GAGAL|Exception/.test(line) ? ' l-err' : /QUEUE|RUN/.test(line) ? ' l-sys' : '');
    div.textContent = line;
    $('termBody').appendChild(div);
  }
  if ($('chkScroll').checked) $('termBody').scrollTop = $('termBody').scrollHeight;
}
function clearTerm() { $('termBody').textContent = ''; }

// Popup of the live process log; refreshed by the regular queue polling.
function openLiveLogFullscreen() {
  const dialog = $('liveLogDialog');
  if (!dialog.open) dialog.showModal();
  renderLiveLogFullscreen(true);
}
function closeLiveLogFullscreen() { if ($('liveLogDialog').open) $('liveLogDialog').close(); }
function liveLogFullscreenClosed() { heldLogElement = null; }
function renderLiveLogFullscreen(force = false) {
  const dialog = $('liveLogDialog');
  if (!dialog?.open) return;
  const content = $('liveLogContent');
  if (!force && logSelectionActive(content)) return;
  content.textContent = liveLogLines.length ? liveLogLines.join('\n') : 'Belum ada log.';
  const target = $('jobTarget').textContent;
  $('liveLogStatus').textContent = `${$('termStatus').textContent || 'idle'}${target ? ' · ' + target : ''} · ${liveLogLines.length} baris terakhir`;
  if ($('liveLogFollow').checked) content.scrollTop = content.scrollHeight;
}
async function copyLogs(elementId = 'termBody') {
  const content = $(elementId);
  const text = content.innerText ?? content.textContent;
  try {
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard API tidak tersedia');
      await navigator.clipboard.writeText(text);
    } catch (_) {
      // Clipboard API may be unavailable when accessing the campus server over HTTP.
      const field = document.createElement('textarea');
      field.value = text;
      field.setAttribute('readonly', '');
      field.style.cssText = 'position:fixed;opacity:0;pointer-events:none';
      const host = {jobLogContent: 'jobLogDialog', liveLogContent: 'liveLogDialog', trainingLogContent: 'trainingLogDialog'}[elementId] ? $({jobLogContent: 'jobLogDialog', liveLogContent: 'liveLogDialog', trainingLogContent: 'trainingLogDialog'}[elementId]) : document.body;
      host.appendChild(field);
      try {
        field.select();
        if (!document.execCommand('copy')) throw new Error('Gagal menyalin. Blok teks log lalu tekan Ctrl+C.');
      } finally { field.remove(); }
    }
    showToast('Log yang tampil disalin.');
  }
  catch (error) { showToast(error.message); }
}

async function refreshMetrics() {
  try {
    const rows = (await api('/api/metrics')).filter(row => Object.values(metricMethods).flat().includes(row.Metode));
    const latest = new Map();
    for (const row of rows.sort((a, b) => (a.Timestamp || '').localeCompare(b.Timestamp || ''))) {
      if (row.Status !== 'COMPLETED') continue;
      const key = [row.Kelas, row['Model ID'], row.Metode].join('/');
      const current = latest.get(key) || {};
      // Training rows, visual evaluation and geometry evaluation stay linked by model/method.
      const evaluated = ['PSNR (dB)', 'SSIM', 'LPIPS', 'Chamfer Dist (cm)', 'Precision @2cm (%)', 'Precision @5cm (%)', 'Recall @2cm (%)', 'Recall @5cm (%)', 'F1 @2cm (%)', 'F1 @5cm (%)'].some(column => Number.isFinite(parseFloat(row[column])));
      for (const [column, value] of Object.entries(row)) {
        if (evaluated && ['Total Waktu (Menit)', 'Peak VRAM (GB)'].includes(column)) continue;
        if (value !== '-' && value !== '' && value != null) current[column] = value;
      }
      latest.set(key, current);
    }
    cachedMetrics = [...latest.values()];
    renderMetrics();
  } catch (error) { console.error(error); }
}

function setMetricExperiment(experiment) {
  if (!Object.hasOwn(metricMethods, experiment)) return;
  metricExperiment = experiment;
  for (const [id, value] of [['metricsBaseline', 'baseline'], ['metricsAblation', 'scaffold_anchor']]) {
    $(id).setAttribute('aria-pressed', String(value === experiment));
  }
  renderMetrics();
}

function setMetricMethods(methods) {
  selectedMetricMethods = new Set(METRIC_METHOD_ORDER.filter(method => methods.includes(method)));
  try { window.localStorage?.setItem('metric-methods-v1', JSON.stringify([...selectedMetricMethods])); } catch (_) { /* optional */ }
  renderMetrics();
}
function toggleMetricMethod(method) {
  if (method === 'all') {
    setMetricMethods(selectedMetricMethods.size === METRIC_METHOD_ORDER.length ? [] : METRIC_METHOD_ORDER);
    return;
  }
  const next = new Set(selectedMetricMethods);
  if (next.has(method)) next.delete(method); else next.add(method);
  setMetricMethods([...next]);
}
function renderMetricFilters() {
  const all = selectedMetricMethods.size === METRIC_METHOD_ORDER.length;
  const box = (value, label, checked, extra = '') => `<label class="method-check${extra}"><input type="checkbox"${checked ? ' checked' : ''} onchange="toggleMetricMethod('${value}')">${esc(label)}</label>`;
  const html = box('all', 'Semua', all, ' method-all') + METRIC_METHOD_ORDER.map(method => box(method, method, selectedMetricMethods.has(method))).join('');
  for (const id of ['metricMethodFilterTop', 'metricMethodFilterTable']) {
    const target = $(id);
    if (!target) continue;
    target.innerHTML = html;
    // "Semua" shows a dash when only some methods are selected.
    const allBox = target.querySelector?.('.method-all input');
    if (allBox) allBox.indeterminate = !all && selectedMetricMethods.size > 0;
  }
}

function renderMetrics() {
  const threshold = $('geometryThreshold').value === '5' ? 5 : 2;
  const experimentRows = cachedMetrics.filter(row => metricMethods[metricExperiment].includes(row.Metode))
    .map(row => ({...row, logMethod: row.Metode, Metode: row.Metode.replace('_scaffold_anchor', '')}))
    .filter(row => selectedMetricMethods.has(row.Metode));
  renderMetricFilters();
  const filtered = experimentRows;
  const modelGroups = new Map();
  for (const row of filtered) {
    const key = JSON.stringify([row.Kelas, row['Model ID']]);
    if (!modelGroups.has(key)) modelGroups.set(key, []);
    modelGroups.get(key).push(row);
  }
  const display = [...modelGroups.values()].flatMap((rows, groupIndex) =>
    rows.sort((a, b) => ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'].indexOf(a.Metode) - ['3DGS', 'SuGaR', '2DGS', 'RaDe-GS'].indexOf(b.Metode))
      .map((row, rowIndex) => ({...row, shadedGroup: groupIndex % 2 === 0, groupStart: rowIndex === 0})));

  const precision = `Precision @${threshold}cm (%)`, recall = `Recall @${threshold}cm (%)`, f1 = `F1 @${threshold}cm (%)`;
  const columns = ['Timestamp', 'Kelas', 'Model ID', 'Metode', 'PSNR (dB)', 'SSIM', 'LPIPS', 'Chamfer Dist (cm)',
    precision, recall, f1, 'Peak VRAM (GB)', 'Total Waktu (Menit)'];
  $('metricsBody').innerHTML = !selectedMetricMethods.size
    ? '<tr><td colspan="14" class="empty-msg"><strong>Belum ada metode dipilih</strong>Centang minimal satu metode pada filter.</td></tr>'
    : display.map(row => `<tr class="${row.shadedGroup ? 'metric-group-tinted' : 'metric-group-plain'}${row.groupStart ? ' metric-group-start' : ''}">` + columns.map((column, i) => `<td>${column === 'Model ID' ? modelIdentityHtml(row.Kelas || '', row[column] || '', cachedStatus[row.Kelas]?.[row[column]]?.display_name || row['Nama Model'] || defaultModelName(row[column] || '')) : esc(i < 4 ? row[column] || '-' : fmtN(row[column]))}</td>` ).join('') + `<td><button class="btn btn-ghost btn-sm" onclick="showTrainingLogs(${esc(JSON.stringify(row.Kelas))}, ${esc(JSON.stringify(row['Model ID']))}, ${esc(JSON.stringify(row.logMethod))})">Log</button></td></tr>`).join('') || '<tr><td colspan="14" class="empty-msg"><strong>Belum ada hasil evaluasi</strong>Jalankan evaluasi visual; metrik geometri memerlukan ground truth LiDAR dan kalibrasi skala.</td></tr>';
  for (const [column, target, context, unit, digits, explanation] of [
    ['PSNR (dB)', 'kpiPsnr', 'psnrContext', ' dB', 2, '↑'],
    ['SSIM', 'kpiSsim', 'ssimContext', '', 4, '↑'],
    ['LPIPS', 'kpiLpips', 'lpipsContext', '', 4, '↓'],
    ['Chamfer Dist (cm)', 'kpiChamfer', 'chamferContext', ' cm', 2, '↓'],
    [precision, 'kpiPrecision', 'precisionContext', '%', 2, `ambang ${threshold} cm · ↑`],
    [recall, 'kpiRecall', 'recallContext', '%', 2, `ambang ${threshold} cm · ↑`],
    [f1, 'kpiF1', 'f1Context', '%', 2, `ambang ${threshold} cm · ↑`]]) {
    const values = display.map(row => Number.parseFloat(row[column])).filter(Number.isFinite);
    $(target).textContent = values.length ? (values.reduce((a, b) => a + b, 0) / values.length).toFixed(digits) + unit : '—';
    $(context).textContent = `${values.length ? 'Rata-rata ' + values.length + ' hasil' : 'Belum dievaluasi'} · ${explanation}`;
  }
  $('metricScope').textContent = `${metricExperiment === 'baseline' ? 'Baseline' : 'Studi ablasi'} · Rata-rata hasil terakhir per model/metode · ${[...selectedMetricMethods].join(' + ') || 'tidak ada metode'}. ${metricExperiment === 'baseline' ? 'Geometri memerlukan LiDAR.' : 'Waktu training belum termasuk tahap Scaffold. Evaluasi geometri tersedia melalui pilihan Ablasi Scaffold di popup antrean.'}`;
  for (const [id, label] of [['precisionHeader', 'Precision'], ['recallHeader', 'Recall'], ['f1Header', 'F1']]) {
    $(id).textContent = `${label} @${threshold}cm (%)`;
  }
}
function exportExcel() {
  if (isFilePreview) { showToast(previewMessage); return; }
  window.open('/api/metrics.xlsx', '_blank');
}
function showToast(message) {
  $('toast').textContent = message;
  $('toast').classList.add('show');
  setTimeout(() => $('toast').classList.remove('show'), 6500);
}

async function loadPreview(cls, mdl) {
  if (isFilePreview) return;
  try {
    const data = await api(`/api/previews/${cls}/${mdl}`);
    const box = $(`preview-box-${cls}-${mdl}`);
    if (!box) return;
    box.innerHTML = '';
    if (!data.images.length) {
      box.innerHTML = '<span class="preview-empty">Preview render tersedia setelah evaluasi</span>';
      return;
    }
    for (const item of data.images) {
      const img = document.createElement('img');
      img.className = 'preview-thumb'; img.src = item.src; img.alt = item.label; img.loading = 'lazy';
      img.onclick = () => openLightbox(item.src, item.label);
      box.appendChild(img);
    }
  } catch (error) { console.error(error); }
}
function openLightbox(src, caption) { $('lightboxImg').src = src; $('lightboxCaption').textContent = caption; $('lightbox').classList.add('open'); }
function closeLightbox() { $('lightbox').classList.remove('open'); }
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') { closeLightbox(); closeJobLogs(); }
});

let trainingLogTarget = null;
let trainingLogRequest = 0;
async function showTrainingLogs(cls, model, method) {
  trainingLogTarget = {cls, model, method};
  $('trainingLogTitle').textContent = `${modelName(cls, model)} | ${cls}/${model} | ${method}`;
  $('trainingLogRun').innerHTML = '';
  if (!$('trainingLogDialog').open) $('trainingLogDialog').showModal();
  await loadTrainingLog();
}
async function loadTrainingLog(session = '') {
  if (!trainingLogTarget) return;
  const request = ++trainingLogRequest;
  const {cls, model, method} = trainingLogTarget;
  $('trainingLogContent').textContent = 'Memuat log...';
  $('trainingLogStatus').textContent = 'Memuat...';
  try {
    const query = `class=${encodeURIComponent(cls)}&model=${encodeURIComponent(model)}&method=${encodeURIComponent(method)}&session=${encodeURIComponent(session)}`;
    const data = await api(`/api/training-logs?${query}`);
    if (request !== trainingLogRequest) return;
    $('trainingLogRun').innerHTML = data.runs.map(run => `<option value="${esc(run.session)}">${esc(run.label)}</option>`).join('');
    $('trainingLogRun').value = data.session;
    $('trainingLogRun').disabled = !data.runs.length;
    $('trainingLogStatus').textContent = !data.runs.length ? 'Arsip tidak ditemukan' : data.source === 'queue'
      ? 'Output proses lengkap untuk run ini | dapat mencakup tahap lain dalam pipeline'
      : 'Log per metode | log proses antrean terkait tidak ditemukan; detail iterasi mungkin tidak tersedia';
    $('trainingLogContent').textContent = data.text || 'Belum ada isi log tersimpan untuk patung dan metode ini.';
    $('trainingLogContent').scrollTop = 0;
  } catch (error) {
    if (request !== trainingLogRequest) return;
    $('trainingLogStatus').textContent = 'Gagal memuat log';
    $('trainingLogContent').textContent = error.message;
  }
}
