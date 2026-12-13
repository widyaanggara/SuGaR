// Viewer 3D Togog Lab: Gaussian splat (Spark) + mesh/point cloud (Three.js), SuperSplat-style.
// Two viewports (A | B) share one camera so 3DGS and SuGaR can be compared from the same view.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const Y_UP = new THREE.Vector3(0, 1, 0);

const settings = {sh: 3, opacity: 1, meshMode: 'color', doubleSide: true, wireOverlay: false, pointSize: 2,
  bg: '#0d0c0c', fov: 60, grid: true, axes: false, cams: false, flipUp: false};
const state = {
  scene: null, assets: [], localAssets: [], cameras: [], up: [0, -1, 0],
  compare: false, mode: 'orbit', generation: 0, scale: 1,
  focusLocal: new THREE.Vector3(), home: null, orbitDistance: 1, camIndex: -1, openGroups: new Set(),
};

// ---------------------------------------------------------------- camera & controls
const camera = new THREE.PerspectiveCamera(settings.fov, 1, 0.01, 1000);
camera.position.set(0, 1, 5);
const controls = new OrbitControls(camera, $('viewports'));
controls.enableDamping = true;
controls.dampingFactor = 0.12;

// Mouse/keyboard sensitivity, remembered per browser.
const SENSITIVITY_KEY = 'togoglab.viewer.sensitivity';
const SENSITIVITY_DEFAULTS = {rotate: 0.5, pan: 1, zoom: 1, move: 1};
const sensitivity = {...SENSITIVITY_DEFAULTS};
try {
  for (const [key, value] of Object.entries(JSON.parse(localStorage.getItem(SENSITIVITY_KEY) || '{}'))) {
    if (key in sensitivity && Number.isFinite(value) && value > 0) sensitivity[key] = value;
  }
} catch { /* corrupt entry: keep the defaults */ }

function applySensitivity() {
  // Fly mode looks around the camera itself, where the same drag feels twice as fast.
  controls.rotateSpeed = sensitivity.rotate * (state.mode === 'fly' ? 0.5 : 1);
  controls.panSpeed = sensitivity.pan;
  controls.zoomSpeed = sensitivity.zoom;
}
controls.screenSpacePanning = true;
// Zoom toward the fixed pivot (SuperSplat-style). Zooming toward the cursor dragged the pivot into
// empty space, after which orbiting swung around a huge circle. Double-click sets a new pivot.
controls.zoomToCursor = false;

// Render resolution. Full device resolution (2x on high-DPI laptops) quadruples the pixels every
// splat is drawn on and makes rotation stutter on integrated GPUs, so "balanced" is the default.
const QUALITY_KEY = 'togoglab.viewer.quality';
const QUALITY_RATIO = {high: 2, balanced: 1, fast: 0.7};
let quality = QUALITY_RATIO[localStorage.getItem(QUALITY_KEY)] ? localStorage.getItem(QUALITY_KEY) : 'balanced';
function renderPixelRatio() {
  return Math.min(window.devicePixelRatio || 1, QUALITY_RATIO[quality]);
}

// ---------------------------------------------------------------- shared materials
const shared = {
  shaded: new THREE.MeshStandardMaterial({color: 0xd2cbc3, roughness: 0.85, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}),
  wire: new THREE.MeshBasicMaterial({color: 0x7fc4ea, wireframe: true}),
  normal: new THREE.MeshNormalMaterial({polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}),
  overlay: new THREE.MeshBasicMaterial({color: 0x111111, wireframe: true, transparent: true, opacity: 0.35}),
  untextured: new THREE.MeshStandardMaterial({color: 0xbdb6ae, roughness: 0.9, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1}),
};

// ---------------------------------------------------------------- viewport
class Viewport {
  constructor(key, element) {
    this.key = key;
    this.element = element;
    this.renderer = new THREE.WebGLRenderer({antialias: false, powerPreference: 'high-performance'});
    this.renderer.setPixelRatio(renderPixelRatio());
    element.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(settings.bg);
    this.world = new THREE.Group();
    this.scene.add(this.world);
    // Extended (float32) accumulator: packed float16 centres jitter on COLMAP-scale scenes while orbiting.
    this.spark = new SparkRenderer({renderer: this.renderer, accumExtSplats: true});
    this.scene.add(this.spark);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x3a3530, 1.1));
    this.light = new THREE.DirectionalLight(0xffffff, 1.7);
    this.scene.add(this.light, this.light.target);
    this.items = new Map();       // asset id -> {asset, status, object}
    this.wanted = new Set();      // asset ids the user switched on
    this.helpers = new THREE.Group();
    this.scene.add(this.helpers);
    this.worldHelpers = new THREE.Group();
    this.world.add(this.worldHelpers);
    this.size = [0, 0];
  }

  resize() {
    const width = this.element.clientWidth, height = this.element.clientHeight;
    if (width && height && (width !== this.size[0] || height !== this.size[1])) {
      this.size = [width, height];
      this.renderer.setSize(width, height, false);
    }
    return this.size;
  }

  setWanted(asset, on) {
    if (on) {
      this.wanted.add(asset.id);
      const item = this.items.get(asset.id);
      if (item?.object) item.object.visible = true;
      else if (!item) this.load(asset);
    } else {
      this.wanted.delete(asset.id);
      const item = this.items.get(asset.id);
      if (item?.object) item.object.visible = false;
    }
    refreshAssetUi();
  }

  load(asset) {
    const generation = state.generation;
    const item = {asset, status: 'loading', object: null};
    this.items.set(asset.id, item);
    const progress = addProgress(this.key, asset);
    loadObject(asset, progress.update).then(object => {
      if (generation !== state.generation || this.items.get(asset.id) !== item) {
        disposeObject(object);
        return;
      }
      item.object = object;
      item.status = 'ready';
      object.visible = this.wanted.has(asset.id);
      applySettings(object);
      this.world.add(object);
      onFirstObject(this, object);
    }).catch(error => {
      console.error(error);
      if (this.items.get(asset.id) === item) this.items.delete(asset.id);
      this.wanted.delete(asset.id);
      toast(`Gagal memuat ${prettyName(asset)}: ${error.message || error}`);
    }).finally(() => {
      progress.done();
      refreshAssetUi();
    });
  }

  visibleObjects() {
    return [...this.items.values()].filter(item => item.object && item.object.visible).map(item => item.object);
  }

  clear() {
    for (const item of this.items.values()) {
      if (item.object) {
        this.world.remove(item.object);
        disposeObject(item.object);
      }
    }
    this.items.clear();
    this.wanted.clear();
    $(`loads${this.key}`).innerHTML = '';
  }

  dispose() {
    this.clear();
    this.spark.dispose?.();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}

const viewports = {A: new Viewport('A', $('vpA')), B: null};
const activeViewports = () => [viewports.A, ...(state.compare && viewports.B ? [viewports.B] : [])];

// ---------------------------------------------------------------- loading
async function fetchBuffer(url, onProgress) {
  const response = await fetch(url, {credentials: 'same-origin'});
  if (response.status === 401) throw new Error('sesi login berakhir, muat ulang halaman.');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const total = Number(response.headers.get('Content-Length')) || 0;
  if (!response.body) return response.arrayBuffer();
  return readStream(response.body, total, onProgress);
}

// Reads a stream with progress. With a known size the bytes go straight into one buffer, so a
// 1 GB splat file needs 1 GB of memory instead of 2 (chunks + copy).
async function readStream(stream, total, onProgress) {
  const reader = stream.getReader();
  let bytes = total ? new Uint8Array(total) : null;
  const chunks = [];
  let loaded = 0, lastReport = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    if (bytes && loaded + value.length <= bytes.length) bytes.set(value, loaded);
    else {
      if (bytes) chunks.push(bytes.subarray(0, loaded));   // size was wrong: fall back to chunks
      bytes = null;
      chunks.push(value);
    }
    loaded += value.length;
    const now = performance.now();
    if (now - lastReport > 100) {
      lastReport = now;
      onProgress(loaded, total);
    }
  }
  onProgress(loaded, total || loaded);
  if (bytes) return loaded === bytes.length ? bytes.buffer : bytes.slice(0, loaded).buffer;
  const joined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    joined.set(chunk, offset);
    offset += chunk.length;
  }
  return joined.buffer;
}

// Local files are read in chunks too, so a large file on a slow disk or a \wsl$ share shows
// progress instead of sitting at 0%.
const readSource = (asset, onProgress) => asset.file
  ? readStream(asset.file.stream(), asset.file.size, onProgress)
  : fetchBuffer(asset.url, onProgress);

const nextFrame = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));

async function loadObject(asset, onProgress) {
  if (asset.kind === 'gaussian') {
    const options = {raycastable: true, extSplats: true};  // full precision: no colour/position flicker when rotating
    if (asset.file) {
      options.fileBytes = await readSource(asset, onProgress);
      options.fileName = asset.file.name;
      onProgress(-1, 0);
    } else {
      options.url = asset.url;
      options.onProgress = event => onProgress(event.loaded, event.lengthComputable ? event.total : asset.size);
    }
    const splats = new SplatMesh(options);
    await splats.initialized;
    splats.userData = {kind: 'gaussian', count: splats.packedSplats?.numSplats ?? splats.splats?.getNumSplats?.() ?? asset.count};
    return splats;
  }
  const buffer = await readSource(asset, onProgress);
  onProgress(-1, 0);
  await nextFrame();   // let the "memproses" state paint before a long synchronous parse
  if (asset.format === 'obj') return buildObj(asset, buffer);
  const geometry = new PLYLoader().parse(buffer);
  return asset.kind === 'points' || !geometry.index ? buildPoints(geometry, asset.kind) : buildMesh(geometry);
}

function linearizeColors(geometry) {
  const color = geometry.getAttribute('color');
  if (!color) return false;
  const array = color.array;
  for (let i = 0; i < array.length; i++) {
    const c = array[i];
    array[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  color.needsUpdate = true;
  return true;
}

function buildMesh(geometry) {
  const hasColor = linearizeColors(geometry);
  if (!geometry.getAttribute('normal')) geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  const colorMaterial = hasColor
    ? new THREE.MeshBasicMaterial({vertexColors: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1})
    : shared.untextured;
  const mesh = new THREE.Mesh(geometry, colorMaterial);
  mesh.userData.colorMaterial = colorMaterial;
  const group = new THREE.Group();
  group.add(mesh);
  group.userData = {kind: 'mesh', triangles: (geometry.index ? geometry.index.count : geometry.getAttribute('position').count) / 3};
  return group;
}

function buildPoints(geometry, kind) {
  const hasColor = linearizeColors(geometry);
  const material = new THREE.PointsMaterial({size: settings.pointSize, sizeAttenuation: false,
    vertexColors: hasColor, color: hasColor ? 0xffffff : 0x8fbf6a});
  const points = new THREE.Points(geometry, material);
  points.userData = {kind: 'points', count: geometry.getAttribute('position').count, declared: kind};
  return points;
}

async function buildObj(asset, buffer) {
  const loader = new OBJLoader();
  if (asset.material && asset.url) {
    const folder = asset.url.slice(0, asset.url.lastIndexOf('/') + 1);
    const materials = await new MTLLoader().setPath(folder).setResourcePath(folder).loadAsync(asset.material);
    materials.preload();
    loader.setMaterials(materials);
  }
  const group = loader.parse(new TextDecoder().decode(buffer));
  let triangles = 0;
  group.traverse(child => {
    if (!child.isMesh) return;
    const geometry = child.geometry;
    triangles += (geometry.index ? geometry.index.count : geometry.getAttribute('position').count) / 3;
    if (!geometry.getAttribute('normal')) geometry.computeVertexNormals();
    // Baked SuGaR textures already contain the lighting, so show them unlit.
    const toBasic = material => material.map
      ? new THREE.MeshBasicMaterial({map: material.map, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1})
      : shared.untextured;
    child.userData.colorMaterial = Array.isArray(child.material) ? child.material.map(toBasic) : toBasic(child.material);
  });
  group.userData = {kind: 'mesh', triangles};
  return group;
}

function disposeObject(object) {
  if (!object) return;
  if (object instanceof SplatMesh) {
    object.dispose();
    return;
  }
  const sharedMaterials = new Set(Object.values(shared));
  object.traverse(child => {
    child.geometry?.dispose();
    const materials = [child.material, child.userData?.colorMaterial].flat().filter(Boolean);
    for (const material of materials) {
      if (sharedMaterials.has(material)) continue;
      material.map?.dispose();
      material.dispose();
    }
  });
}

// ---------------------------------------------------------------- display settings
function applySettings(object) {
  if (object instanceof SplatMesh) {
    if (object.maxSh !== settings.sh) {
      object.maxSh = settings.sh;
      object.updateGenerator();
    }
    object.opacity = settings.opacity;
    return;
  }
  const side = settings.doubleSide ? THREE.DoubleSide : THREE.FrontSide;
  object.traverse(child => {
    if (child.isPoints) {
      child.material.size = settings.pointSize;
      return;
    }
    if (!child.isMesh || child.userData.isOverlay) return;
    const mode = settings.meshMode;
    child.material = mode === 'shaded' ? shared.shaded : mode === 'wire' ? shared.wire
      : mode === 'normal' ? shared.normal : child.userData.colorMaterial;
    for (const material of [child.material].flat()) {
      if (material.side !== side) {
        material.side = side;
        material.needsUpdate = true;
      }
    }
    let overlay = child.children.find(c => c.userData.isOverlay);
    if (settings.wireOverlay && mode !== 'wire' && !overlay) {
      overlay = new THREE.Mesh(child.geometry, shared.overlay);
      overlay.userData.isOverlay = true;
      overlay.raycast = () => {};
      child.add(overlay);
    }
    if (overlay) overlay.visible = settings.wireOverlay && mode !== 'wire';
  });
}

function applySettingsAll() {
  for (const vp of activeViewports()) {
    for (const item of vp.items.values()) if (item.object) applySettings(item.object);
  }
}

// ---------------------------------------------------------------- scene frame (up axis, focus, helpers)
function worldQuaternion() {
  const up = new THREE.Vector3(...state.up).normalize();
  if (settings.flipUp) up.negate();
  return new THREE.Quaternion().setFromUnitVectors(up, Y_UP);
}

function cameraAxes(cam) {
  const R = cam.rotation;
  return {
    position: new THREE.Vector3(...cam.position),
    right: new THREE.Vector3(R[0][0], R[1][0], R[2][0]),
    down: new THREE.Vector3(R[0][1], R[1][1], R[2][1]),
    forward: new THREE.Vector3(R[0][2], R[1][2], R[2][2]),
  };
}

// The point closest to every training camera's optical axis: the statue in an orbit capture.
function cameraFocus(cameras) {
  if (!cameras.length) return null;
  const A = new THREE.Matrix3().set(0, 0, 0, 0, 0, 0, 0, 0, 0);
  const b = new THREE.Vector3();
  const mean = new THREE.Vector3();
  for (const cam of cameras) {
    const {position, forward} = cameraAxes(cam);
    const d = forward.clone().normalize();
    const M = new THREE.Matrix3().set(
      1 - d.x * d.x, -d.x * d.y, -d.x * d.z,
      -d.y * d.x, 1 - d.y * d.y, -d.y * d.z,
      -d.z * d.x, -d.z * d.y, 1 - d.z * d.z);
    for (let i = 0; i < 9; i++) A.elements[i] += M.elements[i];
    b.add(position.clone().applyMatrix3(M));
    mean.add(position);
  }
  mean.divideScalar(cameras.length);
  const distances = cameras.map(cam => new THREE.Vector3(...cam.position).distanceTo(mean)).sort((x, y) => x - y);
  const spread = distances[Math.floor(distances.length / 2)] || 1;
  let focus = null;
  if (cameras.length >= 2 && Math.abs(A.determinant()) > 1e-9) {
    focus = b.applyMatrix3(A.clone().invert());
    const inFront = cameras.filter(cam => {
      const {position, forward} = cameraAxes(cam);
      return focus.clone().sub(position).dot(forward) > 0;
    }).length;
    if (inFront < cameras.length * 0.6 || focus.distanceTo(mean) > spread * 20) focus = null;
  }
  if (!focus) {  // forward-facing capture: look ahead of the mean camera
    const forward = cameras.reduce((sum, cam) => sum.add(cameraAxes(cam).forward), new THREE.Vector3()).normalize();
    focus = mean.clone().addScaledVector(forward, spread * 2 || 1);
  }
  const scale = cameras.map(cam => new THREE.Vector3(...cam.position).distanceTo(focus)).sort((x, y) => x - y);
  return {focus, scale: scale[Math.floor(scale.length / 2)] || 1};
}

function toAligned(local) {
  return local.clone().applyQuaternion(worldQuaternion());
}

function setupFrame() {
  const q = worldQuaternion();
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) {
    vp.world.quaternion.copy(q);
    vp.world.updateMatrixWorld(true);
  }
  const result = cameraFocus(state.cameras);
  if (result) {
    state.focusLocal.copy(result.focus);
    state.scale = result.scale;
  }
  camera.near = state.scale * 0.002;
  camera.far = state.scale * 400;
  camera.updateProjectionMatrix();
  buildHelpers();
  computeHome();
  $('upNote').textContent = state.cameras.length
    ? `Arah atas dihitung dari ${state.cameras.length} kamera training (cameras.json).`
    : 'cameras.json tidak ditemukan; arah atas memakai konvensi COLMAP (-Y).';
}

function computeHome() {
  const target = toAligned(state.focusLocal);
  let position;
  if (state.cameras.length) {
    position = toAligned(cameraAxes(state.cameras[0]).position);
  } else {
    position = target.clone().add(new THREE.Vector3(0, state.scale * 0.4, state.scale * 1.6));
  }
  state.home = {position, target, fov: settings.fov};
}

function goHome() {
  if (!state.home) return;
  setMode('orbit', false);
  camera.position.copy(state.home.position);
  controls.target.copy(state.home.target);
  camera.lookAt(controls.target);
  state.camIndex = -1;
  $('camSelect').value = '';
  controls.update();
}

let frustumGeometry = null;
function buildFrustums() {
  frustumGeometry?.dispose();
  frustumGeometry = null;
  if (!state.cameras.length) return null;
  const size = state.scale * 0.06;
  const positions = [];
  for (const cam of state.cameras) {
    const {position: p, right, down, forward} = cameraAxes(cam);
    const halfW = size * cam.width / (2 * cam.fy), halfH = size * cam.height / (2 * cam.fy);
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => p.clone()
      .addScaledVector(forward, size).addScaledVector(right, sx * halfW).addScaledVector(down, sy * halfH));
    for (let i = 0; i < 4; i++) {
      positions.push(...p.toArray(), ...corners[i].toArray());
      positions.push(...corners[i].toArray(), ...corners[(i + 1) % 4].toArray());
    }
  }
  frustumGeometry = new THREE.BufferGeometry();
  frustumGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  return frustumGeometry;
}

function buildHelpers() {
  const frustums = buildFrustums();
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) buildViewportHelpers(vp, frustums);
}

function buildViewportHelpers(vp, frustums) {
  for (const group of [vp.helpers, vp.worldHelpers]) {
    for (const child of [...group.children]) {
      group.remove(child);
      if (child.geometry !== frustumGeometry) child.geometry?.dispose();
      child.material?.dispose?.();
    }
  }
  const target = toAligned(state.focusLocal);
  // Opaque on purpose: a transparent grid is drawn after the splats and shows through them.
  const grid = new THREE.GridHelper(state.scale * 4, 24, 0x4a4440, 0x2a2725);
  grid.position.set(target.x, state.floorY ?? target.y - state.scale * 0.35, target.z);
  grid.name = 'grid';
  grid.visible = settings.grid;
  vp.helpers.add(grid);
  const axes = new THREE.AxesHelper(state.scale * 0.3);
  axes.position.copy(state.focusLocal);
  axes.name = 'axes';
  axes.visible = settings.axes;
  vp.worldHelpers.add(axes);
  if (frustums) {
    const lines = new THREE.LineSegments(frustums, new THREE.LineBasicMaterial({color: 0xde5a47, transparent: true, opacity: 0.8}));
    lines.name = 'cams';
    lines.visible = settings.cams;
    lines.raycast = () => {};
    vp.worldHelpers.add(lines);
  }
}

function updateHelperVisibility() {
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) {
    vp.scene.getObjectByName('grid') && (vp.scene.getObjectByName('grid').visible = settings.grid);
    vp.scene.getObjectByName('axes') && (vp.scene.getObjectByName('axes').visible = settings.axes);
    vp.scene.getObjectByName('cams') && (vp.scene.getObjectByName('cams').visible = settings.cams);
  }
}

// Robust extent of loaded content near the focus: ignores far floaters that 3DGS always has.
function robustBounds(objects) {
  const samples = [];
  const limit = 150000;
  const target = toAligned(state.focusLocal);
  const radius = state.scale * (state.cameras.length ? 1.2 : 1e9);
  const point = new THREE.Vector3();
  for (const object of objects) {
    object.updateMatrixWorld(true);
    if (object instanceof SplatMesh) {
      const total = object.userData.count || 1;
      const step = Math.max(1, Math.floor(total / limit));
      object.forEachSplat((index, center) => {
        if (index % step) return;
        point.copy(center).applyMatrix4(object.matrixWorld);
        if (point.distanceTo(target) < radius) samples.push(point.x, point.y, point.z);
      });
      continue;
    }
    object.traverse(child => {
      if (!(child.isMesh || child.isPoints) || child.userData.isOverlay) return;
      const position = child.geometry.getAttribute('position');
      const step = Math.max(1, Math.floor(position.count / limit));
      for (let i = 0; i < position.count; i += step) {
        point.fromBufferAttribute(position, i).applyMatrix4(child.matrixWorld);
        if (point.distanceTo(target) < radius) samples.push(point.x, point.y, point.z);
      }
    });
  }
  if (samples.length < 30) return null;
  const n = samples.length / 3;
  const axis = k => {
    const values = new Float32Array(n);
    for (let i = 0; i < n; i++) values[i] = samples[i * 3 + k];
    values.sort();
    // Without cameras the whole scene (background, floaters) is sampled: keep only its dense core.
    const tail = state.cameras.length ? 0.02 : 0.08;
    return [values[Math.floor(n * tail)], values[Math.floor(n * (1 - tail))]];
  };
  const [x, y, z] = [axis(0), axis(1), axis(2)];
  return new THREE.Box3(new THREE.Vector3(x[0], y[0], z[0]), new THREE.Vector3(x[1], y[1], z[1]));
}

function frameBox(box) {
  const center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, state.scale * 0.05);
  const vertical = THREE.MathUtils.degToRad(camera.fov);
  const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * camera.aspect);
  const distance = radius / Math.sin(Math.min(vertical, horizontal) / 2) * (state.cameras.length ? 1.05 : 1.35);
  const direction = camera.position.clone().sub(controls.target).normalize();
  if (!Number.isFinite(direction.x) || direction.lengthSq() === 0) direction.set(0, 0.3, 1).normalize();
  setMode('orbit', false);
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(direction, distance);
  controls.update();
}

function focusContent() {
  const box = robustBounds(activeViewports().flatMap(vp => vp.visibleObjects()));
  if (box) frameBox(box);
  else goHome();
}

let floorPlaced = false;
function onFirstObject(vp, object) {
  if (floorPlaced) return;
  const box = robustBounds([object]);
  if (!box) return;
  floorPlaced = true;
  state.floorY = box.min.y;
  if (!state.cameras.length) {
    state.focusLocal.copy(box.getCenter(new THREE.Vector3()).applyQuaternion(worldQuaternion().invert()));
    state.scale = box.getSize(new THREE.Vector3()).length() || 1;
    camera.near = state.scale * 0.002;
    camera.far = state.scale * 400;
    camera.updateProjectionMatrix();
    computeHome();
    frameBox(box);
  }
  buildHelpers();
}

// ---------------------------------------------------------------- training cameras
function goToCamera(index) {
  if (!state.cameras.length) return;
  index = (index + state.cameras.length) % state.cameras.length;
  state.camIndex = index;
  const cam = state.cameras[index];
  const {position, right, down, forward} = cameraAxes(cam);
  const basis = new THREE.Matrix4().makeBasis(right, down.clone().negate(), forward.clone().negate()).setPosition(position);
  basis.premultiply(new THREE.Matrix4().makeRotationFromQuaternion(worldQuaternion()));
  const scale = new THREE.Vector3();
  basis.decompose(camera.position, camera.quaternion, scale);
  setFov(THREE.MathUtils.radToDeg(2 * Math.atan(cam.height / (2 * cam.fy))));
  const look = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const focus = toAligned(state.focusLocal);
  const distance = Math.max(focus.clone().sub(camera.position).dot(look), state.scale * 0.1);
  setMode('orbit', false);
  controls.target.copy(camera.position).addScaledVector(look, distance);
  controls.update();
  $('camSelect').value = String(index);
}

function fillCameraSelect() {
  const select = $('camSelect');
  select.innerHTML = `<option value="">${state.cameras.length ? `Kamera training (${state.cameras.length})` : 'Tidak ada kamera'}</option>`
    + state.cameras.map((cam, i) => `<option value="${i}">${i + 1} · ${esc(cam.name)}</option>`).join('');
  for (const id of ['camSelect', 'camPrev', 'camNext']) $(id).disabled = !state.cameras.length;
}

// ---------------------------------------------------------------- modes
function setMode(mode, announce = true) {
  if (mode === state.mode) return;
  const look = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  if (mode === 'fly') {
    state.orbitDistance = camera.position.distanceTo(controls.target);
    controls.target.copy(camera.position).addScaledVector(look, state.scale * 0.01);
    controls.enableZoom = false;
  } else {
    controls.target.copy(camera.position).addScaledVector(look, state.orbitDistance || state.scale);
    controls.enableZoom = true;
  }
  state.mode = mode;
  applySensitivity();
  $('toolOrbit').classList.toggle('active', mode === 'orbit');
  $('toolFly').classList.toggle('active', mode === 'fly');
  if (announce) $('hint').innerHTML = mode === 'fly'
    ? 'Drag: lihat sekeliling · <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> bergerak · <kbd>Q</kbd><kbd>E</kbd> turun/naik · Scroll: maju/mundur'
    : 'Kiri: putar · Kanan: geser · Scroll: zoom · Klik ganda: titik pusat · <kbd>H</kbd> bantuan';
}

function setFov(fov) {
  settings.fov = Math.round(THREE.MathUtils.clamp(fov, 20, 110));
  camera.fov = settings.fov;
  camera.updateProjectionMatrix();
  $('fovRange').value = settings.fov;
  $('fovOut').textContent = `${settings.fov}°`;
}

async function setCompare(on) {
  state.compare = on;
  document.body.classList.toggle('compare', on);
  $('compareBtn').classList.toggle('active', on);
  if (on && !viewports.B) {
    viewports.B = new Viewport('B', $('vpB'));
    viewports.B.world.quaternion.copy(worldQuaternion());
    buildViewportHelpers(viewports.B, frustumGeometry);
    viewports.B.scene.background = new THREE.Color(settings.bg);
    const pick = defaultAsset('B');
    if (pick) viewports.B.setWanted(pick, true);
  }
  if (!on && viewports.B) {  // free GPU memory of the hidden panel
    viewports.B.dispose();
    viewports.B = null;
  }
  refreshAssetUi();
}

// ---------------------------------------------------------------- assets UI
const kindLabel = {gaussian: 'Gaussian', mesh: 'Mesh', points: 'Point cloud'};

function prettyName(asset) {
  const name = asset.name || '';
  let match;
  if ((match = name.match(/iteration_(\d+)\/point_cloud\.ply$/))) return `Gaussian iterasi ${Number(match[1]).toLocaleString('id-ID')}`;
  if (/refined_ply\//.test(name)) return 'Gaussian refined';
  if (/textured_mesh\/.*\.obj$/.test(name)) return 'Mesh bertekstur (OBJ)';
  if (/surface\/refined_surface\.ply$/.test(name)) return 'Mesh refined (surface)';
  if (/object_mesh\/object\.ply$/.test(name)) return 'Mesh fokus patung';
  if (/^mesh\//.test(name) && asset.method === 'SuGaR') return 'Mesh coarse';
  if (/fuse_post\.ply$/.test(name)) return 'Mesh TSDF (post)';
  if (/fuse\.ply$/.test(name)) return 'Mesh TSDF';
  if (/recon_post\.ply$/.test(name)) return 'Mesh rekonstruksi (post)';
  if (/crop\/.*\.ply$/.test(name)) return 'Gaussian crop';
  if (/geometry\//.test(name)) return `Geometri: ${name.split('/').pop()}`;
  return name.split('/').slice(-2).join('/');
}

function formatCount(n) {
  if (!n) return '';
  if (n >= 1e6) return `${(n / 1e6).toLocaleString('id-ID', {maximumFractionDigits: 2})} jt`;
  if (n >= 1e3) return `${(n / 1e3).toLocaleString('id-ID', {maximumFractionDigits: 0})} rb`;
  return n.toLocaleString('id-ID');
}

function formatSize(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toLocaleString('id-ID', {maximumFractionDigits: 2})} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toLocaleString('id-ID', {maximumFractionDigits: 0})} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function assetMeta(asset) {
  const parts = [kindLabel[asset.kind] || asset.kind];
  if (asset.kind === 'gaussian' && asset.count) parts.push(`${formatCount(asset.count)} splat`);
  if (asset.kind === 'mesh' && asset.faces) parts.push(`${formatCount(asset.faces)} face`);
  if (asset.kind === 'points' && asset.count) parts.push(`${formatCount(asset.count)} titik`);
  parts.push(formatSize(asset.size));
  return parts.join(' · ');
}

function allAssets() {
  return [...state.assets, ...state.localAssets];
}

function groupKey(asset) {
  return asset.local ? 'local' : `${asset.experiment}|${asset.method}`;
}

function renderAssetTree() {
  const groups = new Map();
  for (const asset of allAssets()) {
    const key = groupKey(asset);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(asset);
  }
  $('assetCount').textContent = allAssets().length ? `${allAssets().length} aset` : '';
  if (!groups.size) {
    $('assetTree').innerHTML = `<div class="empty">Belum ada hasil 3D untuk patung ini di <code>outputs/</code>.<br><br>
      Jalankan training 3DGS/SuGaR dari dashboard, atau seret file <code>.ply</code>, <code>.obj</code>, atau <code>.spz</code> ke viewer.</div>`;
    return;
  }
  $('assetTree').innerHTML = [...groups.entries()].map(([key, assets]) => {
    const first = assets[0];
    const title = first.local ? 'File lokal' : first.method;
    const tag = first.local ? '' : first.experiment === 'scaffold_anchor' ? 'Ablasi Scaffold' : 'Baseline';
    const open = state.openGroups.has(key) || (!state.openGroups.size && first.experiment !== 'scaffold_anchor');
    return `<details class="group" data-key="${esc(key)}" ${open ? 'open' : ''}>
      <summary><svg class="icon chev"><use href="#i-chev"/></svg>${esc(title)}<span class="tag">${esc(tag)}</span></summary>
      ${assets.map(asset => `<div class="asset" data-id="${esc(asset.id)}">
        <span class="dot ${esc(asset.kind)}"></span>
        <div class="name"><div class="title" title="${esc(asset.name)}">${asset.primary ? '<span class="star" title="Hasil akhir pipeline">★</span>' : ''}${esc(prettyName(asset))}</div>
        <div class="meta" title="${esc(asset.name)}">${esc(assetMeta(asset))}</div></div>
        <div class="toggles"><button class="eye a" data-vp="A" title="Tampilkan di panel A"><svg class="icon"><use href="#i-eye"/></svg><span class="lbl">A</span></button><button class="eye b" data-vp="B" title="Tampilkan di panel B"><span class="lbl">B</span></button></div>
      </div>`).join('')}
    </details>`;
  }).join('');
  refreshAssetUi();
}

function refreshAssetUi() {
  for (const row of document.querySelectorAll('.asset[data-id]')) {
    for (const button of row.querySelectorAll('.eye')) {
      const vp = viewports[button.dataset.vp];
      const id = row.dataset.id;
      button.classList.toggle('on', Boolean(vp?.wanted.has(id)));
      button.classList.toggle('loading', vp?.items.get(id)?.status === 'loading');
    }
  }
  for (const key of ['A', 'B']) {
    const vp = viewports[key];
    const names = vp ? allAssets().filter(a => vp.wanted.has(a.id)).map(a => `${a.method || 'Lokal'} · ${prettyName(a)}`) : [];
    $(`label${key}`).textContent = `${key}${names.length ? ': ' + names.join(' + ') : ': (kosong)'}`;
  }
}

$('assetTree').addEventListener('click', event => {
  const button = event.target.closest('.eye');
  if (!button) return;
  const id = button.closest('.asset').dataset.id;
  const asset = allAssets().find(a => a.id === id);
  const vp = viewports[button.dataset.vp];
  if (asset && vp) vp.setWanted(asset, !vp.wanted.has(id));
});
$('assetTree').addEventListener('toggle', event => {
  const details = event.target;
  if (!details.matches?.('details.group')) return;
  if (!state.openGroups.size) document.querySelectorAll('details.group[open]').forEach(d => state.openGroups.add(d.dataset.key));
  if (details.open) state.openGroups.add(details.dataset.key);
  else state.openGroups.delete(details.dataset.key);
}, true);

function defaultAsset(key) {
  const assets = state.assets.filter(a => a.experiment === 'baseline');
  const find = test => assets.find(test);
  if (key === 'A') {
    return find(a => a.method === '3DGS' && a.kind === 'gaussian' && a.primary)
      || find(a => a.kind === 'gaussian' && a.primary) || find(a => a.primary) || allAssets()[0] || null;
  }
  const inA = viewports.A.wanted;
  return find(a => a.method === 'SuGaR' && a.kind === 'mesh' && a.format === 'obj' && a.primary)
    || find(a => a.method === 'SuGaR' && a.kind === 'mesh' && a.primary)
    || find(a => a.kind === 'mesh' && a.primary && !inA.has(a.id))
    || find(a => a.primary && !inA.has(a.id)) || null;
}

// ---------------------------------------------------------------- progress & toast
function addProgress(key, asset) {
  const element = document.createElement('div');
  element.className = 'load';
  element.innerHTML = `<div class="row"><span>${esc(prettyName(asset))}</span><span class="pct">0%</span></div><div class="bar"><i></i></div>`;
  $(`loads${key}`).append(element);
  const pct = element.querySelector('.pct'), bar = element.querySelector('.bar'), fill = bar.querySelector('i');
  return {
    update(loaded, total) {
      if (loaded < 0) {
        pct.textContent = 'memproses…';
        bar.classList.add('indeterminate');
        return;
      }
      if (total > 0) {
        const value = Math.min(100, Math.round(loaded / total * 100));
        pct.textContent = value >= 100 ? 'memproses…' : `${value}% · ${formatSize(loaded)}`;
        fill.style.width = `${value}%`;
        bar.classList.toggle('indeterminate', value >= 100);
      } else {
        pct.textContent = formatSize(loaded);
        bar.classList.add('indeterminate');
      }
    },
    done() { element.remove(); },
  };
}

let toastTimer = 0;
function toast(message) {
  const element = $('toast');
  element.textContent = message;
  element.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove('show'), 6000);
}

// ---------------------------------------------------------------- scene loading
async function api(path) {
  const response = await fetch(path, {credentials: 'same-origin'});
  if (response.status === 401) {
    location.href = '/';
    throw new Error('Login diperlukan.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

async function loadScenes() {
  const scenes = await api('/api/viewer/scenes');
  const byClass = new Map();
  for (const scene of scenes) {
    if (!byClass.has(scene.class_name)) byClass.set(scene.class_name, []);
    byClass.get(scene.class_name).push(scene);
  }
  $('sceneSelect').innerHTML = [...byClass.entries()].map(([cls, items]) => `<optgroup label="${esc(cls === 'TanksAndTemples' ? 'Tanks & Temples' : cls)}">${
    items.map(s => `<option value="${esc(s.class_name)}/${esc(s.model_id)}">${esc(s.display_name)} (${esc(s.model_id)}) ${
      s.methods.length ? '· ' + esc(s.methods.join(', ')) : '· belum ada hasil'}</option>`).join('')}</optgroup>`).join('');
  return scenes;
}

async function openScene(cls, mdl) {
  state.generation += 1;
  const generation = state.generation;
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) vp.clear();
  state.assets = [];
  state.cameras = [];
  state.openGroups.clear();
  state.floorY = undefined;
  state.focusLocal.set(0, 0, 0);
  state.scale = 1;
  floorPlaced = false;
  renderAssetTree();
  $('sceneSelect').value = `${cls}/${mdl}`;
  const url = new URL(location.href);
  url.searchParams.set('class', cls);
  url.searchParams.set('model', mdl);
  history.replaceState(null, '', url);
  let data;
  try {
    data = await api(`/api/viewer/assets/${encodeURIComponent(cls)}/${encodeURIComponent(mdl)}`);
  } catch (error) {
    toast(`Daftar aset tidak dapat dimuat: ${error.message}`);
    return;
  }
  if (generation !== state.generation) return;
  state.scene = data;
  state.assets = data.assets.map(asset => ({...asset}));
  state.cameras = data.cameras || [];
  state.up = data.up || [0, -1, 0];
  document.title = `${data.display_name} · Viewer 3D · Togog Lab`;
  fillCameraSelect();
  setupFrame();
  goHome();
  renderAssetTree();
  const a = defaultAsset('A');
  if (a) viewports.A.setWanted(a, true);
  if (state.compare && viewports.B) {
    const b = defaultAsset('B');
    if (b) viewports.B.setWanted(b, true);
  }
}

$('sceneSelect').addEventListener('change', event => {
  const [cls, mdl] = event.target.value.split('/');
  event.target.blur();  // keep WASD/F/R shortcuts working right after switching statues
  openScene(cls, mdl);
});

// ---------------------------------------------------------------- local files (drag & drop)
let localCounter = 0;
// cameras.json from a 3DGS output folder (COLMAP frame): gives up direction, focus and training views.
async function loadCamerasJson(file) {
  let raw;
  try {
    raw = JSON.parse(await file.text());
  } catch {
    toast(`${file.name} bukan JSON yang valid.`);
    return;
  }
  const cameras = (Array.isArray(raw) ? raw : []).filter(item => Array.isArray(item?.position)
    && Array.isArray(item?.rotation) && item.rotation.length === 3 && item.fy && item.width && item.height)
    .map(item => ({name: String(item.img_name ?? item.id ?? ''), position: item.position.map(Number),
      rotation: item.rotation.map(row => row.map(Number)), width: Number(item.width), height: Number(item.height), fy: Number(item.fy)}))
    .sort((a, b) => a.name.localeCompare(b.name));
  if (!cameras.length) {
    toast(`${file.name} tidak berisi kamera 3DGS (position, rotation, fy).`);
    return;
  }
  const up = new THREE.Vector3();
  for (const cam of cameras) up.sub(cameraAxes(cam).down);
  const step = Math.max(1, Math.ceil(cameras.length / 400));
  state.cameras = cameras.filter((_, index) => index % step === 0);
  state.up = up.lengthSq() > 1e-12 ? up.normalize().toArray() : [0, -1, 0];
  fillCameraSelect();
  floorPlaced = false;
  state.floorY = undefined;
  setupFrame();
  const loaded = viewports.A.visibleObjects()[0];
  if (loaded) onFirstObject(viewports.A, loaded);
  goHome();
  toast(`${cameras.length} kamera training dimuat dari ${file.name}: arah atas dan titik pusat sudah disesuaikan.`);
}

async function addLocalFiles(files) {
  const added = [];
  // cameras.json first, so models dropped together with it are framed with the right orientation.
  files = [...files].sort((a, b) => Number(!a.name.toLowerCase().endsWith('.json')) - Number(!b.name.toLowerCase().endsWith('.json')));
  for (const file of files) {
    const format = file.name.split('.').pop().toLowerCase();
    if (format === 'json') {
      await loadCamerasJson(file);
      continue;
    }
    if (!['ply', 'obj', 'spz', 'splat', 'ksplat'].includes(format)) {
      toast(`Format tidak didukung: ${file.name}`);
      continue;
    }
    let kind = format === 'obj' ? 'mesh' : 'gaussian', count = null, faces = null;
    if (format === 'ply') {
      const header = await readPlyHeader(file);
      if (!header) {
        toast(`${file.name} bukan file PLY yang valid.`);
        continue;
      }
      ({kind, count, faces} = header);
    }
    const asset = {id: `local:${++localCounter}`, local: true, file, name: file.name, format, kind, count, faces,
      size: file.size, primary: false, method: 'Lokal'};
    state.localAssets.push(asset);
    added.push(asset);
  }
  if (!added.length) return;
  state.openGroups.add('local');
  renderAssetTree();
  for (const asset of added) viewports.A.setWanted(asset, true);
}

async function readPlyHeader(file) {
  const text = new TextDecoder('ascii').decode(await file.slice(0, 65536).arrayBuffer());
  if (!text.startsWith('ply') || !text.includes('end_header')) return null;
  const elements = {};
  let current = null;
  for (const line of text.slice(0, text.indexOf('end_header')).split(/\r?\n/)) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'element' && parts.length >= 3) {
      current = parts[1];
      elements[current] = {count: Number(parts[2]), props: []};
    } else if (parts[0] === 'property' && current) {
      elements[current].props.push(parts[parts.length - 1]);
    }
  }
  const vertex = elements.vertex || {count: 0, props: []};
  const props = new Set(vertex.props);
  if (elements.chunk || (props.has('opacity') && (props.has('scale_0') || props.has('f_dc_0')))) {
    return {kind: 'gaussian', count: vertex.count, faces: null};
  }
  const faces = elements.face?.count || 0;
  return {kind: faces ? 'mesh' : 'points', count: vertex.count, faces};
}

$('openFileBtn').addEventListener('click', () => $('fileInput').click());
$('fileInput').addEventListener('change', event => {
  addLocalFiles([...event.target.files]);
  event.target.value = '';
});
let dragDepth = 0;
window.addEventListener('dragenter', event => {
  if (!event.dataTransfer?.types.includes('Files')) return;
  dragDepth += 1;
  document.body.classList.add('dragging');
});
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) document.body.classList.remove('dragging');
});
window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('drop', event => {
  event.preventDefault();
  dragDepth = 0;
  document.body.classList.remove('dragging');
  if (event.dataTransfer?.files?.length) addLocalFiles([...event.dataTransfer.files]);
});

// ---------------------------------------------------------------- input: keyboard, wheel, double-click
const keys = new Set();
const typing = () => ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)
  && document.activeElement.type !== 'range' && document.activeElement.type !== 'checkbox';

window.addEventListener('keydown', event => {
  if (typing() || event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if ('wasdqe'.includes(key) && key.length === 1) {
    keys.add(key);
    return;
  }
  if (event.key === 'ArrowUp' || event.key === 'ArrowDown' || event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    keys.add(event.key);
    event.preventDefault();
    return;
  }
  if (event.shiftKey && event.key === 'Shift') return;
  const actions = {
    f: focusContent, r: goHome, h: () => $('help').classList.toggle('show'), '?': () => $('help').classList.toggle('show'),
    c: () => setCompare(!state.compare), p: () => { screenshotRequested = true; },
    '[': () => goToCamera(state.camIndex - 1), ']': () => goToCamera(state.camIndex + 1),
    1: () => setMeshMode('color'), 2: () => setMeshMode('shaded'), 3: () => setMeshMode('wire'), 4: () => setMeshMode('normal'),
    escape: () => { $('help').classList.remove('show'); toggleSettings(false); },
    t: () => toggleSettings(),
  };
  if (actions[key]) {
    actions[key]();
    event.preventDefault();
  }
});
window.addEventListener('keyup', event => {
  keys.delete(event.key.toLowerCase());
  keys.delete(event.key);
});
window.addEventListener('blur', () => keys.clear());

const moveVector = new THREE.Vector3();
function handleMovement(dt) {
  if (!keys.size) return;
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
  moveVector.set(0, 0, 0);
  if (keys.has('w') || keys.has('ArrowUp')) moveVector.add(forward);
  if (keys.has('s') || keys.has('ArrowDown')) moveVector.sub(forward);
  if (keys.has('d') || keys.has('ArrowRight')) moveVector.add(right);
  if (keys.has('a') || keys.has('ArrowLeft')) moveVector.sub(right);
  if (keys.has('e')) moveVector.add(Y_UP);
  if (keys.has('q')) moveVector.sub(Y_UP);
  if (!moveVector.lengthSq()) return;
  const speed = state.scale * 0.5 * sensitivity.move * (shiftHeld ? 4 : 1) * dt;
  moveVector.normalize().multiplyScalar(speed);
  camera.position.add(moveVector);
  controls.target.add(moveVector);
}
let shiftHeld = false;
window.addEventListener('keydown', event => { shiftHeld = event.shiftKey; });
window.addEventListener('keyup', event => { shiftHeld = event.shiftKey; });

$('viewports').addEventListener('wheel', event => {
  if (state.mode !== 'fly') return;
  event.preventDefault();
  const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  const step = -Math.sign(event.deltaY) * state.scale * 0.04 * sensitivity.zoom * (event.shiftKey ? 4 : 1);
  camera.position.addScaledVector(forward, step);
  controls.target.addScaledVector(forward, step);
}, {passive: false});

$('viewports').addEventListener('dblclick', event => {
  const vp = activeViewports().find(v => v.element.contains(event.target)) || viewports.A;
  const rect = vp.element.getBoundingClientRect();
  const ndc = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = state.scale * 0.01;
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects(vp.visibleObjects(), true).sort((a, b) => a.distance - b.distance);
  if (!hits.length) return;
  if (state.mode === 'fly') setMode('orbit');
  controls.target.copy(hits[0].point);
  controls.update();
});

// ---------------------------------------------------------------- settings panel
function setMeshMode(mode) {
  settings.meshMode = mode;
  for (const button of $('meshMode').querySelectorAll('button')) button.classList.toggle('on', button.dataset.v === mode);
  applySettingsAll();
}
$('meshMode').addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button) setMeshMode(button.dataset.v);
});
$('shRange').addEventListener('input', event => {
  settings.sh = Number(event.target.value);
  $('shOut').textContent = settings.sh;
  applySettingsAll();
});
$('opRange').addEventListener('input', event => {
  settings.opacity = Number(event.target.value);
  $('opOut').textContent = `${Math.round(settings.opacity * 100)}%`;
  applySettingsAll();
});
$('ptRange').addEventListener('input', event => {
  settings.pointSize = Number(event.target.value);
  $('ptOut').textContent = `${settings.pointSize} px`;
  applySettingsAll();
});
$('doubleSide').addEventListener('change', event => { settings.doubleSide = event.target.checked; applySettingsAll(); });
$('wireOverlay').addEventListener('change', event => { settings.wireOverlay = event.target.checked; applySettingsAll(); });
$('fovRange').addEventListener('input', event => setFov(Number(event.target.value)));
$('showGrid').addEventListener('change', event => { settings.grid = event.target.checked; updateHelperVisibility(); });
$('showAxes').addEventListener('change', event => { settings.axes = event.target.checked; updateHelperVisibility(); });
$('showCams').addEventListener('change', event => { settings.cams = event.target.checked; updateHelperVisibility(); });
$('flipUp').addEventListener('change', event => {
  settings.flipUp = event.target.checked;
  floorPlaced = false;
  state.floorY = undefined;
  setupFrame();
  const loaded = viewports.A.visibleObjects()[0];
  if (loaded) onFirstObject(viewports.A, loaded);
  goHome();
});
$('bgSwatches').addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  settings.bg = button.dataset.v;
  for (const b of $('bgSwatches').querySelectorAll('button')) b.classList.toggle('on', b === button);
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) vp.scene.background = new THREE.Color(settings.bg);
});

// ---------------------------------------------------------------- toolbar
$('toolOrbit').addEventListener('click', () => setMode('orbit'));
$('toolFly').addEventListener('click', () => setMode('fly'));
$('toolFocus').addEventListener('click', focusContent);
$('toolReset').addEventListener('click', goHome);
$('camPrev').addEventListener('click', () => goToCamera(state.camIndex - 1));
$('camNext').addEventListener('click', () => goToCamera(state.camIndex + 1));
$('camSelect').addEventListener('change', event => {
  if (event.target.value !== '') goToCamera(Number(event.target.value));
  event.target.blur();
});
$('toolShot').addEventListener('click', () => { screenshotRequested = true; });
$('toolFull').addEventListener('click', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $('stage').requestFullscreen?.();
});
$('compareBtn').addEventListener('click', () => setCompare(!state.compare));

// ---------------------------------------------------------------- sensitivity sliders
const sensitivityInputs = {rotate: 'sensRotate', pan: 'sensPan', zoom: 'sensZoom', move: 'sensMove'};
function showSensitivity() {
  for (const [key, id] of Object.entries(sensitivityInputs)) {
    $(id).value = sensitivity[key];
    $(`${id}Out`).textContent = `${Math.round(sensitivity[key] * 100)}%`;
  }
}
for (const [key, id] of Object.entries(sensitivityInputs)) {
  $(id).addEventListener('input', event => {
    sensitivity[key] = Number(event.target.value);
    $(`${id}Out`).textContent = `${Math.round(sensitivity[key] * 100)}%`;
    applySensitivity();
    localStorage.setItem(SENSITIVITY_KEY, JSON.stringify(sensitivity));
  });
}
$('sensReset').addEventListener('click', () => {
  Object.assign(sensitivity, SENSITIVITY_DEFAULTS);
  localStorage.removeItem(SENSITIVITY_KEY);
  showSensitivity();
  applySensitivity();
});
showSensitivity();
applySensitivity();

// ---------------------------------------------------------------- render quality
function setQuality(value) {
  quality = value;
  localStorage.setItem(QUALITY_KEY, value);
  for (const button of $('qualityMode').querySelectorAll('button')) button.classList.toggle('on', button.dataset.v === value);
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) {
    vp.renderer.setPixelRatio(renderPixelRatio());
    vp.size = [0, 0];   // force resize() to rebuild the drawing buffer
  }
}
$('qualityMode').addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button) setQuality(button.dataset.v);
});
setQuality(quality);

// ---------------------------------------------------------------- floating panels
function toggleSettings(force) {
  const open = $('settingsPanel').classList.toggle('open', force);
  $('settingsBtn').classList.toggle('active', open);
}
$('scenePanelHead').addEventListener('click', () => $('scenePanel').classList.toggle('collapsed'));
$('settingsBtn').addEventListener('click', () => toggleSettings());
$('settingsClose').addEventListener('click', () => toggleSettings(false));
$('railFocus').addEventListener('click', focusContent);
for (const [button, box] of [['railGrid', 'showGrid'], ['railAxes', 'showAxes'], ['railCams', 'showCams']]) {
  const sync = () => $(button).classList.toggle('active', $(box).checked);
  $(button).addEventListener('click', () => $(box).click());
  $(box).addEventListener('change', sync);
  sync();
}
$('helpBtn').addEventListener('click', () => $('help').classList.add('show'));
$('helpClose').addEventListener('click', () => $('help').classList.remove('show'));
$('help').addEventListener('click', event => { if (event.target === $('help')) $('help').classList.remove('show'); });

// ---------------------------------------------------------------- screenshot
let screenshotRequested = false;
function captureScreenshot() {
  const list = activeViewports();
  const canvases = list.map(vp => vp.renderer.domElement);
  const output = document.createElement('canvas');
  output.width = canvases.reduce((sum, c) => sum + c.width, 0) + (canvases.length - 1) * 4;
  output.height = Math.max(...canvases.map(c => c.height));
  const context = output.getContext('2d');
  context.fillStyle = '#33302e';
  context.fillRect(0, 0, output.width, output.height);
  let x = 0;
  for (const canvas of canvases) {
    context.drawImage(canvas, x, 0);   // same task as render(), so the drawing buffer is still intact
    x += canvas.width + 4;
  }
  const scene = state.scene ? `${state.scene.class_name}_${state.scene.model_id}` : 'viewer';
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  output.toBlob(blob => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `${scene}_${state.compare ? 'A-B_' : ''}${stamp}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  }, 'image/png');
}

// ---------------------------------------------------------------- render loop
let last = performance.now(), fps = 0, statsTimer = 0;
function updateStats(now) {
  if (now - statsTimer < 400) return;
  statsTimer = now;
  const rows = activeViewports().map(vp => {
    let splats = 0, triangles = 0, points = 0;
    for (const object of vp.visibleObjects()) {
      if (object.userData.kind === 'gaussian') splats += object.userData.count || 0;
      else if (object.userData.kind === 'mesh') triangles += object.userData.triangles || 0;
      else if (object.userData.kind === 'points') points += object.userData.count || 0;
    }
    const parts = [];
    if (splats) parts.push(`<b>${formatCount(splats)}</b> splat`);
    if (triangles) parts.push(`<b>${formatCount(triangles)}</b> segitiga`);
    if (points) parts.push(`<b>${formatCount(points)}</b> titik`);
    return (state.compare ? `${vp.key}: ` : '') + (parts.join(' · ') || '—');
  });
  $('stats').innerHTML = `<b>${Math.round(fps)}</b> fps<br>${rows.join('<br>')}`;
}

function updateClipping() {
  const distance = camera.position.distanceTo(controls.target);
  const near = Math.max(Math.min(distance * 0.01, state.scale * 0.002), state.scale * 1e-5);
  const far = Math.max(state.scale * 400, distance * 50);
  if (Math.abs(near / camera.near - 1) > 0.05 || Math.abs(far / camera.far - 1) > 0.05) {
    camera.near = near;
    camera.far = far;
    camera.updateProjectionMatrix();
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  fps = fps ? fps * 0.92 + (1 / Math.max(dt, 1e-3)) * 0.08 : 60;
  handleMovement(dt);
  controls.update();
  updateClipping();
  const list = activeViewports();
  const [width, height] = list[0].resize();
  for (const vp of list.slice(1)) vp.resize();
  if (width && height && Math.abs(camera.aspect - width / height) > 1e-4) {
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  for (const vp of list) {
    vp.light.position.copy(camera.position);
    vp.light.target.position.copy(controls.target);
    vp.renderer.render(vp.scene, camera);
  }
  if (screenshotRequested) {
    screenshotRequested = false;
    captureScreenshot();
  }
  updateStats(now);
}

// ---------------------------------------------------------------- start
(async function start() {
  requestAnimationFrame(frame);
  let scenes;
  try {
    scenes = await loadScenes();
  } catch (error) {
    toast(`Daftar patung tidak dapat dimuat: ${error.message}`);
    return;
  }
  const params = new URLSearchParams(location.search);
  const requested = scenes.find(s => s.class_name === params.get('class') && s.model_id === params.get('model'));
  const first = requested || scenes.find(s => s.methods.length) || scenes[0];
  if (first) openScene(first.class_name, first.model_id);
})();
