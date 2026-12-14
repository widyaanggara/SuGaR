// Viewer 3D Togog Lab: Gaussian splat (Spark) + mesh/point cloud (Three.js), SuperSplat-style.
// Two viewports (A | B) share one camera so 3DGS and SuGaR can be compared from the same view.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { MTLLoader } from 'three/addons/loaders/MTLLoader.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const Y_UP = new THREE.Vector3(0, 1, 0);

const settings = {sh: 3, opacity: 1, meshMode: 'solid', doubleSide: true, wireOverlay: false, pointSize: 2,
  bg: '#0d0c0c', fov: 60, grid: true, axes: false, cams: false, flipUp: false};
const state = {
  scene: null, assets: [], localAssets: [], cameras: [], up: [0, -1, 0],
  compare: false, mode: 'orbit', generation: 0, scale: 1,
  focusLocal: new THREE.Vector3(), home: null,
  userRotation: new THREE.Quaternion(), worldOffset: new THREE.Vector3(),   // manual straightening (rotate gizmo)
  orbitDistance: 1, camIndex: -1, openGroups: new Set(),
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
// Blender-like "Solid" look: a grey studio matcap. It needs no scene lights and costs one texture
// lookup per pixel, so it stays smooth on million-face meshes.
function studioMatcap() {
  const size = 256, canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d');
  const image = context.createImageData(size, size);
  const key = new THREE.Vector3(-0.45, 0.6, 0.66).normalize(), fill = new THREE.Vector3(0.6, -0.2, 0.77).normalize();
  const n = new THREE.Vector3(), half = new THREE.Vector3();
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = (x + 0.5) / size * 2 - 1, ny = 1 - (y + 0.5) / size * 2, r2 = nx * nx + ny * ny;
      n.set(nx, ny, Math.sqrt(Math.max(0, 1 - r2))).normalize();
      half.copy(key).add(new THREE.Vector3(0, 0, 1)).normalize();
      // Display-space grey like Blender's Solid view: ~0.65 facing the light, ~0.25 in shadow.
      const diffuse = 0.2 + 0.52 * Math.max(0, n.dot(key)) + 0.1 * Math.max(0, n.dot(fill));
      const rim = 0.05 * Math.pow(1 - n.z, 3);
      const spec = 0.06 * Math.pow(Math.max(0, n.dot(half)), 40);
      const value = Math.min(1, diffuse + rim + spec);
      const i = (y * size + x) * 4;
      image.data[i] = image.data[i + 1] = image.data[i + 2] = Math.round(255 * value);
      image.data[i + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

const surfaceOffset = {polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1};
const shared = {
  solid: new THREE.MeshMatcapMaterial({matcap: studioMatcap(), ...surfaceOffset}),
  // Wireframe mode: the surface only writes depth, so edges behind it stay hidden (no white blob).
  depthOnly: new THREE.MeshBasicMaterial({colorWrite: false, ...surfaceOffset}),
  wireLines: new THREE.LineBasicMaterial({color: 0xc8d0d6}),
  overlayLines: new THREE.LineBasicMaterial({color: 0x111111, transparent: true, opacity: 0.35}),
  untextured: new THREE.MeshStandardMaterial({color: 0xbdb6ae, roughness: 0.9, metalness: 0, ...surfaceOffset}),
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
      // Free it straight away (GPU + RAM) instead of only hiding it: keeping every asset that was
      // ever switched on is what filled the tab's memory and crashed it ("Aw, Snap!").
      this.wanted.delete(asset.id);
      this.unload(asset.id);
    }
    invalidate();
    refreshAssetUi();
  }

  unload(id) {
    const item = this.items.get(id);
    if (!item) return;
    this.items.delete(id);   // a load still running sees this and disposes its result
    if (item.object) {
      this.world.remove(item.object);
      disposeObject(item.object);
    }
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
      invalidate(2500);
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

const PLY_SIZES = {char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8};

// Rewrites a binary 2DGS PLY with an extra float scale_2 per vertex: log(1% of the smaller scale),
// so each flat surfel is drawn as a very thin 3D Gaussian.
function addSurfelThickness(buffer) {
  const src = new Uint8Array(buffer);
  const head = new TextDecoder('ascii').decode(src.subarray(0, Math.min(src.length, 65536)));
  const marker = head.indexOf('end_header');
  if (marker < 0) throw new Error('header PLY tidak valid');
  const headerEnd = head.indexOf('\n', marker) + 1;
  const lines = head.slice(0, headerEnd).split('\n').map(line => line.replace(/\r$/, ''));
  if (!lines.some(line => line.trim() === 'format binary_little_endian 1.0')) {
    throw new Error('PLY 2DGS harus binary little-endian');
  }
  let current = null, first = null, count = 0, stride = 0, lastProp = -1;
  const offsets = {};
  lines.forEach((line, index) => {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === 'element') {
      current = parts[1];
      if (first === null) first = current;
      if (current === 'vertex') count = Number(parts[2]);
    } else if (parts[0] === 'property' && current === 'vertex') {
      const size = PLY_SIZES[parts[1]];
      if (!size) throw new Error(`tipe properti PLY tidak didukung: ${line}`);
      offsets[parts[2]] = {offset: stride, type: parts[1]};
      stride += size;
      lastProp = index;
    }
  });
  if (first !== 'vertex' || !offsets.scale_0 || !offsets.scale_1
      || PLY_SIZES[offsets.scale_0.type] !== 4 || !offsets.scale_0.type.startsWith('float')) {
    throw new Error('struktur PLY 2DGS tidak dikenali');
  }
  lines.splice(lastProp + 1, 0, 'property float scale_2');
  const header = new TextEncoder().encode(lines.join('\n'));
  const outStride = stride + 4;
  const out = new Uint8Array(header.length + count * outStride + Math.max(0, src.length - headerEnd - count * stride));
  out.set(header, 0);
  const input = new DataView(buffer, headerEnd);
  const output = new DataView(out.buffer, header.length);
  const s0 = offsets.scale_0.offset, s1 = offsets.scale_1.offset, thin = Math.log(0.01);
  for (let i = 0; i < count; i++) {
    out.set(src.subarray(headerEnd + i * stride, headerEnd + (i + 1) * stride), header.length + i * outStride);
    const smaller = Math.min(input.getFloat32(i * stride + s0, true), input.getFloat32(i * stride + s1, true));
    output.setFloat32(i * outStride + stride, smaller + thin, true);
  }
  out.set(src.subarray(headerEnd + count * stride), header.length + count * outStride);
  return out.buffer;
}

async function loadObject(asset, onProgress) {
  if (asset.kind === 'gaussian') {
    const options = {raycastable: true, extSplats: true};  // full precision: no colour/position flicker when rotating
    if (asset.file && asset.surfel) {
      // Local 2DGS surfel PLY: Spark needs scale_2, so it is added here. Server files already
      // arrive with it from /api/viewer/surfel/, without a second copy in browser memory.
      const bytes = await readSource(asset, onProgress);
      onProgress(-1, 0);
      await nextFrame();
      options.fileBytes = addSurfelThickness(bytes);
      options.fileName = 'surfel.ply';
    } else if (asset.file) {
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
  const parsed = await parsePlyInWorker(buffer);   // buffer is moved to the worker, not copied
  const geometry = parsed.fallback ? new PLYLoader().parse(parsed.buffer) : plyGeometry(parsed);
  return asset.kind === 'points' || !geometry.index ? buildPoints(geometry, asset.kind) : buildMesh(geometry);
}

// ---------------------------------------------------------------- PLY parsing off the main thread
// Three's PLYLoader fills plain JS arrays on the main thread: a multi-million-face mesh freezes the
// page and can crash the tab. This worker reads binary PLY straight into typed arrays (positions,
// normals, linear colours, 32-bit index) and hands them back without copying. ASCII PLY, rare
// here, goes back to PLYLoader.
function plyWorkerSource() {
  const SIZES = {char: 1, int8: 1, uchar: 1, uint8: 1, short: 2, int16: 2, ushort: 2, uint16: 2,
    int: 4, int32: 4, uint: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8};
  const READERS = {char: 'getInt8', int8: 'getInt8', uchar: 'getUint8', uint8: 'getUint8', short: 'getInt16',
    int16: 'getInt16', ushort: 'getUint16', uint16: 'getUint16', int: 'getInt32', int32: 'getInt32',
    uint: 'getUint32', uint32: 'getUint32', float: 'getFloat32', float32: 'getFloat32',
    double: 'getFloat64', float64: 'getFloat64'};
  const SRGB = new Float32Array(256).map((_, i) => {
    const c = i / 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  });

  function header(buffer) {
    const head = new TextDecoder('ascii').decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 65536)));
    const marker = head.indexOf('end_header');
    if (!head.startsWith('ply') || marker < 0) throw new Error('header PLY tidak valid');
    const start = head.indexOf('\n', marker) + 1;
    let format = null;
    const elements = [];
    for (const line of head.slice(0, marker).split('\n')) {
      const parts = line.trim().split(/\s+/);
      if (parts[0] === 'format') format = parts[1];
      else if (parts[0] === 'element') elements.push({name: parts[1], count: Number(parts[2]), props: []});
      else if (parts[0] === 'property' && elements.length) {
        const props = elements[elements.length - 1].props;
        if (parts[1] === 'list') props.push({list: true, countType: parts[2], type: parts[3], name: parts[4]});
        else props.push({list: false, type: parts[1], name: parts[2]});
      }
    }
    return {format, elements, start};
  }

  function parse(buffer) {
    const {format, elements, start} = header(buffer);
    if (format !== 'binary_little_endian' && format !== 'binary_big_endian') return null;
    const little = format === 'binary_little_endian';
    const view = new DataView(buffer);
    let offset = start;
    let positions = null, normals = null, colors = null, index = null, vertexCount = 0, faceCount = 0;
    for (const element of elements) {
      const scalarOnly = element.props.every(p => !p.list);
      if (element.name === 'vertex') {
        if (!scalarOnly) throw new Error('properti list pada vertex tidak didukung');
        const n = vertexCount = element.count;
        let stride = 0;
        const at = {};
        for (const p of element.props) {
          if (!SIZES[p.type]) throw new Error(`tipe PLY tidak didukung: ${p.type}`);
          at[p.name] = {offset: stride, read: READERS[p.type], type: p.type};
          stride += SIZES[p.type];
        }
        if (!at.x || !at.y || !at.z) throw new Error('vertex tanpa x/y/z');
        positions = new Float32Array(n * 3);
        const read = (p, base) => view[p.read](base + p.offset, little);
        for (let i = 0, base = offset; i < n; i++, base += stride) {
          positions[i * 3] = read(at.x, base);
          positions[i * 3 + 1] = read(at.y, base);
          positions[i * 3 + 2] = read(at.z, base);
        }
        if (at.nx && at.ny && at.nz) {
          normals = new Float32Array(n * 3);
          for (let i = 0, base = offset; i < n; i++, base += stride) {
            normals[i * 3] = read(at.nx, base);
            normals[i * 3 + 1] = read(at.ny, base);
            normals[i * 3 + 2] = read(at.nz, base);
          }
        }
        const red = at.red || at.r, green = at.green || at.g, blue = at.blue || at.b;
        if (red && green && blue) {
          colors = new Float32Array(n * 3);
          const bytes = red.type === 'uchar' || red.type === 'uint8';
          for (let i = 0, base = offset; i < n; i++, base += stride) {
            const values = [read(red, base), read(green, base), read(blue, base)];
            for (let k = 0; k < 3; k++) {
              const v = values[k];
              colors[i * 3 + k] = bytes ? SRGB[v] : (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
            }
          }
        }
        offset += n * stride;
      } else if (element.name === 'face') {
        faceCount = element.count;
        let capacity = faceCount * 3, used = 0;
        index = new Uint32Array(capacity);
        for (let f = 0; f < faceCount; f++) {
          for (const p of element.props) {
            if (!p.list) {
              offset += SIZES[p.type];
              continue;
            }
            const count = view[READERS[p.countType]](offset, little);
            offset += SIZES[p.countType];
            const size = SIZES[p.type], reader = READERS[p.type];
            if (p.name !== 'vertex_indices' && p.name !== 'vertex_index') {
              offset += count * size;
              continue;
            }
            const first = view[reader](offset, little);
            for (let k = 1; k + 1 < count; k++) {   // triangle fan: quads and polygons too
              if (used + 3 > capacity) {
                capacity = Math.ceil(capacity * 1.5) + 3;
                const grown = new Uint32Array(capacity);
                grown.set(index);
                index = grown;
              }
              index[used++] = first;
              index[used++] = view[reader](offset + k * size, little);
              index[used++] = view[reader](offset + (k + 1) * size, little);
            }
            offset += count * size;
          }
        }
        if (used !== index.length) index = index.slice(0, used);
      } else {
        // Skip any other element (edges, materials...).
        for (let i = 0; i < element.count; i++) {
          for (const p of element.props) {
            if (p.list) {
              const count = view[READERS[p.countType]](offset, little);
              offset += SIZES[p.countType] + count * SIZES[p.type];
            } else offset += SIZES[p.type];
          }
        }
      }
    }
    if (!positions) throw new Error('PLY tanpa vertex');
    if (index && !normals) normals = vertexNormals(positions, index);
    return {positions, normals, colors, index, vertexCount, faceCount: index ? index.length / 3 : 0};
  }

  // Area-weighted vertex normals, the same result as BufferGeometry.computeVertexNormals.
  function vertexNormals(positions, index) {
    const normals = new Float32Array(positions.length);
    for (let i = 0; i < index.length; i += 3) {
      const a = index[i] * 3, b = index[i + 1] * 3, c = index[i + 2] * 3;
      const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
      const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const v of [a, b, c]) {
        normals[v] += nx;
        normals[v + 1] += ny;
        normals[v + 2] += nz;
      }
    }
    for (let i = 0; i < normals.length; i += 3) {
      const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]) || 1;
      normals[i] /= length;
      normals[i + 1] /= length;
      normals[i + 2] /= length;
    }
    return normals;
  }

  self.onmessage = event => {
    const buffer = event.data;
    try {
      const result = parse(buffer);
      if (!result) {
        self.postMessage({fallback: true, buffer}, [buffer]);
        return;
      }
      const transfer = [result.positions, result.normals, result.colors, result.index]
        .filter(Boolean).map(array => array.buffer);
      self.postMessage(result, transfer);
    } catch (error) {
      self.postMessage({error: String(error.message || error)});
    }
  };
}

let plyWorkerUrl = null;
function parsePlyInWorker(buffer) {
  plyWorkerUrl ??= URL.createObjectURL(new Blob([`(${plyWorkerSource.toString()})();`], {type: 'text/javascript'}));
  return new Promise((resolve, reject) => {
    const worker = new Worker(plyWorkerUrl);   // one worker per file, closed when done: no memory left behind
    worker.onmessage = event => {
      worker.terminate();
      if (event.data.error) reject(new Error(event.data.error));
      else resolve(event.data);
    };
    worker.onerror = event => {
      worker.terminate();
      reject(new Error(event.message || 'worker PLY gagal'));
    };
    worker.postMessage(buffer, [buffer]);
  });
}

function plyGeometry(parsed) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(parsed.positions, 3));
  if (parsed.normals) geometry.setAttribute('normal', new THREE.BufferAttribute(parsed.normals, 3));
  if (parsed.colors) {
    geometry.setAttribute('color', new THREE.BufferAttribute(parsed.colors, 3));
    geometry.userData.linearColors = true;
  }
  if (parsed.index) geometry.setIndex(new THREE.BufferAttribute(parsed.index, 1));
  return geometry;
}

function linearizeColors(geometry) {
  const color = geometry.getAttribute('color');
  if (!color) return false;
  if (geometry.userData.linearColors) return true;   // already converted in the PLY worker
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
  // Material Preview: the mesh's own colours, lit by the scene lights.
  const colorMaterial = hasColor
    ? new THREE.MeshStandardMaterial({vertexColors: true, roughness: 0.9, metalness: 0, ...surfaceOffset})
    : shared.untextured;
  const mesh = new THREE.Mesh(geometry, shared.solid);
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
    // Material Preview: the baked texture, lit by the scene lights.
    const toPreview = material => material.map
      ? new THREE.MeshStandardMaterial({map: material.map, roughness: 0.9, metalness: 0, ...surfaceOffset})
      : shared.untextured;
    const loaded = child.material;
    child.userData.colorMaterial = Array.isArray(loaded) ? loaded.map(toPreview) : toPreview(loaded);
    for (const material of [loaded].flat()) material.dispose?.();   // MTL materials are replaced (maps kept)
    child.material = shared.solid;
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
    child.geometry?.dispose();   // edge geometry shares the position buffer: disposing both is safe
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
  const mode = settings.meshMode;
  const meshes = [];
  object.traverse(child => {
    if (child.isPoints) child.material.size = settings.pointSize;
    else if (child.isMesh) meshes.push(child);
  });
  for (const child of meshes) {
    child.material = mode === 'wire' ? shared.depthOnly : mode === 'material' ? child.userData.colorMaterial : shared.solid;
    for (const material of [child.material].flat()) {
      if (material.side !== side) {
        material.side = side;
        material.needsUpdate = true;
      }
    }
    // Edges: the whole picture in Wireframe, an optional overlay in Solid / Material Preview.
    const showLines = mode === 'wire' || settings.wireOverlay;
    let lines = child.userData.lines;
    if (showLines && !lines) {
      lines = child.userData.lines = new THREE.LineSegments(edgeGeometry(child.geometry), shared.wireLines);
      lines.raycast = () => {};
      child.add(lines);
    }
    if (lines) {
      lines.visible = showLines;
      lines.material = mode === 'wire' ? shared.wireLines : shared.overlayLines;
    }
  }
}

// Line segments along every triangle edge, sharing the mesh's vertex buffer: a typed index built
// once, instead of Three's built-in wireframe that fills a plain JS array (slow on big meshes).
function edgeGeometry(geometry) {
  const position = geometry.getAttribute('position');
  const triangles = geometry.index ? geometry.index.array : null;
  const count = triangles ? triangles.length : position.count;
  const edges = new Uint32Array(count * 2);
  for (let i = 0, j = 0; i + 2 < count; i += 3) {
    const a = triangles ? triangles[i] : i, b = triangles ? triangles[i + 1] : i + 1, c = triangles ? triangles[i + 2] : i + 2;
    edges[j++] = a; edges[j++] = b;
    edges[j++] = b; edges[j++] = c;
    edges[j++] = c; edges[j++] = a;
  }
  const lines = new THREE.BufferGeometry();
  lines.setAttribute('position', position);
  lines.setIndex(new THREE.BufferAttribute(edges, 1));
  lines.boundingSphere = geometry.boundingSphere;
  return lines;
}

function applySettingsAll() {
  for (const vp of activeViewports()) {
    for (const item of vp.items.values()) if (item.object) applySettings(item.object);
  }
}

// ---------------------------------------------------------------- scene frame (up axis, focus, helpers)
// Scene orientation: the up direction from the training cameras, then the user's own rotation
// from the rotate gizmo. worldOffset keeps the statue in place while it turns.
function worldQuaternion() {
  const up = new THREE.Vector3(...state.up).normalize();
  if (settings.flipUp) up.negate();
  return state.userRotation.clone().multiply(new THREE.Quaternion().setFromUnitVectors(up, Y_UP));
}

function applyWorldTransform() {
  const q = worldQuaternion();
  for (const vp of [viewports.A, viewports.B].filter(Boolean)) {
    vp.world.quaternion.copy(q);
    vp.world.position.copy(state.worldOffset);
    vp.world.updateMatrixWorld(true);
  }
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
  return local.clone().applyQuaternion(worldQuaternion()).add(state.worldOffset);
}

function setupFrame() {
  applyWorldTransform();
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
    state.focusLocal.copy(box.getCenter(new THREE.Vector3()).sub(state.worldOffset).applyQuaternion(worldQuaternion().invert()));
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
  basis.premultiply(new THREE.Matrix4().compose(state.worldOffset, worldQuaternion(), new THREE.Vector3(1, 1, 1)));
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
    applyWorldTransform();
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
  if (asset.label) return asset.label;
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
  if (asset.kind === 'mesh' && asset.count) parts.push(`${formatCount(asset.count)} verteks`);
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
  setRotateTool(false);
  loadRotation(cls, mdl);
  floorPlaced = false;
  renderAssetTree();
  $('sceneSelect').value = `${cls}/${mdl}`;
  const url = new URL(location.href);
  url.searchParams.set('class', cls);
  url.searchParams.set('model', mdl);
  history.replaceState(null, '', url);
  state.scene = {class_name: cls, model_id: mdl};   // keyframes are stored per statue
  loadTimeline();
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
    let kind = format === 'obj' ? 'mesh' : 'gaussian', count = null, faces = null, surfel = false;
    if (format === 'ply') {
      const header = await readPlyHeader(file);
      if (!header) {
        toast(`${file.name} bukan file PLY yang valid.`);
        continue;
      }
      ({kind, count, faces} = header);
      surfel = Boolean(header.surfel);
    }
    const asset = {id: `local:${++localCounter}`, local: true, file, name: file.name, format, kind, count, faces, surfel,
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
  // Scaffold-GS anchors carry opacity/scale but no SH colour (f_dc_*): they only become splats through
  // its MLPs, so they are shown as points rather than handed to the splat renderer.
  const anchor = props.has('f_anchor_feat_0') && !props.has('f_dc_0');
  if (elements.chunk || (!anchor && props.has('opacity') && (props.has('scale_0') || props.has('f_dc_0')))) {
    return {kind: 'gaussian', count: vertex.count, faces: null,
      surfel: props.has('scale_0') && props.has('scale_1') && !props.has('scale_2')};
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
    1: () => setMeshMode('wire'), 2: () => setMeshMode('solid'), 3: () => setMeshMode('material'),
    escape: () => { $('help').classList.remove('show'); toggleSettings(false); if (!timeline.exporting) $('videoDialog').classList.remove('show'); },
    l: () => setRotateTool(!gizmo.enabled),
    v: () => toggleTimeline(), k: () => { if (!timeline.open) toggleTimeline(true); addKeyframe(); },
    ' ': () => { if (timeline.open) { document.activeElement?.blur?.(); setPlaying(!timeline.playing); } },
    delete: () => { if (timeline.open) deleteKeyframe(); },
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
  for (const button of document.querySelectorAll('.mesh-mode button')) button.classList.toggle('on', button.dataset.v === mode);
  applySettingsAll();
}
for (const id of ['meshMode', 'meshModeBar']) {
  $(id).addEventListener('click', event => {
    const button = event.target.closest('button');
    if (button) setMeshMode(button.dataset.v);
  });
}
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

// ---------------------------------------------------------------- navigation gizmo (Blender-style)
// Axis balls in the top-right corner. Labels follow Blender (Z up): X = +X, Y = −Z, Z = +Y of the
// viewer's Y-up world. Click a ball to look along that axis; drag the gizmo to orbit.
const NAV_AXES = [
  {label: 'X', dir: new THREE.Vector3(1, 0, 0), color: '#e8484f', dim: '#8a2f33'},
  {label: 'Y', dir: new THREE.Vector3(0, 0, -1), color: '#7fbd2b', dim: '#4c701c'},
  {label: 'Z', dir: new THREE.Vector3(0, 1, 0), color: '#3a86e8', dim: '#24508a'},
];
const nav = {hover: null, drag: null, anim: null};
const navCanvas = $('navGizmo');

function navLayout() {
  const size = navCanvas.clientWidth;
  const inverse = camera.quaternion.clone().invert();
  const radius = size * 0.34, centre = size / 2;
  const balls = [];
  for (const axis of NAV_AXES) {
    for (const sign of [1, -1]) {
      const v = axis.dir.clone().multiplyScalar(sign).applyQuaternion(inverse);
      balls.push({axis, sign, x: centre + v.x * radius, y: centre - v.y * radius, depth: v.z,
        r: sign > 0 ? size * 0.1 : size * 0.085, dir: axis.dir.clone().multiplyScalar(sign)});
    }
  }
  return {size, centre, balls: balls.sort((a, b) => a.depth - b.depth)};   // far balls first
}

function drawNavGizmo() {
  const ratio = window.devicePixelRatio || 1;
  const L = navLayout();
  if (!L.size) return;
  if (navCanvas.width !== Math.round(L.size * ratio)) navCanvas.width = navCanvas.height = Math.round(L.size * ratio);
  const g = navCanvas.getContext('2d');
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, L.size, L.size);
  if (nav.hover || nav.drag) {   // faint disc while the gizmo is in use, as in Blender
    g.fillStyle = '#ffffff18';
    g.beginPath();
    g.arc(L.centre, L.centre, L.size / 2 - 1, 0, Math.PI * 2);
    g.fill();
  }
  g.font = `bold ${Math.round(L.size * 0.12)}px system-ui, sans-serif`;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  for (const ball of L.balls) {
    const hovered = nav.hover && nav.hover.axis === ball.axis && nav.hover.sign === ball.sign;
    if (ball.sign > 0) {
      g.strokeStyle = ball.axis.color;
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(L.centre, L.centre);
      g.lineTo(ball.x, ball.y);
      g.stroke();
    }
    g.beginPath();
    g.arc(ball.x, ball.y, ball.r, 0, Math.PI * 2);
    g.fillStyle = ball.sign > 0 ? ball.axis.color : (hovered ? ball.axis.color : ball.axis.dim + 'cc');
    g.fill();
    if (ball.sign < 0) {
      g.strokeStyle = ball.axis.color;
      g.lineWidth = 1.5;
      g.stroke();
    }
    if (hovered) {
      g.strokeStyle = '#ffffff';
      g.lineWidth = 1.5;
      g.stroke();
    }
    if (ball.sign > 0 || hovered) {
      g.fillStyle = ball.sign > 0 ? '#111' : '#fff';
      g.fillText(ball.sign > 0 ? ball.axis.label : `-${ball.axis.label}`, ball.x, ball.y + 0.5);
    }
  }
}

function navHit(event) {
  const rect = navCanvas.getBoundingClientRect();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  const balls = navLayout().balls.slice().reverse();   // nearest first
  return balls.find(b => Math.hypot(b.x - x, b.y - y) <= b.r + 2) || null;
}

// Smoothly turn the camera to look at the target from direction `dir` (world, unit).
function viewFromAxis(dir) {
  if (state.mode === 'fly') setMode('orbit', false);
  const target = controls.target.clone();
  const distance = camera.position.distanceTo(target) || state.scale;
  const from = camera.position.clone().sub(target).normalize();
  const to = dir.clone().normalize();
  if (Math.abs(to.y) > 0.999) to.add(new THREE.Vector3(0, 0, 1e-3)).normalize();   // avoid looking exactly along "up"
  nav.anim = {from, to, target, distance, start: performance.now(), duration: 280};
  setPlaying?.(false);
  invalidate(400);
}

function navTick(now) {
  if (!nav.anim) return;
  const a = nav.anim;
  const t = Math.min(1, (now - a.start) / a.duration), s = t * t * (3 - 2 * t);
  const q = new THREE.Quaternion().setFromUnitVectors(a.from, a.to);
  const dir = a.from.clone().applyQuaternion(new THREE.Quaternion().slerp(q, s));
  camera.position.copy(a.target).addScaledVector(dir, a.distance);
  camera.lookAt(a.target);
  invalidate();
  if (t >= 1) nav.anim = null;
}

navCanvas.addEventListener('pointerdown', event => {
  navCanvas.setPointerCapture(event.pointerId);
  nav.drag = {x: event.clientX, y: event.clientY, moved: false, ball: navHit(event)};
  nav.anim = null;
  if (state.mode === 'fly') setMode('orbit', false);
});
navCanvas.addEventListener('pointermove', event => {
  if (!nav.drag) {
    const hit = navHit(event);
    if (hit?.axis !== nav.hover?.axis || hit?.sign !== nav.hover?.sign) {
      nav.hover = hit;
      invalidate();
    }
    if (!nav.hover) nav.hover = {axis: null};   // keep the disc while over the gizmo
    return;
  }
  const dx = event.clientX - nav.drag.x, dy = event.clientY - nav.drag.y;
  if (!nav.drag.moved && Math.hypot(dx, dy) < 3) return;
  nav.drag.moved = true;
  nav.drag.x = event.clientX;
  nav.drag.y = event.clientY;
  const offset = camera.position.clone().sub(controls.target);
  const spherical = new THREE.Spherical().setFromVector3(offset);
  spherical.theta -= dx * 0.012;
  spherical.phi = THREE.MathUtils.clamp(spherical.phi - dy * 0.012, 0.001, Math.PI - 0.001);
  camera.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(spherical));
  camera.lookAt(controls.target);
  invalidate();
});
navCanvas.addEventListener('pointerup', event => {
  if (nav.drag && !nav.drag.moved && nav.drag.ball) viewFromAxis(nav.drag.ball.dir);
  nav.drag = null;
  nav.hover = navHit(event) || {axis: null};
  invalidate();
});
navCanvas.addEventListener('pointerleave', () => {
  if (nav.drag) return;
  nav.hover = null;
  invalidate();
});

// ---------------------------------------------------------------- rotate gizmo (straighten the model)
// Rings around the statue: dragging one turns the whole scene about the statue centre. The grid
// stays level, so it can serve as the reference for "upright". Saved per statue in this browser,
// so camera keyframes keep matching after a reload.
const ROTATION_KEY = 'togoglab.viewer.rotation.';
let rotationScene = null;
const gizmoPivot = new THREE.Object3D();
viewports.A.scene.add(gizmoPivot);
const gizmo = new TransformControls(camera, $('vpA'));
gizmo.setMode('rotate');
gizmo.setSpace('world');
gizmo.size = 1.2;
// Blender look: X red, Z (up = the viewer's Y) blue, Y green; white view ring and highlight.
gizmo.setColors(0xe8484f, 0x3a86e8, 0x7fbd2b, 0xffffff);
gizmo._gizmo.materialLib.activeTransparent.opacity = 0.55;
gizmo.attach(gizmoPivot);
gizmo.enabled = false;
const gizmoHelper = gizmo.getHelper();
gizmoHelper.visible = false;
viewports.A.scene.add(gizmoHelper);
let gizmoStart = null;

function loadRotation(cls, mdl) {
  rotationScene = `${ROTATION_KEY}${cls}/${mdl}`;
  state.userRotation.identity();
  state.worldOffset.set(0, 0, 0);
  try {
    const saved = JSON.parse(localStorage.getItem(rotationScene) || 'null');
    if (saved?.q?.length === 4 && saved?.offset?.length === 3 && [...saved.q, ...saved.offset].every(Number.isFinite)) {
      state.userRotation.fromArray(saved.q).normalize();
      state.worldOffset.fromArray(saved.offset);
    }
  } catch { /* corrupt entry: no rotation */ }
  $('rotationReset').disabled = state.userRotation.equals(new THREE.Quaternion());
}

function saveRotation() {
  if (!rotationScene) return;
  try {
    if (state.userRotation.equals(new THREE.Quaternion())) localStorage.removeItem(rotationScene);
    else localStorage.setItem(rotationScene, JSON.stringify({q: state.userRotation.toArray(), offset: state.worldOffset.toArray()}));
  } catch { /* storage unavailable */ }
  $('rotationReset').disabled = state.userRotation.equals(new THREE.Quaternion());
}

function setRotateTool(on) {
  gizmo.enabled = on;
  gizmoHelper.visible = on;
  if (on) {
    gizmoPivot.position.copy(toAligned(state.focusLocal));
    gizmoPivot.quaternion.identity();
    gizmoPivot.updateMatrixWorld();
    setMode('orbit', false);
  }
  $('toolRotate').classList.toggle('active', on);
  $('railRotate').classList.toggle('active', on);
  $('hint').innerHTML = on
    ? 'Drag lingkaran <b style="color:#e8574a">merah</b> / <b style="color:#5fc35f">hijau</b> / <b style="color:#5a8ef0">biru</b> untuk memutar model sampai tegak terhadap grid · <kbd>L</kbd> selesai'
    : 'Kiri: putar · Kanan: geser · Scroll: zoom · Klik ganda: titik pusat · <kbd>H</kbd> bantuan';
  invalidate();
}

// Re-level the floor grid and home view after the orientation changed.
function refreshAfterRotation() {
  const box = robustBounds(viewports.A.visibleObjects());
  if (box) state.floorY = box.min.y;
  buildHelpers();
  computeHome();
  invalidate();
}

gizmo.addEventListener('dragging-changed', event => { controls.enabled = !event.value; });
gizmo.addEventListener('mouseDown', () => {
  gizmoPivot.quaternion.identity();
  gizmoStart = {rotation: state.userRotation.clone(), pivot: gizmoPivot.position.clone()};
});
gizmo.addEventListener('objectChange', () => {
  if (!gizmoStart) return;
  state.userRotation.copy(gizmoPivot.quaternion).multiply(gizmoStart.rotation).normalize();
  // Keep the statue centre where it is: offset = pivot − R · centre.
  state.worldOffset.copy(gizmoStart.pivot).sub(state.focusLocal.clone().applyQuaternion(worldQuaternion()));
  applyWorldTransform();
  invalidate();
});
gizmo.addEventListener('mouseUp', () => {
  gizmoStart = null;
  gizmoPivot.quaternion.identity();   // rings back to the world axes for the next turn
  saveRotation();
  refreshAfterRotation();
});

$('toolRotate').addEventListener('click', () => setRotateTool(!gizmo.enabled));
$('railRotate').addEventListener('click', () => setRotateTool(!gizmo.enabled));
$('rotationReset').addEventListener('click', () => {
  const centre = toAligned(state.focusLocal);
  state.userRotation.identity();
  state.worldOffset.set(0, 0, 0);
  state.worldOffset.copy(centre).sub(toAligned(state.focusLocal));   // statue stays in view
  applyWorldTransform();
  if (gizmo.enabled) gizmoPivot.position.copy(toAligned(state.focusLocal));
  if (state.worldOffset.lengthSq() < 1e-12) state.worldOffset.set(0, 0, 0);
  saveRotation();
  refreshAfterRotation();
});

// ---------------------------------------------------------------- timeline & video render
// Camera keyframes on a frame timeline (like SuperSplat): position, orbit target and field of
// view, joined by a smooth spline. Saved per statue in this browser. "Render video" steps through
// the timeline frame by frame, waits until Spark has sorted the splats for each view, and encodes
// H.264 with WebCodecs into an MP4 written here, so the video is sharp whatever the GPU speed.
const TIMELINE_KEY = 'togoglab.viewer.timeline.';
const timeline = {open: false, fps: 30, length: 150, frame: 0, keys: [], playing: false, drag: null, exporting: false};

function timelineStorageKey() {
  return state.scene ? `${TIMELINE_KEY}${state.scene.class_name}/${state.scene.model_id}` : null;
}

function saveTimeline() {
  const key = timelineStorageKey();
  if (!key) return;
  try {
    localStorage.setItem(key, JSON.stringify({fps: timeline.fps, length: timeline.length, keys: timeline.keys}));
  } catch { /* storage full or disabled: keyframes only live for this visit */ }
}

function loadTimeline() {
  timeline.playing = false;
  timeline.frame = 0;
  timeline.keys = [];
  timeline.fps = 30;
  timeline.length = 150;
  try {
    const saved = JSON.parse(localStorage.getItem(timelineStorageKey()) || 'null');
    if (saved && Array.isArray(saved.keys)) {
      timeline.fps = [12, 24, 30, 60].includes(saved.fps) ? saved.fps : 30;
      timeline.length = Math.max(2, Math.min(7200, Math.round(saved.length) || 150));
      timeline.keys = saved.keys.filter(k => Number.isInteger(k.frame) && k.position?.length === 3
        && k.target?.length === 3 && Number.isFinite(k.fov)).sort((a, b) => a.frame - b.frame);
    }
  } catch { /* corrupt entry: start empty */ }
  $('tlFps').value = String(timeline.fps);
  $('tlLength').value = String(timeline.length);
  updateTimelineUi();
}

function currentPose() {
  const look = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
  // In fly mode the orbit target sits just in front of the lens; store a target at orbit distance.
  const target = state.mode === 'fly'
    ? camera.position.clone().addScaledVector(look, state.orbitDistance || state.scale)
    : controls.target.clone();
  return {position: camera.position.toArray(), target: target.toArray(), fov: camera.fov};
}

function applyPose(pose) {
  if (state.mode === 'fly') setMode('orbit', false);
  camera.position.fromArray(pose.position);
  controls.target.fromArray(pose.target);
  camera.lookAt(controls.target);
  if (Math.abs(camera.fov - pose.fov) > 1e-6) {
    camera.fov = pose.fov;
    camera.updateProjectionMatrix();
  }
  camera.updateMatrixWorld();
  invalidate();
}

// The timeline loops like SuperSplat: frame `length` is frame 0 again, so after the last keyframe
// the camera travels back to the first one. The camera is interpolated around its target in
// spherical terms (distance, horizontal and vertical angle), so a turn around the statue keeps its
// distance instead of cutting the corner. A cubic Hermite spline with Catmull-Rom tangents runs
// through the keyframes, smooth across the loop seam; two identical neighbours make a still hold.
function samplePose(frame) {
  const keys = timeline.keys, n = keys.length, period = timeline.length;
  if (!n) return null;
  if (n === 1) return keys[0];
  const spherical = new THREE.Spherical();
  const raw = keys.map(k => {
    spherical.setFromVector3(new THREE.Vector3().fromArray(k.position).sub(new THREE.Vector3().fromArray(k.target)));
    return [...k.target, spherical.radius, spherical.theta, spherical.phi, k.fov];
  });
  // Unwrap the horizontal angle along the loop (key 0 again after the last one) so every step
  // takes the short way round; `winding` is how far one full loop turns.
  const theta = [raw[0][4]];
  for (let j = 1; j <= n; j++) {
    const previous = theta[j - 1], value = raw[j % n][4];
    theta.push(previous + Math.atan2(Math.sin(value - previous), Math.cos(value - previous)));
  }
  const winding = theta[n] - theta[0];
  const at = j => {
    const wraps = Math.floor(j / n), index = ((j % n) + n) % n;
    const v = raw[index].slice();
    v[4] = theta[index] + wraps * winding;
    return {frame: keys[index].frame + wraps * period, v};
  };
  const same = (a, b) => a.v.every((value, m) => Math.abs(value - b.v[m]) < 1e-6 * (1 + Math.abs(value)));
  const tangent = j => {
    const a = at(j - 1), here = at(j), b = at(j + 1);
    if (same(a, here) || same(here, b)) return here.v.map(() => 0);   // hold: no overshoot
    return a.v.map((value, m) => (b.v[m] - value) / (b.frame - a.frame));
  };
  let f = ((frame % period) + period) % period;
  if (f < keys[0].frame) f += period;   // before the first keyframe: still on the way back to it
  let i = 0;
  while (i < n - 1 && keys[i + 1].frame <= f) i++;
  const k0 = at(i), k1 = at(i + 1), m0 = tangent(i), m1 = tangent(i + 1), dt = k1.frame - k0.frame;
  const s = (f - k0.frame) / dt, s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
  const v = k0.v.map((a, m) => h00 * a + h10 * dt * m0[m] + h01 * k1.v[m] + h11 * dt * m1[m]);
  const target = new THREE.Vector3(v[0], v[1], v[2]);
  spherical.set(Math.max(v[3], 1e-6), THREE.MathUtils.clamp(v[5], 1e-4, Math.PI - 1e-4), v[4]);
  const position = new THREE.Vector3().setFromSpherical(spherical).add(target);
  return {position: position.toArray(), target: target.toArray(), fov: v[6]};
}

function setTimelineFrame(frame, apply = true) {
  timeline.frame = Math.max(0, Math.min(timeline.length - 0.001, frame));
  if (apply) {
    const pose = samplePose(timeline.frame);
    if (pose) applyPose(pose);
  }
  updateTimelineUi();
}

// Nearest whole frame; frame `length` is frame 0 on the loop.
const roundFrame = frame => Math.round(frame) % timeline.length;
const keyAt = frame => timeline.keys.findIndex(k => k.frame === roundFrame(frame));

function addKeyframe() {
  const frame = roundFrame(timeline.frame);
  const key = {frame, ...currentPose()};
  const index = keyAt(frame);
  if (index >= 0) timeline.keys[index] = key;
  else timeline.keys.push(key);
  timeline.keys.sort((a, b) => a.frame - b.frame);
  saveTimeline();
  updateTimelineUi();
  toast(index >= 0 ? `Keyframe frame ${frame} diperbarui.` : `Keyframe ditambahkan di frame ${frame}.`);
}

function deleteKeyframe() {
  const index = keyAt(timeline.frame);
  if (index < 0) return toast('Tidak ada keyframe di frame ini.');
  timeline.keys.splice(index, 1);
  saveTimeline();
  updateTimelineUi();
}

function jumpKeyframe(direction) {
  const frame = roundFrame(timeline.frame);
  const next = direction > 0 ? timeline.keys.find(k => k.frame > frame) : [...timeline.keys].reverse().find(k => k.frame < frame);
  if (next) setTimelineFrame(next.frame);
}

function setPlaying(on) {
  if (on && timeline.keys.length < 2) {
    toast('Tambahkan minimal 2 keyframe untuk memutar animasi.');
    on = false;
  }
  timeline.playing = on;
  $('tlPlayIcon').setAttribute('href', on ? '#i-pause' : '#i-play');
}

function timelineTick(dt) {
  if (!timeline.playing) return;
  setTimelineFrame((timeline.frame + dt * timeline.fps) % timeline.length);
}

function toggleTimeline(on = !timeline.open) {
  timeline.open = on;
  document.body.classList.toggle('timeline-open', on);
  $('toolTimeline').classList.toggle('active', on);
  if (!on) setPlaying(false);
  invalidate();
  requestAnimationFrame(updateTimelineUi);
}

function updateTimelineUi() {
  const seconds = (timeline.length / timeline.fps).toLocaleString('id-ID', {maximumFractionDigits: 1, minimumFractionDigits: 1});
  $('tlFrame').textContent = `${roundFrame(timeline.frame)} / ${timeline.length}`;
  $('tlDuration').textContent = `${seconds} dtk · ${timeline.keys.length} key`;
  drawRuler();
}

// Ruler geometry shared by drawing and pointer handling.
function rulerLayout() {
  const canvas = $('tlRuler');
  const width = canvas.clientWidth, pad = 16;
  const span = Math.max(1, timeline.length);   // up to `length`, where the loop meets frame 0
  const step = (width - 2 * pad) / span;
  return {width, height: canvas.clientHeight, pad, step, x: f => pad + f * step, frame: x => (x - pad) / step};
}

function drawRuler() {
  const canvas = $('tlRuler');
  if (!timeline.open || !canvas.clientWidth) return;
  const ratio = window.devicePixelRatio || 1;
  const L = rulerLayout();
  if (canvas.width !== Math.round(L.width * ratio) || canvas.height !== Math.round(L.height * ratio)) {
    canvas.width = Math.round(L.width * ratio);
    canvas.height = Math.round(L.height * ratio);
  }
  const g = canvas.getContext('2d');
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, L.width, L.height);
  const labelEvery = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000].find(n => n * L.step >= 34) || 1000;
  const tickEvery = [1, 2, 5, 10, 25, 50, 100].find(n => n * L.step >= 5) || labelEvery;
  const base = L.height - 6;
  g.font = '11px system-ui, sans-serif';
  g.textAlign = 'center';
  for (let f = 0; f <= timeline.length; f += tickEvery) {
    const x = L.x(f), major = f % labelEvery === 0;
    g.fillStyle = major ? '#77716b' : '#45413e';
    g.fillRect(Math.round(x), base - (major ? 9 : 5), 1, major ? 9 : 5);
    if (major) {
      g.fillStyle = '#a39d97';
      g.fillText(String(f), x, base - 13);
    }
  }
  if (timeline.keys.length > 1) {   // ghost of the first keyframe at the loop end
    const x = L.x(timeline.length), y = 12;
    g.strokeStyle = '#f0a030';
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(x, y - 5); g.lineTo(x + 5, y); g.lineTo(x, y + 5); g.lineTo(x - 5, y);
    g.closePath();
    g.stroke();
  }
  for (const key of timeline.keys) {   // keyframe diamonds
    const x = L.x(key.frame), y = 12;
    g.fillStyle = key.frame === roundFrame(timeline.frame) ? '#ffd08a' : '#f0a030';
    g.beginPath();
    g.moveTo(x, y - 6); g.lineTo(x + 6, y); g.lineTo(x, y + 6); g.lineTo(x - 6, y);
    g.closePath();
    g.fill();
  }
  const x = L.x(timeline.frame);   // playhead
  g.fillStyle = '#c2402f';
  g.fillRect(Math.round(x), 0, 2, L.height);
  const label = String(roundFrame(timeline.frame));
  const w = g.measureText(label).width + 10;
  g.fillRect(x - w / 2, base - 26, w, 16);
  g.fillStyle = '#fff';
  g.fillText(label, x, base - 14);
}

$('tlRuler').addEventListener('pointerdown', event => {
  const canvas = $('tlRuler'), rect = canvas.getBoundingClientRect(), L = rulerLayout();
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  const hit = timeline.keys.find(k => Math.abs(L.x(k.frame) - x) <= 7 && y <= 22);
  setPlaying(false);
  canvas.setPointerCapture(event.pointerId);
  timeline.drag = hit ? {key: hit, moved: false} : {scrub: true};
  if (hit) setTimelineFrame(hit.frame);
  else setTimelineFrame(Math.round(L.frame(x)));
});
$('tlRuler').addEventListener('pointermove', event => {
  if (!timeline.drag) return;
  const rect = $('tlRuler').getBoundingClientRect(), L = rulerLayout();
  const frame = Math.max(0, Math.min(timeline.length - 1, Math.round(L.frame(event.clientX - rect.left))));
  if (timeline.drag.scrub) return setTimelineFrame(frame);
  const key = timeline.drag.key;
  if (frame !== key.frame && keyAt(frame) < 0) {   // move the keyframe, never onto another one
    key.frame = frame;
    timeline.drag.moved = true;
    timeline.keys.sort((a, b) => a.frame - b.frame);
    setTimelineFrame(frame, false);
  }
});
$('tlRuler').addEventListener('pointerup', () => {
  if (timeline.drag?.moved) {
    saveTimeline();
    setTimelineFrame(timeline.frame);
  }
  timeline.drag = null;
});
$('toolTimeline').addEventListener('click', () => toggleTimeline());
$('tlPlay').addEventListener('click', () => setPlaying(!timeline.playing));
$('tlPrev').addEventListener('click', () => jumpKeyframe(-1));
$('tlNext').addEventListener('click', () => jumpKeyframe(1));
$('tlAdd').addEventListener('click', addKeyframe);
$('tlDel').addEventListener('click', deleteKeyframe);
$('tlClear').addEventListener('click', () => {
  if (!timeline.keys.length || !confirm('Hapus semua keyframe patung ini?')) return;
  timeline.keys = [];
  setPlaying(false);
  saveTimeline();
  updateTimelineUi();
});
$('tlFps').addEventListener('change', event => {
  timeline.fps = Number(event.target.value);
  saveTimeline();
  updateTimelineUi();
});
$('tlLength').addEventListener('change', event => {
  const length = Math.max(2, Math.min(7200, Math.round(Number(event.target.value)) || timeline.length));
  const last = timeline.keys.at(-1)?.frame ?? 0;
  timeline.length = Math.max(length, last + 1);   // never cut off an existing keyframe
  event.target.value = String(timeline.length);
  if (timeline.frame > timeline.length - 1) timeline.frame = timeline.length - 1;
  saveTimeline();
  updateTimelineUi();
});
// Grabbing the view while playing hands the camera back to the user.
$('viewports').addEventListener('pointerdown', () => setPlaying(false));
$('viewports').addEventListener('wheel', () => setPlaying(false), {passive: true});
window.addEventListener('resize', () => drawRuler());

// ---- video dialog
function openVideoDialog() {
  if (timeline.keys.length < 2) return toast('Tambahkan minimal 2 keyframe sebelum render video.');
  if (!('VideoEncoder' in window)) return toast('Browser ini belum mendukung WebCodecs. Pakai Chrome atau Edge terbaru.');
  setPlaying(false);
  // Whole loop by default: frames 0 … length−1, so the video can repeat without a jump.
  $('vFirst').value = '0';
  $('vLast').value = String(timeline.length - 1);
  $('vFirst').max = $('vLast').max = String(timeline.length - 1);
  const panels = $('vPanels');
  panels.querySelector('option[value="B"]').disabled = !state.compare;
  panels.querySelector('option[value="AB"]').disabled = !state.compare;
  if (!state.compare) panels.value = 'A';
  $('vProgress').classList.remove('show');
  $('vStart').disabled = false;
  $('videoDialog').classList.add('show');
}
$('tlRender').addEventListener('click', openVideoDialog);
$('vCancel').addEventListener('click', () => {
  if (timeline.exporting) timeline.cancel = true;
  else $('videoDialog').classList.remove('show');
});
$('vStart').addEventListener('click', async () => {
  const [w, h] = $('vRes').value === 'window'
    ? viewports.A.size.map(v => v * renderPixelRatio())
    : $('vRes').value.split('x').map(Number);
  const options = {
    width: Math.max(2, Math.round(w / 2) * 2), height: Math.max(2, Math.round(h / 2) * 2),
    fps: Number($('vFps').value), bitsPerPixel: Number($('vBitrate').value),
    first: Math.max(0, Math.round(Number($('vFirst').value))),
    last: Math.min(timeline.length - 1, Math.round(Number($('vLast').value))),
    panels: $('vPanels').value, hideHelpers: $('vHideHelpers').checked,
  };
  if (!(options.last > options.first)) return toast('Frame terakhir harus lebih besar dari frame pertama.');
  $('vStart').disabled = true;
  $('vProgress').classList.add('show');
  try {
    const blob = await renderVideo(options, (done, total, note) => {
      $('vBar').style.width = `${Math.round(done / total * 100)}%`;
      $('vStatus').textContent = note || `Frame ${done} / ${total}`;
    });
    if (blob) {
      const scene = state.scene ? `${state.scene.class_name}_${state.scene.model_id}` : 'viewer';
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = `${scene}_${options.panels}_${options.width}x${options.height}_${options.fps}fps_${stamp}.mp4`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
      $('videoDialog').classList.remove('show');
      toast(`Video tersimpan (${formatSize(blob.size)}).`);
    } else {
      $('vStatus').textContent = 'Render dibatalkan.';
    }
  } catch (error) {
    console.error(error);
    $('vStatus').textContent = `Gagal: ${error.message || error}`;
  } finally {
    $('vStart').disabled = false;
  }
});

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// Render one viewport until Spark has sorted its splats for exactly this camera position.
async function settleViewport(vp) {
  vp.renderer.render(vp.scene, camera);
  if (!vp.visibleObjects().some(object => object instanceof SplatMesh)) return;
  const position = camera.getWorldPosition(new THREE.Vector3());
  const spark = vp.spark;
  for (let i = 0; i < 300; i++) {
    await sleep(i < 3 ? 0 : 4);
    vp.renderer.render(vp.scene, camera);
    if (spark.sortedCenter === undefined) {   // other Spark version: give it a few frames
      if (i >= 4) return;
      continue;
    }
    if (!spark.sorting && !spark.sortDirty && spark.display === spark.current
        && spark.sortedCenter.distanceTo(position) <= 1e-3) return;
  }
}

async function pickEncoderConfig(width, height, fps, bitrate) {
  const codecs = ['avc1.640034', 'avc1.640033', 'avc1.640032', 'avc1.64002A', 'avc1.640028',
    'avc1.4D0034', 'avc1.4D0033', 'avc1.4D0028', 'avc1.42E034', 'avc1.42E028', 'avc1.42E01F'];
  for (const codec of codecs) {
    const config = {codec, width, height, bitrate, framerate: fps, avc: {format: 'avc'},
      latencyMode: 'quality', bitrateMode: 'variable'};
    try {
      if ((await VideoEncoder.isConfigSupported(config)).supported) return config;
    } catch { /* try the next profile */ }
  }
  throw new Error(`encoder H.264 tidak mendukung ${width}×${height}; coba resolusi lebih kecil`);
}

async function renderVideo(options, progress) {
  const {width, height, fps, first, last} = options;
  const list = options.panels === 'AB' ? [viewports.A, viewports.B] : [options.panels === 'B' ? viewports.B : viewports.A];
  if (list.some(vp => !vp)) throw new Error('panel B belum aktif');
  const bitrate = Math.min(120e6, Math.round(width * height * fps * options.bitsPerPixel));
  const config = await pickEncoderConfig(width, height, fps, bitrate);
  const total = Math.floor((last - first) / timeline.fps * fps) + 1;
  const samples = [];
  let description = null, failure = null;
  const encoder = new VideoEncoder({
    output(chunk, metadata) {
      const config = metadata?.decoderConfig?.description;
      if (config) description = config instanceof ArrayBuffer ? new Uint8Array(config.slice(0))
        : new Uint8Array(config.buffer.slice(config.byteOffset, config.byteOffset + config.byteLength));
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({data, key: chunk.type === 'key'});
    },
    error(error) { failure = error; },
  });
  encoder.configure(config);

  // Take over the viewports: fixed size, no on-screen redraw, helpers optionally hidden.
  const saved = {pose: currentPose(), aspect: camera.aspect, mode: state.mode};
  const helpers = list.map(vp => [vp.helpers.visible, vp.worldHelpers.visible]);
  timeline.exporting = true;
  timeline.cancel = false;
  const gizmoWasOn = gizmo.enabled;
  if (gizmoWasOn) setRotateTool(false);
  controls.enabled = false;
  const panelWidth = list.length === 2 ? width / 2 : width;
  const composite = document.createElement('canvas');
  composite.width = width;
  composite.height = height;
  const context = composite.getContext('2d', {alpha: false});
  try {
    for (const vp of list) {
      vp.renderer.setPixelRatio(1);
      vp.renderer.setSize(panelWidth, height, false);
      if (options.hideHelpers) vp.helpers.visible = vp.worldHelpers.visible = false;
    }
    camera.aspect = panelWidth / height;
    camera.updateProjectionMatrix();
    for (let i = 0; i < total; i++) {
      if (timeline.cancel) return null;
      if (failure) throw failure;
      const frame = first + i * timeline.fps / fps;
      applyPose(samplePose(frame));
      for (const vp of list) await settleViewport(vp);
      // Final draw of every panel and copy, in one task, while the WebGL buffers are intact.
      list.forEach((vp, n) => {
        vp.light.position.copy(camera.position);
        vp.light.target.position.copy(controls.target);
        vp.renderer.render(vp.scene, camera);
        context.drawImage(vp.renderer.domElement, n * panelWidth, 0, panelWidth, height);
      });
      if (list.length === 2) {
        context.fillStyle = '#33302e';
        context.fillRect(panelWidth - 1, 0, 2, height);
      }
      const videoFrame = new VideoFrame(composite, {timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps)});
      encoder.encode(videoFrame, {keyFrame: i % (fps * 2) === 0});
      videoFrame.close();
      while (encoder.encodeQueueSize > 3) await sleep(2);
      timeline.frame = frame;
      progress(i + 1, total);
    }
    progress(total, total, 'Menyelesaikan file MP4…');
    await encoder.flush();
    if (failure) throw failure;
    if (!description) throw new Error('encoder tidak mengirim konfigurasi H.264 (avcC)');
    return muxMp4({width, height, fps, samples, description});
  } finally {
    if (encoder.state !== 'closed') encoder.close();
    timeline.exporting = false;
    controls.enabled = true;
    list.forEach((vp, n) => {
      [vp.helpers.visible, vp.worldHelpers.visible] = helpers[n];
      vp.renderer.setPixelRatio(renderPixelRatio());
      vp.size = [0, 0];   // the render loop restores the on-screen size
    });
    // The projection must be rebuilt too: the render loop only does that when the aspect value
    // changes, and restoring the old value alone left the export's aspect in the matrix (stretched view).
    camera.aspect = saved.aspect;
    camera.updateProjectionMatrix();
    applyPose(saved.pose);
    if (gizmoWasOn) setRotateTool(true);
    if (saved.mode === 'fly') setMode('fly', false);
    updateTimelineUi();
    invalidate(2000);
  }
}

// Minimal MP4 (ISO BMFF) writer for one H.264 track: ftyp, mdat with every sample, then moov.
function muxMp4({width, height, fps, samples, description}) {
  const timescale = 90000, delta = timescale / fps, count = samples.length;
  const u8 = n => [n & 255], u16 = n => [(n >>> 8) & 255, n & 255];
  const u32 = n => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  const text = s => [...s].map(c => c.charCodeAt(0));
  const zeros = n => new Array(n).fill(0);
  const flat = parts => {
    const arrays = parts.map(p => p instanceof Uint8Array ? p : Uint8Array.from(p));
    const out = new Uint8Array(arrays.reduce((sum, a) => sum + a.length, 0));
    let offset = 0;
    for (const a of arrays) { out.set(a, offset); offset += a.length; }
    return out;
  };
  const box = (type, ...parts) => {
    const body = flat(parts);
    return flat([u32(body.length + 8), text(type), body]);
  };
  const full = (type, version, flags, ...parts) => box(type, [version, (flags >>> 16) & 255, (flags >>> 8) & 255, flags & 255], ...parts);
  const matrix = [...u32(0x00010000), ...u32(0), ...u32(0), ...u32(0), ...u32(0x00010000), ...u32(0), ...u32(0), ...u32(0), ...u32(0x40000000)];
  const durationMs = Math.round(count * 1000 / fps);

  const ftyp = box('ftyp', text('isom'), u32(512), text('isom'), text('iso2'), text('avc1'), text('mp41'));
  const dataSize = samples.reduce((sum, s) => sum + s.data.length, 0);
  const mdatHeader = flat([u32(dataSize + 8), text('mdat')]);
  const chunkOffset = ftyp.length + mdatHeader.length;

  const sizes = new Uint8Array(count * 4);
  const sizeView = new DataView(sizes.buffer);
  samples.forEach((s, i) => sizeView.setUint32(i * 4, s.data.length));
  const syncs = samples.map((s, i) => s.key ? i + 1 : 0).filter(Boolean);
  const avc1 = box('avc1', zeros(6), u16(1), zeros(16), u16(width), u16(height), u32(0x00480000), u32(0x00480000),
    u32(0), u16(1), zeros(32), u16(0x18), u16(0xffff), box('avcC', description));
  const stbl = box('stbl',
    full('stsd', 0, 0, u32(1), avc1),
    full('stts', 0, 0, u32(1), u32(count), u32(delta)),
    full('stss', 0, 0, u32(syncs.length), syncs.flatMap(u32)),
    full('stsc', 0, 0, u32(1), u32(1), u32(count), u32(1)),
    full('stsz', 0, 0, u32(0), u32(count), sizes),
    full('stco', 0, 0, u32(1), u32(chunkOffset)));
  const minf = box('minf', full('vmhd', 0, 1, zeros(8)),
    box('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1))), stbl);
  const mdia = box('mdia',
    full('mdhd', 0, 0, u32(0), u32(0), u32(timescale), u32(count * delta), u16(0x55c4), u16(0)),
    full('hdlr', 0, 0, u32(0), text('vide'), zeros(12), text('VideoHandler'), u8(0)),
    minf);
  const tkhd = full('tkhd', 0, 3, u32(0), u32(0), u32(1), u32(0), u32(durationMs), zeros(8), u16(0), u16(0),
    u16(0), u16(0), matrix, u32(width * 65536), u32(height * 65536));
  const mvhd = full('mvhd', 0, 0, u32(0), u32(0), u32(1000), u32(durationMs), u32(0x00010000), u16(0x0100),
    zeros(10), matrix, zeros(24), u32(2));
  const moov = box('moov', mvhd, box('trak', tkhd, mdia));
  return new Blob([ftyp, mdatHeader, ...samples.map(s => s.data), moov], {type: 'video/mp4'});
}

// ---------------------------------------------------------------- render loop
let last = performance.now(), fps = 0, statsTimer = 0;

// Render only while something changes (camera, input, loading) plus a short tail so Spark can
// finish sorting the splats. An idle viewer then leaves the GPU alone instead of redrawing
// millions of splats 60 times a second.
let renderUntil = performance.now() + 2000;
function invalidate(ms = 1200) {
  renderUntil = Math.max(renderUntil, performance.now() + ms);
}
for (const type of ['pointerdown', 'pointermove', 'pointerup', 'wheel', 'keydown', 'keyup', 'input', 'change', 'click', 'resize', 'fullscreenchange']) {
  window.addEventListener(type, event => {
    if (type !== 'pointermove' || event.buttons) invalidate();
  }, {capture: true, passive: true});
}
controls.addEventListener('change', () => invalidate());
const loading = () => [viewports.A, viewports.B].some(vp => vp && [...vp.items.values()].some(item => item.status === 'loading'));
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
  $('stats').innerHTML = `${fps ? `<b>${Math.round(fps)}</b> fps` : 'diam (hemat GPU)'}<br>${rows.join('<br>')}`;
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
  if (timeline.exporting) return;   // renderVideo drives the renderers itself
  timelineTick(dt);
  navTick(now);
  handleMovement(dt);
  if (controls.update()) invalidate();
  const list = activeViewports();
  const [width, height] = list[0].resize();
  let resized = false;
  for (const vp of list.slice(1)) vp.resize();
  if (width && height && Math.abs(camera.aspect - width / height) > 1e-4) {
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    resized = true;
  }
  if (!(resized || keys.size || screenshotRequested || timeline.playing || now < renderUntil || loading())) {
    fps = 0;
    updateStats(now);
    return;
  }
  fps = fps ? fps * 0.92 + (1 / Math.max(dt, 1e-3)) * 0.08 : 60;
  updateClipping();
  for (const vp of list) {
    vp.light.position.copy(camera.position);
    vp.light.target.position.copy(controls.target);
    vp.renderer.render(vp.scene, camera);
  }
  if (screenshotRequested) {
    screenshotRequested = false;
    captureScreenshot();
  }
  drawNavGizmo();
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
