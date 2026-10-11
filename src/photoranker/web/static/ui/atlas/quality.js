// Качество под видеокарту (docs/ATLAS.md, раздел 4): цена кадра по многим кадрам; дорого —
// плотность отрисовки ×0,75, затем ×0,5; всё равно дорого или видеокарта программная —
// предложить плоский режим. WebKit скрывает имя видеокарты и огрубляет таймер (F0, а) —
// поэтому решают интервалы между кадрами при непрерывном движении, усреднённые по 90 кадрам.

const WINDOW = 90;

export function softwareRenderer() {
  try {
    const gl = document.createElement('canvas').getContext('webgl2') ?? document.createElement('canvas').getContext('webgl');
    if (!gl) return 'WebGL недоступен';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
    if (/swiftshader|llvmpipe|softpipe|software/i.test(name)) return `программная отрисовка (${name})`;
    return null;
  } catch {
    return 'WebGL недоступен';
  }
}

export class Quality {
  constructor(renderer, onSlow) {
    this.renderer = renderer;
    this.onSlow = onSlow;
    this.samples = [];
    this.last = 0;
    this.steps = [1, 0.75, 0.5];
    this.step = 0;
    renderer.onFrame = (t0) => this.frame(t0);
  }

  frame(t0) {
    const continuous = this.renderer.animations.size > 0 || this.last && t0 - this.last < 100;
    if (this.last && continuous) this.samples.push(t0 - this.last);
    this.last = t0;
    if (this.samples.length < WINDOW) return;
    const sorted = [...this.samples].sort((a, b) => a - b);
    const p95 = sorted[Math.floor(sorted.length * 0.95)];
    const median = sorted[Math.floor(sorted.length / 2)];
    this.samples = [];
    this.report = { p95, median, ratio: this.steps[this.step] };
    if (p95 > 22 && this.step < this.steps.length - 1 && this.renderer.setPixelRatio) {
      this.step++;
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2) * this.steps[this.step]);
    } else if (median > 50 && this.step === this.steps.length - 1) {
      this.onSlow?.(`кадр ≈ ${Math.round(median)} мс даже при сниженной плотности`);
    } else if (p95 < 9 && this.step > 0) {
      this.step--;
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2) * this.steps[this.step]);
    }
  }
}
