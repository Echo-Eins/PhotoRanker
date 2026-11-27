// Есть ли WebGL и не программный ли он: без WebGL граф не рисуется — плоский режим
// (flat2d.js). WebKit скрывает имя видеокарты (F0, а): тогда считается, что она настоящая.
import { t } from '../i18n.js';

/** null — настоящая видеокарта; иначе { none: WebGL нет вовсе, text: почему — для показа }. */
export function softwareRenderer() {
  const none = { none: true, text: t('WebGL недоступен') };
  try {
    const gl = document.createElement('canvas').getContext('webgl2') ?? document.createElement('canvas').getContext('webgl');
    if (!gl) return none;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
    if (/swiftshader|llvmpipe|softpipe|software/i.test(name)) return { none: false, text: t('программная отрисовка ({name})', { name }) };
    return null;
  } catch {
    return none;
  }
}
