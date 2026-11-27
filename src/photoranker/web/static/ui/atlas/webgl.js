// Есть ли WebGL и не программный ли он: без WebGL граф не рисуется — плоский режим
// (flat2d.js). WebKit скрывает имя видеокарты (F0, а): тогда считается, что она настоящая.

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
