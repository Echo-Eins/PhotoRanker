// Английский словарь интерфейса (docs/I18N.md): ключ — русская строка из кода, значение —
// перевод; формы при числе — по ключу «кадр|кадра|кадров»: [единственное, множественное].
// Части — по экранам, чтобы правки разных экранов не сталкивались; ключ в двух частях —
// одинаковый перевод (проверяет tools/i18n_check.py).
import atlas from './en-atlas.js';
import common from './en-common.js';
import guide from './en-guide.js';
import shoot from './en-shoot.js';
import system from './en-system.js';
import viewer from './en-viewer.js';
import studio from './en-studio.js';

export default { ...common, ...shoot, ...viewer, ...system, ...atlas, ...guide, ...studio };
