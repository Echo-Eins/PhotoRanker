// three.js — сторонний модуль без типов (минифицированная сборка в static/vendor): для
// проверки страниц типами он — any, иначе tsc выводил бы типы из минификата (600 ошибок в нём).
declare module "three";
declare module "three/addons/*";
