// Анализ кадров, группы и Атлас — последовательные задания одной обработки.
import { t } from './i18n.js';

// Успех первого этапа ещё не означает, что готовы все результаты.
export function analysisNotice(job, jobs) {
  const r = job.result ?? {};
  const lines = [t('{title}: кадры рассчитаны за {s} с', { title: job.title, s: r.seconds ?? '?' }),
    t('посчитано {computed}, из кэша {cached}, ошибок расчёта кадров: {failed}', { computed: r.computed ?? 0, cached: r.cached ?? 0, failed: r.failed ?? 0 })];
  if (r.device) lines.push(t('модели на {device}', { device: r.device }));
  for (const warning of r.warnings ?? []) lines.push(`⚠ ${warning}`);
  const warnings = r.failed || r.deferred || r.warnings?.length;
  const related = new Set();
  const finish = (kind, pending, text) => ({ kind, pending, text: [...lines, text].join('\n') });
  let id = r.followup_job_id;
  if (!id) return finish(warnings ? 'warn' : 'info', false, t('Статус групп и Атласа — в разделе «Сервер».'));
  const byId = new Map(jobs.map((j) => [j.id, j]));
  while (id && !related.has(id)) {
    related.add(id);
    const next = byId.get(id);
    if (!next) return finish(warnings ? 'warn' : 'info', true, t('Группы и Атлас: уточняется состояние обработки…'));
    if (next.state === 'failed') return finish('error', false, `${t('Обработка не завершена: {title}', { title: next.title })}\n${next.error ?? t('Неизвестная ошибка')}`);
    if (next.state === 'cancelled') return finish('warn', false, t('Обработка остановлена: {title}. Расчёт кадров сохранён.', { title: next.title }));
    if (next.state !== 'done') {
      return finish(warnings ? 'warn' : 'info', true, next.state === 'queued' ? t('{title}: в очереди…', { title: next.title }) : t('{title}: выполняется…', { title: next.title }));
    }
    id = next.result?.followup_job_id;
    // Старый сервер может не прислать связь групп с Атласом: успех не предполагаем.
    if (!id && next.kind !== 'atlas') return finish(warnings ? 'warn' : 'info', false, t('Группы готовы. Статус Атласа — в разделе «Сервер».'));
  }
  if (id) return finish('warn', false, t('Не удалось определить состояние обработки. Проверьте задания в разделе «Сервер».'));
  return finish(warnings ? 'warn' : 'ok', false, warnings ? t('Группы и Атлас готовы; в расчёте кадров есть предупреждения.') : t('Обработка завершена: кадры, группы и Атлас готовы.'));
}

// Ход задания для полоски сверху: short — одна строка («этап 1 из 2 · 31 %»), detail — всё,
// что известно (сообщение сервера целиком, кадры), для подсказки и списка заданий.
export function jobProgress(job) {
  const pct = job.total ? Math.round((100 * job.done) / job.total) : null;
  const message = String(job.message ?? '').trim();
  if (job.state === 'queued') {
    return { pct: null, short: t('в очереди'), detail: message || t('начнётся, когда закончатся задания перед ним') };
  }
  // «этап 1 из 2: карта резкости, лица…» — в строку только «этап 1 из 2»
  let stage = message.split(': ')[0];
  if (stage && String(job.title ?? '').toLowerCase().startsWith(stage.toLowerCase())) stage = '';
  const short = [stage, pct === null ? null : `${pct} %`].filter(Boolean).join(' · ') || t('выполняется');
  const counts = job.total ? t('{done} из {total}', { done: job.done, total: job.total }) : null;
  return { pct, short, detail: [message, counts].filter(Boolean).join('\n') || t('выполняется') };
}
