// Очередь решений и подтверждённая история. Один движок для сетки, просмотра и Атласа.
// Запись атомарна; inverse меняет только те поля, которые меняла исходная команда.
import { t } from './i18n.js';

export class DecisionJournal {
  constructor({ read, paint, write, refresh = async () => {}, prepare = async () => {}, limit = 500 }) {
    Object.assign(this, { read, paint, write, refresh, prepare, limit });
    this.done = [];
    this.undone = [];
    this.pending = 0;
    /** @type {Promise<unknown>} */
    this.idle = Promise.resolve();
  }

  /** @template T @param {() => Promise<T>} run */
  enqueue(run) {
    this.pending++;
    const result = this.idle.then(run);
    this.idle = result.catch(() => {}).finally(() => { this.pending--; });
    return result;
  }

  execute(keys, change) {
    return this.enqueue(async () => {
      keys = [...new Set(keys)];
      await this.prepare(keys);
      const step = keys.map((key) => {
        const old = this.read(key);
        if (!old) throw new Error(t('Кадр больше не доступен. Обновите съёмку.'));
        const patch = typeof change === 'function' ? change(old) : change;
        const fields = Object.keys(patch).filter((f) => old[f] !== patch[f]);
        return { key, before: Object.fromEntries(fields.map((f) => [f, old[f]])), after: Object.fromEntries(fields.map((f) => [f, patch[f]])) };
      }).filter((item) => Object.keys(item.after).length);
      if (!step.length) return false;
      await this.send(step);
      this.done.push(step);
      if (this.done.length > this.limit) this.done.shift();
      this.undone.length = 0;
      return true;
    });
  }

  undo() { return this.move(this.done, this.undone, true); }
  redo() { return this.move(this.undone, this.done, false); }

  move(from, to, inverse) {
    return this.enqueue(async () => {
      const original = from.at(-1);
      if (!original) return false;
      await this.prepare(original.map((x) => x.key));
      const step = inverse ? original.map(({ key, before, after }) => ({ key, before: after, after: before })) : original;
      await this.send(step);
      from.pop();
      to.push(original);
      return true;
    });
  }

  async send(step) {
    const rollback = step.map(({ key, after }) => ({ key, value: Object.fromEntries(Object.keys(after).map((f) => [f, this.read(key)?.[f]])) }));
    this.paint(step.map(({ key, after }) => ({ key, value: after })));
    try {
      const confirmed = await this.write(step.map(({ key, before, after }) => ({ key, expected: before, ...after })));
      this.paint(confirmed);
    } catch (error) {
      this.paint(rollback);
      // После неопределённого сетевого исхода свериться с сервером. Ошибка записи
      // остаётся ошибкой даже если перечитывание удалось; ложного успеха нет.
      await this.refresh().catch(() => {});
      throw error;
    }
  }
}
