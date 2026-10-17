// Владелец ресурсов экрана. Работает и пока асинхронный render ещё не завершён.
export class ViewLifetime {
  constructor() { this.controller = new AbortController(); this.cleanups = []; }
  get signal() { return this.controller.signal; }
  get closed() { return this.signal.aborted; }
  check() { this.signal.throwIfAborted(); }
  own(cleanup) {
    if (this.closed) cleanup();
    else this.cleanups.push(cleanup);
    return cleanup;
  }
  dispose() {
    if (this.closed) return;
    this.controller.abort();
    for (const cleanup of this.cleanups.splice(0).reverse()) {
      try { cleanup(); } catch (e) { console.warn(e); }
    }
  }
}
