export const uid = () =>
  globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
export const path = (id) => '/api/orders/' + encodeURIComponent(id);
export const imageUrl = (id, index) => path(id) + '/images/' + index + '.jpg';

export async function api(url, body) {
  const abort = new AbortController();
  const ms = url.endsWith('/mass-route')
    ? 600000
    : body?.analysis === 'auto'
      ? 330000
      : url.endsWith('/reference-assist')
        ? 90000
        : 40000;
  const timer = setTimeout(() => abort.abort(), ms);
  try {
    const response = await fetch(url, {
      cache: 'no-store',
      signal: abort.signal,
      ...(body && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 409 && url.endsWith('/capture') &&
          /^这张照片(?:已用过|与已提交的视图几乎相同)/.test(data?.error)) {
        throw Object.assign(new Error('补拍角度和已有照片太接近，已保留原估重。请换个方向拍摄。'),
          { status: 409, data, duplicateView: true });
      }
      const msg =
        response.status === 429
          ? '服务繁忙，请稍后重试。'
          : response.status === 409
            ? '这条记录已变化，请刷新记录。'
            : response.status === 422
              ? '请核对照片、参照物和输入的尺寸。'
              : '暂时无法完成，请稍后再试。';
      throw Object.assign(new Error(msg), { status: response.status, data });
    }
    return data;
  } catch (error) {
    if (error.status) throw error;
    throw new Error('连接中断，暂时无法确认操作结果。');
  } finally {
    clearTimeout(timer);
  }
}

// Retry only the interrupted command, preserving both its original body and continuation.
export function createWriter(send = api) {
  let pending = null;
  async function run(command) {
    let updated;
    try {
      updated = await send(command.url, command.payload);
    } catch (error) {
      if (
        error.data?.order_state ||
        (error.status === 503 && !error.data?.retryable) ||
        (error.status >= 400 && error.status < 500)
      )
        pending = null;
      if (error.data?.order_state && command.url.endsWith('/capture')) {
        return command.next(await send(command.url.slice(0, -8)), error.data);
      }
      throw error;
    }
    pending = null;
    return command.next(updated);
  }
  return {
    get pending() {
      return Boolean(pending);
    },
    retry() {
      if (pending) return run(pending);
    },
    post(url, body, next) {
      if (pending) throw new Error('请先重试之前的提交。');
      pending = { url, payload: { ...body, request_id: uid() }, next };
      return run(pending);
    },
  };
}
