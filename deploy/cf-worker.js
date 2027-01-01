const PRIMARY = "https://devanshs-macbook-pro.tail5f3ba5.ts.net";
const BACKUP = "https://penguin.tail5f3ba5.ts.net";
const PRIMARY_TIMEOUT_MS = 2500;

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const suffix = url.pathname + url.search;
    const isStream = url.pathname === "/api/chat" || url.pathname === "/api/tts";

    const method = request.method;
    const bodyBuf = method === "GET" || method === "HEAD" ? null : await request.arrayBuffer();

    const makeHeaders = (base) => {
      const headers = new Headers(request.headers);
      headers.set("Host", new URL(base).host);
      headers.delete("cf-connecting-ip");
      headers.delete("cf-ray");
      headers.delete("cf-visitor");
      return headers;
    };

    const tryOrigin = async (base, timeoutMs) => {
      const controller = new AbortController();
      const timer = timeoutMs ? setTimeout(() => controller.abort(), timeoutMs) : null;
      try {
        const res = await fetch(base + suffix, {
          method,
          headers: makeHeaders(base),
          body: bodyBuf,
          signal: controller.signal,
          redirect: "manual",
        });
        if (timer) clearTimeout(timer);
        if (res.status >= 500) {
          throw new Error(`origin ${res.status}`);
        }
        return res;
      } catch (err) {
        if (timer) clearTimeout(timer);
        throw err;
      }
    };

    try {
      return await tryOrigin(PRIMARY, isStream ? 4000 : PRIMARY_TIMEOUT_MS);
    } catch (_) {
      return await tryOrigin(BACKUP, 0);
    }
  },
};
