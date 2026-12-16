// Promise-based client for the worker that hosts the bot.
export function startBot({ onProgress, onReady, onFailed }) {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  const waiting = new Map();
  let nextId = 1;

  worker.onmessage = ({ data }) => {
    if (data.type === "progress") onProgress(data.part, data.state);
    else if (data.type === "ready") onReady();
    else if (data.type === "failed") onFailed(data.error);
    else {
      const { resolve, reject } = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) reject(new Error(data.error));
      else resolve(data.value);
    }
  };
  worker.onerror = (e) => onFailed(e.message || "the worker could not start");

  return (name, method, ...args) => new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, name, method, args });
  });
}
