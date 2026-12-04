// The AI helper's background worker, shipped as a plain module file (public/ai/worker.js). It is
// not bundled with the rest of the app, so it needs no hidden start-up settings, and the large AI
// library is only fetched when the helper is used. It asks only for public model files from the
// host the page names; nothing from the person's projects is ever sent anywhere.
// Messages are described in src/lib/ai/protocol.ts.
import { env, pipeline } from "./transformers.web.js";

let generator;

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "load") {
      env.allowLocalModels = false;
      env.remoteHost = msg.host;
      env.backends.onnx.wasm.wasmPaths = msg.wasmPath;
      const loaded = new Map();
      generator = await pipeline("text-generation", msg.modelId, {
        dtype: msg.dtype,
        device: "webgpu",
        progress_callback: (p) => {
          if (p.status === "progress" && p.file && typeof p.loaded === "number") {
            loaded.set(p.file, p.loaded);
            let total = 0;
            for (const v of loaded.values()) total += v;
            self.postMessage({ type: "progress", loaded: total });
          }
        },
      });
      // A short warm-up so the first real request is not slowed by compiling the graphics code.
      await generator([{ role: "user", content: "Hello." }], {
        max_new_tokens: 4,
        do_sample: false,
      });
      self.postMessage({ type: "ready" });
    } else if (msg.type === "generate") {
      if (!generator) throw new Error("The AI helper is not loaded.");
      const started = performance.now();
      const out = await generator(msg.messages, {
        max_new_tokens: msg.maxNewTokens,
        do_sample: false,
        repetition_penalty: 1.05,
      });
      const last = out[0].generated_text.at(-1);
      self.postMessage({
        type: "result",
        id: msg.id,
        text: (last && last.content) || "",
        ms: Math.round(performance.now() - started),
      });
    }
  } catch (error) {
    self.postMessage({
      type: "error",
      id: msg.type === "generate" ? msg.id : undefined,
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
