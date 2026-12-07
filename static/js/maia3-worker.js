// Runs maia3 (23M parameters) off the main thread so the board and clocks stay responsive.
const ORT_DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.0/dist/';
importScripts(ORT_DIST + 'ort.min.js');
// In a worker ORT can't tell where its script came from and looks for its .wasm/.mjs files next to this file;
// point it at the CDN it was loaded from.
ort.env.wasm.wasmPaths = ORT_DIST;

let session = null;

self.onmessage = async ({ data }) => {
    try {
        if (data.type === 'load') {
            session = await ort.InferenceSession.create(data.bytes, { executionProviders: ['wasm'] });
            self.postMessage({ type: 'loaded' });
        } else if (data.type === 'predict') {
            const feeds = {
                tokens: new ort.Tensor('float32', data.tokens, [1, 64, 96]),
                self_elo: new ort.Tensor('int64', BigInt64Array.from([BigInt(data.selfElo)]), [1]),
                oppo_elo: new ort.Tensor('int64', BigInt64Array.from([BigInt(data.oppoElo)]), [1]),
            };
            const out = await session.run(feeds);
            const logits = out.move_logits.data;
            self.postMessage({ type: 'logits', id: data.id, logits }, [logits.buffer]);
        }
    } catch (e) {
        self.postMessage({ type: 'error', id: data.id, message: String(e) });
    }
};
