// Mimi decoder adapter for decode-worker.js (Pocket specifics only).
import { numel } from './tensors.js';

export async function createDecoder(ort, bytes, { states, latent = 32, samplesPerFrame = 1920, sessionOptions = {} }) {
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', ...sessionOptions });
  return {
    session, frameSize: latent, samplesPerFrame,
    // state_11/12 are [2,B,past,8,64] (batch on axis 1); the other states have batch on axis 0.
    axes: states.map((dims) => (dims.length === 5 ? 1 : 0)),
    initState: () => states.map((dims) => ({ data: new Float32Array(numel(dims)), dims: dims.slice() })),
    async run(latents, B, T, st) {
      const feeds = { latent: new ort.Tensor('float32', latents, [B, T, latent]) };
      st.forEach((s, i) => { feeds['state_' + i] = new ort.Tensor('float32', s.data, s.dims); });
      const out = await session.run(feeds);
      return { pcm: out.pcm.data, states: st.map((_, i) => { const t = out['new_state_' + i]; return { data: t.data, dims: t.dims }; }) };
    },
  };
}
