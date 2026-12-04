// Status probe for the interim page: isolation, WebGPU, WebMCP, and a cross-origin Hugging Face fetch.
const out = document.getElementById('out');
const rows = [];
const line = (ok, text) => { rows.push((ok ? '✓ ' : '✗ ') + text); out.textContent = rows.join('\n'); };
line(crossOriginIsolated, 'crossOriginIsolated: ' + crossOriginIsolated);
line(true, 'WebGPU: ' + ('gpu' in navigator ? 'available' : 'not available'));
line(true, 'WebMCP (document.modelContext): ' + ('modelContext' in document ? 'available' : 'not available'));
try {
  const r = await fetch('https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/config.json');
  line(r.ok, 'Hugging Face fetch: HTTP ' + r.status);
} catch (err) {
  line(false, 'Hugging Face fetch: ' + err.message);
}
window.__interim = { done: true, rows };
