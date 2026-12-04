// Encoders: PCM16 WAV (anywhere) and Ogg/Opus via WebCodecs (browser only). Plus checks and hashing.

export function stats(audio, sr) {
  let peak = 0, sum = 0;
  for (const v of audio) { const a = Math.abs(v); if (a > peak) peak = a; sum += v * v; }
  return { durationMs: Math.round((audio.length / sr) * 1000), peak: +peak.toFixed(4), rms: +Math.sqrt(sum / Math.max(1, audio.length)).toFixed(5) };
}

export function encodeWav(audio, sr) {
  const b = new ArrayBuffer(44 + audio.length * 2), d = new DataView(b);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) d.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); d.setUint32(4, 36 + audio.length * 2, true); w(8, 'WAVEfmt ');
  d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true);
  d.setUint32(24, sr, true); d.setUint32(28, sr * 2, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true);
  w(36, 'data'); d.setUint32(40, audio.length * 2, true);
  for (let i = 0; i < audio.length; i++) {
    const s = Math.max(-1, Math.min(1, audio[i]));
    d.setInt16(44 + i * 2, Math.round(s < 0 ? s * 32768 : s * 32767), true);
  }
  return new Uint8Array(b);
}

export async function sha256Hex(bytes) {
  const h = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(h), (x) => x.toString(16).padStart(2, '0')).join('');
}

// ---- Ogg/Opus (the container WhatsApp voice notes use) ----
const CRC = (() => { const t = new Uint32Array(256); for (let i = 0; i < 256; i++) { let r = i << 24; for (let j = 0; j < 8; j++) r = (r & 0x80000000) ? ((r << 1) ^ 0x04c11db7) : (r << 1); t[i] = r >>> 0; } return t; })();
function oggPage(serial, seq, granule, flags, packets) {
  const lacing = [];
  for (const p of packets) { let n = p.length; while (n >= 255) { lacing.push(255); n -= 255; } lacing.push(n); }
  const body = packets.reduce((a, p) => a + p.length, 0);
  const page = new Uint8Array(27 + lacing.length + body), d = new DataView(page.buffer);
  page.set([0x4f, 0x67, 0x67, 0x53, 0, flags]);
  d.setBigUint64(6, BigInt(granule), true); d.setUint32(14, serial, true); d.setUint32(18, seq, true);
  page[26] = lacing.length; page.set(lacing, 27);
  let o = 27 + lacing.length; for (const p of packets) { page.set(p, o); o += p.length; }
  let crc = 0; for (const x of page) crc = ((crc << 8) ^ CRC[((crc >>> 24) ^ x) & 0xff]) >>> 0;
  d.setUint32(22, crc, true);
  return page;
}

export const opusSupported = async (sr = 24000) => {
  try {
    if (typeof AudioEncoder === 'undefined') return false;
    return (await AudioEncoder.isConfigSupported({ codec: 'opus', sampleRate: sr, numberOfChannels: 1, bitrate: 32000 })).supported === true;
  } catch { return false; }
};

export async function encodeOggOpus(audio, sr, bitrate = 32000) {
  const packets = [];
  let head = null, err = null;
  const enc = new AudioEncoder({
    output: (chunk, meta) => {
      if (meta?.decoderConfig?.description && !head) head = new Uint8Array(meta.decoderConfig.description.slice ? meta.decoderConfig.description.slice(0) : meta.decoderConfig.description);
      const b = new Uint8Array(chunk.byteLength); chunk.copyTo(b);
      packets.push({ b, dur: Math.round(((chunk.duration ?? 20000) * 48000) / 1e6) });
    },
    error: (e) => { err = e; },
  });
  enc.configure({ codec: 'opus', sampleRate: sr, numberOfChannels: 1, bitrate });
  const FR = 4800;
  for (let i = 0; i < audio.length; i += FR) {
    const slice = audio.slice(i, i + FR);
    enc.encode(new AudioData({ format: 'f32', sampleRate: sr, numberOfFrames: slice.length, numberOfChannels: 1, timestamp: Math.round((i / sr) * 1e6), data: slice }));
  }
  await enc.flush(); enc.close();
  if (err) throw err;
  if (!head) { // build OpusHead ourselves if the encoder gave no description
    head = new Uint8Array(19); const d = new DataView(head.buffer);
    head.set(new TextEncoder().encode('OpusHead')); head[8] = 1; head[9] = 1; d.setUint16(10, 312, true); d.setUint32(12, sr, true);
  }
  const preSkip = new DataView(head.buffer, head.byteOffset).getUint16(10, true);
  const vendor = new TextEncoder().encode('tts-engine-probe');
  const tags = new Uint8Array(8 + 4 + vendor.length + 4); tags.set(new TextEncoder().encode('OpusTags'));
  new DataView(tags.buffer).setUint32(8, vendor.length, true); tags.set(vendor, 12);
  const serial = 0x74747331, pages = [oggPage(serial, 0, 0, 2, [head]), oggPage(serial, 1, 0, 0, [tags])];
  const total = Math.round((audio.length / sr) * 48000) + preSkip;
  let granule = 0, seq = 2;
  for (let i = 0; i < packets.length; i += 50) {
    const group = packets.slice(i, i + 50), last = i + 50 >= packets.length;
    granule += group.reduce((a, p) => a + p.dur, 0);
    pages.push(oggPage(serial, seq++, last ? Math.min(granule, total) : granule, last ? 4 : 0, group.map((p) => p.b)));
  }
  const out = new Uint8Array(pages.reduce((a, p) => a + p.length, 0));
  let o = 0; for (const p of pages) { out.set(p, o); o += p.length; }
  return out;
}
