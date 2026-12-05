//! WAV in/out. Output streams (header patched at the end when seekable). Input: any PCM/float WAV
//! (other formats through ffmpeg when it is installed), mixed to mono and resampled to 44.1 kHz
//! with the same windowed-sinc kernel as torchaudio.functional.resample (the release processor).

use crate::store::Res;
use std::io::{Seek, SeekFrom, Write};

pub struct WavWriter<W: Write> {
    w: W,
    bits: u16,
    rate: u32,
    frames: u64,
    seekable: bool,
}

impl<W: Write + Seek> WavWriter<W> {
    pub fn finish_seek(mut self) -> Res<u64> {
        self.w.flush().map_err(|e| e.to_string())?;
        if self.seekable {
            let data = self.frames * (self.bits as u64 / 8);
            self.w.seek(SeekFrom::Start(4)).map_err(|e| e.to_string())?;
            self.w.write_all(&((36 + data).min(u32::MAX as u64) as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            self.w.seek(SeekFrom::Start(40)).map_err(|e| e.to_string())?;
            self.w.write_all(&(data.min(u32::MAX as u64) as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            self.w.flush().map_err(|e| e.to_string())?;
        }
        Ok(self.frames)
    }
}

impl<W: Write> WavWriter<W> {
    /// bits: 16 or 24 (PCM) or 32 (IEEE float).
    pub fn new(mut w: W, rate: u32, bits: u16, seekable: bool) -> Res<WavWriter<W>> {
        let fmt: u16 = if bits == 32 { 3 } else { 1 };
        let ba = bits / 8;
        let mut h = Vec::with_capacity(44);
        h.extend_from_slice(b"RIFF");
        h.extend_from_slice(&u32::MAX.to_le_bytes());
        h.extend_from_slice(b"WAVEfmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&fmt.to_le_bytes());
        h.extend_from_slice(&1u16.to_le_bytes());
        h.extend_from_slice(&rate.to_le_bytes());
        h.extend_from_slice(&(rate * ba as u32).to_le_bytes());
        h.extend_from_slice(&ba.to_le_bytes());
        h.extend_from_slice(&bits.to_le_bytes());
        h.extend_from_slice(b"data");
        h.extend_from_slice(&u32::MAX.to_le_bytes());
        w.write_all(&h).map_err(|e| e.to_string())?;
        Ok(WavWriter { w, bits, rate, frames: 0, seekable })
    }

    pub fn write(&mut self, s: &[f32]) -> Res<()> {
        let mut b = Vec::with_capacity(s.len() * (self.bits as usize / 8));
        for &v in s {
            let v = v.clamp(-1.0, 1.0);
            match self.bits {
                16 => b.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes()),
                24 => {
                    let x = (v as f64 * 8388607.0).round() as i32;
                    b.extend_from_slice(&x.to_le_bytes()[..3]);
                }
                _ => b.extend_from_slice(&v.to_le_bytes()),
            }
        }
        self.w.write_all(&b).map_err(|e| e.to_string())?;
        self.frames += s.len() as u64;
        Ok(())
    }

    pub fn flush(&mut self) -> Res<()> {
        self.w.flush().map_err(|e| e.to_string())
    }

    #[allow(dead_code)]
    pub fn rate(&self) -> u32 {
        self.rate
    }
}

/// Decodes a WAV file to mono f32 and its sample rate.
pub fn read_wav(bytes: &[u8]) -> Res<(Vec<f32>, u32)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut i = 12;
    let (mut fmt, mut ch, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let len = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()) as usize;
        let body = &bytes[i + 8..(i + 8 + len).min(bytes.len())];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("bad WAV fmt chunk".into());
            }
            fmt = u16::from_le_bytes([body[0], body[1]]);
            ch = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
            if fmt == 0xFFFE && body.len() >= 26 {
                fmt = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            if ch == 0 || rate == 0 || !matches!(bits, 8 | 16 | 24 | 32 | 64) {
                return Err(format!("unsupported or missing WAV format ({ch} channels, {rate} Hz, {bits} bits)"));
            }
            let bps = bits as usize / 8;
            let n = body.len() / (bps * ch as usize);
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut acc = 0f32;
                for c in 0..ch as usize {
                    let o = (f * ch as usize + c) * bps;
                    let s = &body[o..o + bps];
                    acc += match (fmt, bits) {
                        (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                        (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                        (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
                        (1, 32) => i32::from_le_bytes(s.try_into().unwrap()) as f32 / 2147483648.0,
                        (3, 32) => f32::from_le_bytes(s.try_into().unwrap()),
                        (3, 64) => f64::from_le_bytes(s.try_into().unwrap()) as f32,
                        _ => return Err(format!("unsupported WAV encoding (format {fmt}, {bits} bits)")),
                    };
                }
                out.push(acc / ch as f32);
            }
            return Ok((out, rate));
        }
        i += 8 + len + (len & 1);
    }
    Err("WAV has no data chunk".into())
}

/// Loads any audio file as 44.1 kHz mono: WAV natively, anything else via ffmpeg if available.
pub fn load_audio(path: &std::path::Path) -> Res<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // exotic rates (e.g. 48001 Hz) would need a huge polyphase table here; ffmpeg resamples those
    let native = read_wav(&bytes).ok().filter(|&(_, r)| { let g = gcd(r, 44100); r / g <= 1000 && 44100 / g <= 1000 });
    let (pcm, rate) = match native {
        Some(v) => v,
        None => {
            let out = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-i"]).arg(path)
                .args(["-ac", "1", "-ar", "44100", "-f", "f32le", "-"])
                .output()
                .map_err(|_| format!("{}: not a WAV file this tool reads, and ffmpeg is not installed to convert it", path.display()))?;
            if !out.status.success() {
                return Err(format!("ffmpeg could not read {}: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim()));
            }
            (out.stdout.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), 44100)
        }
    };
    if pcm.is_empty() {
        return Err(format!("{}: no audio", path.display()));
    }
    Ok(if rate == 44100 { pcm } else { resample(&pcm, rate, 44100) })
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    let g = gcd(from, to);
    let (orig, new) = ((from / g) as usize, (to / g) as usize);
    let lw = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (lw * orig as f64 / base).ceil() as usize;
    let klen = 2 * width + orig;
    let mut kern = vec![0f32; new * klen];
    for j in 0..new {
        for i in 0..klen {
            let idx = (i as f64 - width as f64) / orig as f64;
            let mut t = (-(j as f64) / new as f64 + idx) * base;
            t = t.clamp(-lw, lw);
            let win = (t * std::f64::consts::PI / lw / 2.0).cos().powi(2);
            let tp = t * std::f64::consts::PI;
            let s = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            kern[j * klen + i] = (s * win * base / orig as f64) as f32;
        }
    }
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0f32, width + orig));
    let frames = (padded.len() - klen) / orig + 1;
    let target = ((new * x.len()) as f64 / orig as f64).ceil() as usize;
    let mut out = Vec::with_capacity(target);
    'o: for f in 0..frames {
        let seg = &padded[f * orig..f * orig + klen];
        for j in 0..new {
            if out.len() >= target {
                break 'o;
            }
            out.push(seg.iter().zip(&kern[j * klen..(j + 1) * klen]).map(|(a, b)| a * b).sum());
        }
    }
    out
}
