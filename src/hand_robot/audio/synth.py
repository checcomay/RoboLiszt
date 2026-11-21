"""Acoustic-style additive piano synthesis (pure NumPy/SciPy, drop-in compatible).

Models the main acoustic cues of a felt-hammer grand piano rather than a plucked string:
  - Inharmonic partials  f_n = n f0 sqrt(1 + B n^2)  with piano-grade stiffness B(midi).
  - Felt-hammer low-pass spectral envelope (finite contact time) + strike-point notch (~1/7.3):
    suppresses the harsh upper buzz and makes brightness respond naturally to MIDI velocity.
  - Two-stage decay (fast prompt sound -> warm singing sustain) with rapid damping of high partials.
  - Coherent-onset trichord unison strings (slight detuning -> gentle singing beating without metallic phase smear).
  - Warm low-passed felt/wood hammer thump + subtle soundboard/room body resonance.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter

from hand_robot.piano.layout import freq

T60_MAX = 8.0  # s, longest rendered note


def midi_velocity_from_speed(speed: float, speed_min: float = 0.015, speed_max: float = 0.18) -> int:
    """Key descent speed [m/s] -> MIDI velocity 1..127 on a log scale."""
    if speed <= 0:
        return 1
    v = 20.0 + 107.0 * np.log(speed / speed_min) / np.log(speed_max / speed_min)
    return int(np.clip(round(v), 1, 127))


def release_fade(n: int, sr: int, tau: float) -> np.ndarray:
    return np.exp(-np.arange(n) / (tau * sr)).astype(np.float32)


def _soft_room_ambience(x: np.ndarray, sr: int, wet: float = 0.12) -> np.ndarray:
    """Subtle low-passed early reflections (wooden soundboard + small room warmth, zero latency)."""
    if len(x) < 64 or wet <= 0.0:
        return x
    # Prime-like reflection delays [ms] and gains
    taps = ((17.0, 0.45), (29.0, 0.34), (43.0, 0.25), (61.0, 0.18))
    ref = np.zeros_like(x)
    for ms, g in taps:
        d = int(round(ms * 1e-3 * sr))
        if d < len(x):
            ref[d:] += g * x[:-d]
    # Warm low-pass on reflections (~1.8 kHz) so only body warmth lingers
    b, a = butter(2, min(1800.0 / (0.5 * sr), 0.9), btype="low")
    ref = lfilter(b, a, ref)
    return x + wet * ref


class PianoSynth:
    def __init__(self, sr: int = 44100, a4: float = 440.0):
        self.sr, self.a4 = sr, a4
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    @staticmethod
    def _layer(vel: int) -> int:
        return int(np.clip(round(vel / 8.0), 1, 16))

    def render(self, m: int, vel: int) -> np.ndarray:
        """Mono float32 note with peak <= gain(vel) <= 1, cached per (note, 16 velocity layers)."""
        key = (m, self._layer(vel))
        if key not in self._cache:
            self._cache[key] = self._render(m, min(self._layer(vel) * 8, 127))
        return self._cache[key]

    def _render(self, m: int, vel: int) -> np.ndarray:
        sr = self.sr
        v = float(np.clip(vel, 1, 127)) / 127.0
        f0 = freq(m, self.a4)

        # Natural register-dependent sustain time
        t60 = float(np.clip(11.5 * 2.0 ** (-(m - 21) / 24.0), 1.4, 11.5))
        dur = min(1.10 * t60, T60_MAX)
        t = np.arange(int(dur * sr), dtype=np.float64) / sr

        # Realistic grand-piano string inharmonicity
        B = float(np.clip(1.2e-4 * 2.0 ** ((m - 60) / 13.0), 2.5e-5, 8.0e-4))

        # Felt-hammer low-pass cutoff: soft touch = warm/mellow, forte = clear/rich
        fc_vel = 540.0 * (7.2 ** v)
        fc = max(fc_vel, (1.8 + 2.8 * v) * f0)

        # Spectral slope + strike point at ~1/7.3 of string length (notches dissonant 7th partial)
        p = 2.05 - 0.45 * v
        beta = 1.0 / 7.3
        strike_norm = abs(np.sin(np.pi * beta))

        # Bass strings radiate slightly less fundamental relative to partials 2-3
        bass_fund = 1.0 - 0.28 * float(np.clip((55 - m) / 24.0, 0.0, 1.0))

        tau_slow_1 = t60 / 6.908
        tau_fast_1 = 0.22 * tau_slow_1

        # Felt hammer compression onset: 2.5 ms (ff) to 6.5 ms (pp)
        t_att = 0.0025 + 0.0040 * (1.0 - v)
        att_env = 1.0 - np.exp(-t / t_att)

        # Slight pitch drop on loud attacks (string tension relaxation, ~1-3 cents over 40 ms)
        pitch_env = 1.0 + (0.0014 * (v ** 1.6)) * np.exp(-t / 0.035)

        sig = np.zeros_like(t)
        rng = np.random.default_rng(m * 31 + vel)

        # Unison string count: trichord above A2, bichord/monochord in low bass
        trichord = m >= 45
        base_detune = 0.00050 if trichord else 0.00032  # ~0.85 cents -> gentle singing chorus

        for n in range(1, 25):
            fn = n * f0 * np.sqrt(1.0 + B * n * n)
            if fn > min(0.42 * sr, 11000.0):
                break

            # Hammer contact low-pass + strike-point weighting + harmonic slope
            strike = abs(np.sin(np.pi * n * beta)) / strike_norm
            strike = 0.08 + 0.92 * strike
            h_lp = (1.0 + (fn / fc) ** 2) ** -1.4
            amp = (n ** -p) * strike * h_lp
            if n == 1:
                amp *= bass_fund
            if amp < 1.5e-4:
                continue

            # Two-stage decay: upper partials melt away quickly into warm fundamental sustain
            scale = 1.0 / (1.0 + 0.20 * (n - 1) ** 1.55)
            tau_f = max(tau_fast_1 * scale, 0.012)
            tau_s = max(tau_slow_1 * scale, 0.045)
            w_fast = min(0.42 + 0.065 * (n - 1), 0.90)
            env = w_fast * np.exp(-t / tau_f) + (1.0 - w_fast) * np.exp(-t / tau_s)

            # Coherent-onset trichord unison: starts in phase (solid body), then beats softly
            d = base_detune * (0.85 + 0.30 * rng.random())
            ph0 = rng.uniform(-0.18, 0.18)  # nearly in-phase at strike
            w0 = 2.0 * np.pi * fn
            phase = w0 * t * pitch_env + ph0
            if trichord:
                # Exact 3-string sum: center + (+d) + (-d) with coherent attack
                unison = np.sin(phase) * (0.44 + 0.56 * np.cos(w0 * d * t))
            else:
                unison = np.sin(phase) * np.cos(0.5 * w0 * d * t)

            sig += amp * env * unison

        sig *= att_env

        # Warm wooden/felt hammer thump (120-500 Hz, NOT a bright plectrum click)
        noise = rng.standard_normal(len(t))
        f_thump = min(220.0 + 380.0 * v, 0.4 * sr)
        b_th, a_th = butter(2, [min(70.0 / (0.5 * sr), 0.1), f_thump / (0.5 * sr)], btype="band")
        thump = lfilter(b_th, a_th, noise) * np.exp(-t / 0.015) * (1.0 - np.exp(-t / 0.0015))

        sig_peak = max(float(np.abs(sig).max()), 1e-12)
        th_peak = max(float(np.abs(thump).max()), 1e-12)
        sig = sig / sig_peak + (0.075 * (v ** 1.25)) * (thump / th_peak)

        # Gentle soundboard low-pass polish (removes any residual synthetic edge)
        f_board = min(2600.0 + 4200.0 * v, 0.44 * sr)
        b_lp, a_lp = butter(2, f_board / (0.5 * sr), btype="low")
        sig = lfilter(b_lp, a_lp, sig)

        sig /= max(float(np.abs(sig).max()), 1e-12)
        gain = 0.07 + 0.93 * (v ** 1.45)
        return (sig * gain).astype(np.float32)


def render_events(events, synth: PianoSynth, release_time: float = 0.08, tail: float = 1.0, master_gain: float = 0.8):
    """Offline mix. events: [(t_on, midi, velocity, t_off or None)] -> float32 mono array (soft-limited)."""
    sr = synth.sr
    if not events:
        return np.zeros(1, dtype=np.float32)
    end = 0.0
    for t_on, m, vel, t_off in events:
        end = max(end, t_off + 6 * release_time if t_off is not None else t_on + len(synth.render(m, vel)) / sr)
    out = np.zeros(int((end + tail) * sr) + 1, dtype=np.float64)
    for t_on, m, vel, t_off in events:
        s = synth.render(m, vel).astype(np.float64)
        k = int(round(t_on * sr))
        if t_off is not None:
            ko = max(int((t_off - t_on) * sr), 0)
            s = s[: ko + int(6 * release_time * sr)].copy()
            s[ko:] *= release_fade(len(s) - ko, sr, release_time)
        out[k:k + len(s)] += s[: len(out) - k]
    out = _soft_room_ambience(out, sr, wet=0.12)
    return np.tanh(master_gain * out).astype(np.float32)


def write_wav(path, x: np.ndarray, sr: int):
    import wave

    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())