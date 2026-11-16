"""Optional quiet stereo ambience (V key). Muted by default; never blocks the demo.

Everything is synthesised at startup (no files): a slow, seamlessly looping
drone, plus a soft chime when a thread or a triangle forms.
"""
import math
import random

import numpy as np
import pygame

import config


class Ambience:
    def __init__(self):
        self.ok = False
        self.on = False
        self.err = ""
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 1024)
            self.sr, _, self.ch = pygame.mixer.get_init()
            self.drone = self._drone()
            self.notes = [self._chime(f) for f in (392.0, 440.0, 523.25, 587.33, 659.25)]  # G A C D E
            self.chord = self._chime(329.63, extra=(415.3, 493.88))
            self.vol = config.SOUND["volume"]
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.err = str(e)
        if self.ok and config.SOUND["enabled_at_start"]:
            self.toggle()

    def _sound(self, left, right):
        st = np.stack([left, right], 1) if self.ch == 2 else ((left + right) / 2)[:, None]
        a = np.ascontiguousarray((np.clip(st, -1, 1) * 32767).astype(np.int16))
        if self.ch == 1:
            a = a[:, 0].copy()
        return pygame.sndarray.make_sound(a)

    def _drone(self, dur=24.0):
        n = int(self.sr * dur)
        t = np.arange(n) / self.sr
        left = np.zeros(n)
        right = np.zeros(n)
        voices = [(110.0, 0.0, 1), (164.8, 1.3, 2), (220.0, 2.1, 1), (277.2, 0.7, 3), (329.6, 2.9, 2)]
        for f, ph, k in voices:
            f = round(f * dur) / dur                      # whole cycles: the loop is seamless
            amp = 0.55 + 0.45 * np.sin(2 * math.pi * k * t / dur + ph)
            pan = 0.5 + 0.35 * np.sin(2 * math.pi * t / dur + ph * 2)
            v = np.sin(2 * math.pi * f * t + ph) * amp / len(voices)
            left += v * (1 - pan)
            right += v * pan
        peak = max(np.abs(left).max(), np.abs(right).max(), 1e-6)
        return self._sound(left / peak * 0.22, right / peak * 0.22)

    def _chime(self, f, extra=(), dur=3.0):
        n = int(self.sr * dur)
        t = np.arange(n) / self.sr
        env = np.exp(-t * 1.6) * np.minimum(1, t * 200)
        sig = np.sin(2 * math.pi * f * t) + 0.3 * np.sin(2 * math.pi * f * 2 * t)
        for e in extra:
            sig += 0.8 * np.sin(2 * math.pi * e * t)
        sig = sig * env / (1.3 + 0.8 * len(extra)) * 0.18
        return self._sound(sig * 0.9, sig)

    def toggle(self):
        if not self.ok:
            return False
        self.on = not self.on
        if self.on:
            self.drone.set_volume(self.vol)
            self.drone.play(loops=-1, fade_ms=2500)
        else:
            self.drone.fadeout(1500)
        return self.on

    def event(self, kind):
        if not (self.ok and self.on):
            return
        try:
            if kind == "link":
                s = random.choice(self.notes)
            elif kind == "triangle":
                s = self.chord
            else:
                return
            s.set_volume(self.vol * 0.8)
            s.play()
        except Exception:  # noqa: BLE001
            pass
