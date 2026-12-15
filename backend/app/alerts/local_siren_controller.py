import io
import math
import logging
import os
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Optional, Dict, Any

log = logging.getLogger('gate.alerts.local_siren')

class LocalSirenController:
    """
    Host System Audio Siren Controller.
    Plays a loud, pulsating emergency siren alarm directly through the Windows
    default audio device (laptop/PC speakers and headphones) via Windows Multimedia.
    """

    def __init__(self, wav_file: Optional[Path] = None):
        self._lock = threading.Lock()
        self._active = False
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

        if wav_file is None:
            base_dir = Path(__file__).resolve().parents[2]
            wav_file = base_dir / "data" / "siren_alert.wav"
        self._wav_file = Path(wav_file)
        self._ensure_wav_file()

    def _ensure_wav_file(self):
        """Synthesize a clean, loud, 16-bit PCM undulating siren WAV if missing."""
        try:
            if self._wav_file.is_file() and self._wav_file.stat().st_size >= 70000:
                return

            self._wav_file.parent.mkdir(parents=True, exist_ok=True)
            sample_rate = 44100
            duration = 0.8  # 0.8s fast undulating sweep cycle
            num_samples = int(sample_rate * duration)

            with wave.open(str(self._wav_file), 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)

                phase = 0.0
                for i in range(num_samples):
                    t = i / sample_rate
                    # Emergency siren sweep: 700Hz to 1500Hz
                    freq = 1100 + 400 * math.sin(2 * math.pi * t / duration)
                    phase += 2 * math.pi * freq / sample_rate
                    # Maximum loud amplitude (30000 / 32767)
                    sample = int(30000 * math.sin(phase))
                    wf.writeframesraw(struct.pack('<h', sample))

            log.info('siren_wav_generated: %s (size=%d bytes)', self._wav_file, self._wav_file.stat().st_size)
        except Exception as exc:
            log.warning('failed_to_generate_siren_wav: %s', exc)

    def start(self, duration_seconds: float = 8.0) -> bool:
        """
        Start the local machine siren sound on host speakers for duration_seconds.
        Plays repeated fast undulating siren sweeps synchronously in a dedicated
        background worker thread so it never gets cut off by calling-thread termination.
        """
        with self._lock:
            # Stop any existing playback and cancel timer
            self._stop_internal()

            self._active = True
            self._last_error = None
            self._stop_event.clear()

            def _play_loop():
                try:
                    import winsound
                    end_time = time.time() + duration_seconds
                    # Continuous loop of 0.8s siren sweeps for the entire duration
                    while not self._stop_event.is_set() and time.time() < end_time:
                        winsound.PlaySound(
                            str(self._wav_file),
                            winsound.SND_FILENAME | winsound.SND_NODEFAULT
                        )
                except Exception as exc:
                    log.warning('winsound_playsound_failed: %s', exc)
                    self._last_error = str(exc)
                    # Fallback: Audible system beeps
                    try:
                        import winsound
                        t_end = time.time() + duration_seconds
                        while not self._stop_event.is_set() and time.time() < t_end:
                            winsound.Beep(1200, 250)
                            time.sleep(0.05)
                    except Exception:
                        pass
                finally:
                    try:
                        import winsound
                        winsound.PlaySound(None, winsound.SND_PURGE)
                    except Exception:
                        pass
                    with self._lock:
                        self._active = False
                    log.info('local_machine_siren_worker_finished: duration=%ss', duration_seconds)

            self._worker_thread = threading.Thread(
                target=_play_loop,
                daemon=True,
                name="local-siren-worker"
            )
            self._worker_thread.start()

            log.info('local_machine_siren_started: duration=%ss file=%s', duration_seconds, self._wav_file)
            return True

    def _stop_internal(self):
        """Internal stop without lock."""
        self._stop_event.set()
        self._active = False
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass

    def stop(self) -> bool:
        """Immediately silence the local machine siren sound."""
        with self._lock:
            self._stop_internal()
            log.info('local_machine_siren_stopped')
            return True

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                'active': self._active,
                'device_description': 'Host System Audio Speakers',
                'device_type': 'HOST_AUDIO_SPEAKER',
                'wav_file': str(self._wav_file),
                'last_error': self._last_error
            }

    def safe_shutdown(self):
        self.stop()

_global_local_siren: Optional[LocalSirenController] = None

def get_local_siren_controller() -> LocalSirenController:
    global _global_local_siren
    if _global_local_siren is None:
        _global_local_siren = LocalSirenController()
    return _global_local_siren
