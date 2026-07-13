"""
Audio synthesis system for real-time sound playback.

This system provides real-time audio synthesis using FluidSynth and
soundfonts. Instruments are registered with their MIDI configuration,
then played by ID with a specified duration.

Classes:
    AudioSystem: FluidSynth wrapper System for real-time synthesis
    ActiveNote: Internal tracking of playing notes
"""

import contextlib
import os
import sys
from pathlib import Path
from typing import Dict, Generator, Optional

from beatclicker.engine.system import System
from beatclicker.engine.systems.midi_instrument import MidiInstrument

# FluidSynth import with error handling for missing library
FLUIDSYNTH_ERROR: Optional[str] = None
try:
    import fluidsynth
    FLUIDSYNTH_AVAILABLE = True
except OSError as e:
    FLUIDSYNTH_AVAILABLE = False
    FLUIDSYNTH_ERROR = str(e)
    fluidsynth = None  # type: ignore


@contextlib.contextmanager
def _suppress_stderr() -> Generator[None, None, None]:
    """
    Temporarily suppress stderr output.

    Used to silence FluidSynth's internal warnings about unavailable
    drivers and devices that don't affect functionality.
    """
    # Flush any pending output
    sys.stderr.flush()

    # Save the original stderr file descriptor
    original_stderr_fd = sys.stderr.fileno()
    saved_stderr_fd = os.dup(original_stderr_fd)

    try:
        # Redirect stderr to devnull
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, original_stderr_fd)
        os.close(devnull)
        yield
    finally:
        # Restore stderr
        os.dup2(saved_stderr_fd, original_stderr_fd)
        os.close(saved_stderr_fd)


# General MIDI program numbers for standard instruments
GM_ACOUSTIC_GRAND_PIANO = 0
GM_VIOLIN = 40
GM_TRUMPET = 56
GM_ACOUSTIC_BASS = 32

# General MIDI drum note numbers (channel 9)
GM_DRUM_BASS = 36
GM_DRUM_SNARE = 38
GM_DRUM_CLOSED_HIHAT = 42
GM_DRUM_OPEN_HIHAT = 46
GM_DRUM_CRASH = 49
GM_DRUM_RIDE = 51

# Bank numbers
BANK_MELODIC = 0
BANK_PERCUSSION = 128

# Default velocity (0-127)
DEFAULT_VELOCITY = 100


class ActiveNote:
    """
    Track an active (currently playing) note.

    Used internally by AudioSystem to manage note lifetimes and
    handle note-off events after duration expires.

    :ivar channel: MIDI channel the note is playing on
    :vartype channel: int
    :ivar note: MIDI note number
    :vartype note: int
    :ivar remaining_ms: Time remaining before note-off
    :vartype remaining_ms: float
    """

    def __init__(self, channel: int, note: int, duration_ms: float) -> None:
        """
        Initialize an active note.

        :param channel: MIDI channel
        :type channel: int
        :param note: MIDI note number
        :type note: int
        :param duration_ms: Duration in milliseconds
        :type duration_ms: float
        """
        self.channel = channel
        self.note = note
        self.remaining_ms = duration_ms

    def update(self, dt_ms: float) -> bool:
        """
        Update the note's remaining time.

        :param dt_ms: Elapsed time in milliseconds
        :type dt_ms: float
        :returns: True if the note has expired and should be stopped
        :rtype: bool
        """
        self.remaining_ms -= dt_ms
        return self.remaining_ms <= 0


class AudioSystem(System):
    """
    System for real-time audio synthesis using FluidSynth.

    Wraps the FluidSynth synthesizer to provide a simple interface for
    playing instrument sounds. Instruments are registered with their
    MIDI configuration, then played by ID.

    Usage Pattern
    =============

    1. Create AudioSystem
    2. Call initialize() with soundfont path
    3. Call register_instrument() for each instrument
    4. Call play_instrument() to play sounds

    Instance Variables
    ==================

    :ivar synth: FluidSynth synthesizer object
    :vartype synth: Optional[fluidsynth.Synth]
    :ivar soundfont_id: ID of the loaded soundfont
    :vartype soundfont_id: Optional[int]
    :ivar _instruments: Registered instruments by ID
    :vartype _instruments: Dict[str, MidiInstrument]
    :ivar active_notes: Currently playing notes
    :vartype active_notes: list[ActiveNote]
    :ivar audio_initialized: Whether audio is ready for playback
    :vartype audio_initialized: bool
    :ivar master_volume: Master volume level (0.0 to 1.0)
    :vartype master_volume: float
    """

    def __init__(
        self,
        soundfont_path: Optional[Path] = None,
        audio_driver: Optional[str] = None,
        name: str | None = None
    ) -> None:
        """
        Store audio configuration.

        If soundfont_path is provided, set_up() will initialize automatically.
        Otherwise, call initialize() manually after construction (legacy pattern).

        :param soundfont_path: Path to the soundfont file (.sf2). If None,
                               initialize() must be called manually.
        :type soundfont_path: Optional[Path]
        :param audio_driver: Audio driver to use (e.g., "dsound", "pulseaudio").
                             If None, FluidSynth selects automatically.
        :type audio_driver: Optional[str]
        :param name: Human-readable name. Defaults to "AudioSystem".
        :type name: str or None
        """
        super().__init__(name)
        self._soundfont_path: Optional[Path] = soundfont_path
        self._audio_driver: Optional[str] = audio_driver
        self.synth: Optional[fluidsynth.Synth] = None
        self.soundfont_id: Optional[int] = None
        self._instruments: Dict[str, MidiInstrument] = {}
        self.active_notes: list[ActiveNote] = []
        self.audio_initialized = False
        self.master_volume = 1.0

    def _on_set_up(self) -> None:
        """
        Initialize FluidSynth and load the soundfont.

        Only initializes if soundfont_path was provided to __init__.
        """
        if self._soundfont_path is not None:
            self.initialize(self._soundfont_path, self._audio_driver)

    @staticmethod
    def is_available() -> bool:
        """
        Check if FluidSynth library is available on this system.

        :returns: True if FluidSynth can be loaded
        :rtype: bool
        """
        return FLUIDSYNTH_AVAILABLE

    @staticmethod
    def get_availability_error() -> Optional[str]:
        """
        Return the error message if FluidSynth is not available.

        :returns: Error message, or None if available
        :rtype: Optional[str]
        """
        if FLUIDSYNTH_AVAILABLE:
            return None
        return FLUIDSYNTH_ERROR

    def initialize(
        self,
        soundfont_path: Path,
        audio_driver: Optional[str] = None
    ) -> bool:
        """
        Initialize the synthesizer and load a soundfont.

        After initialization, call register_instrument() for each instrument
        that should be playable.

        :param soundfont_path: Path to the soundfont file (.sf2)
        :type soundfont_path: Path
        :param audio_driver: Audio driver to use (e.g., "dsound", "pulseaudio").
                             If None, FluidSynth selects automatically.
        :type audio_driver: Optional[str]
        :returns: True if initialization succeeded
        :rtype: bool
        """
        if self.audio_initialized:
            self.shutdown()

        # Check if FluidSynth library is available
        if not FLUIDSYNTH_AVAILABLE:
            print("[AudioSystem] ERROR: FluidSynth library not available.")
            print(f"[AudioSystem] Details: {FLUIDSYNTH_ERROR}")
            print("[AudioSystem] On Windows: Install FluidSynth and ensure "
                  "libfluidsynth.dll is in PATH.")
            print("[AudioSystem] On Linux: Run 'sudo apt install fluidsynth'")
            return False

        # Verify soundfont file exists
        if not soundfont_path.exists():
            print(f"[AudioSystem] ERROR: Soundfont file not found: "
                  f"{soundfont_path}")
            return False

        if not soundfont_path.is_file():
            print(f"[AudioSystem] ERROR: Soundfont path is not a file: "
                  f"{soundfont_path}")
            return False

        # Create synthesizer and start audio driver
        # Suppress FluidSynth's warnings about unavailable drivers/devices
        with _suppress_stderr():
            try:
                self.synth = fluidsynth.Synth()
            except Exception as e:
                print(f"[AudioSystem] ERROR: Failed to create FluidSynth "
                      f"synthesizer: {e}")
                return False

            try:
                if audio_driver:
                    self.synth.start(driver=audio_driver)
                else:
                    self.synth.start()
            except Exception as e:
                print(f"[AudioSystem] ERROR: Failed to start audio driver: {e}")
                if audio_driver:
                    print(f"[AudioSystem] Requested driver: {audio_driver}")
                print("[AudioSystem] Available drivers depend on your system "
                      "configuration.")
                print("[AudioSystem] On Windows, try: dsound, wasapi, or waveout")
                print("[AudioSystem] On Linux, try: pulseaudio, alsa, or jack")
                self.shutdown()
                return False

            try:
                self.soundfont_id = self.synth.sfload(str(soundfont_path))
            except Exception as e:
                print(f"[AudioSystem] ERROR: Exception loading soundfont: {e}")
                self.shutdown()
                return False

        if self.soundfont_id == -1:
            print(f"[AudioSystem] ERROR: Failed to load soundfont: "
                  f"{soundfont_path}")
            print("[AudioSystem] The file may be corrupted or in an "
                  "unsupported format.")
            self.shutdown()
            return False

        self.audio_initialized = True
        print(f"[AudioSystem] Initialized successfully with soundfont: "
              f"{soundfont_path.name}")
        return True

    def register_instrument(self, instrument: MidiInstrument) -> None:
        """
        Register an instrument for playback.

        Configure the MIDI channel with the instrument's program, envelope
        settings, and filter. Store the instrument for later playback via
        play_instrument().

        :param instrument: The MIDI instrument configuration
        :type instrument: MidiInstrument
        """
        if not self.audio_initialized or self.synth is None:
            return

        self._instruments[instrument.id] = instrument
        channel = instrument.midi_channel

        # Configure the MIDI channel program
        bank = BANK_PERCUSSION if instrument.is_percussion else BANK_MELODIC
        self.synth.program_select(
            channel,
            self.soundfont_id,
            bank,
            instrument.midi_program
        )

        # Apply envelope and filter settings via MIDI CC
        # CC 73: Attack Time (0-127, higher = slower attack)
        # CC 72: Release Time (0-127, higher = longer release)
        # CC 74: Brightness/Filter Cutoff (0-127, higher = brighter)
        attack_cc = self._ms_to_cc(instrument.attack)
        release_cc = self._ms_to_cc(instrument.release)
        cutoff_cc = max(0, min(127, instrument.cutoff))

        self.synth.cc(channel, 73, attack_cc)
        self.synth.cc(channel, 72, release_cc)
        self.synth.cc(channel, 74, cutoff_cc)

    def _ms_to_cc(self, ms: int) -> int:
        """
        Convert milliseconds to MIDI CC value (0-127).

        Maps 0-500ms linearly to 0-127, clamping values outside this range.

        :param ms: Time in milliseconds
        :type ms: int
        :returns: MIDI CC value (0-127)
        :rtype: int
        """
        # Linear scale: 0ms = 0, 500ms = 127
        cc_value = int((ms / 500.0) * 127)
        return max(0, min(127, cc_value))

    def shutdown(self) -> None:
        """
        Clean up audio resources.

        Stops all notes, deletes the synthesizer, and releases resources.
        Safe to call multiple times or when not initialized.
        """
        was_initialized = self.audio_initialized

        if self.synth is not None:
            self.stop_all_notes()
            self.synth.delete()
            self.synth = None

        self.soundfont_id = None
        self._instruments.clear()
        self.active_notes.clear()
        self.audio_initialized = False

        if was_initialized:
            print("[AudioSystem] Shut down.")

    def _on_tear_down(self) -> None:
        """
        Release resources before Engine shutdown.
        """
        self.shutdown()

    def update(self, dt: float) -> None:
        """
        Update active notes and handle expiration.

        Called each frame by the Engine.

        :param dt: Elapsed time in seconds
        :type dt: float
        """
        if not self.audio_initialized:
            return

        # Convert seconds to milliseconds for internal note tracking
        dt_ms = dt * 1000.0

        # Update notes and collect expired ones
        expired = []
        for note in self.active_notes:
            if note.update(dt_ms):
                expired.append(note)

        # Stop expired notes
        for note in expired:
            self._stop_note(note)
            self.active_notes.remove(note)

    def play_instrument(
        self,
        instrument_id: str,
        duration_ms: float,
        note: Optional[int] = None,
        velocity: Optional[int] = None
    ) -> None:
        """
        Play a note using a registered instrument.

        :param instrument_id: The registered instrument ID
        :type instrument_id: str
        :param duration_ms: Note duration in milliseconds
        :type duration_ms: float
        :param note: MIDI note number (0-127), or None for instrument default
        :type note: Optional[int]
        :param velocity: Note velocity (0-127), or None for instrument default
        :type velocity: Optional[int]
        """
        if not self.audio_initialized or self.synth is None:
            return

        instrument = self._instruments.get(instrument_id)
        if instrument is None:
            return

        actual_note = note if note is not None else instrument.default_note
        actual_velocity = velocity if velocity is not None else instrument.velocity

        # Apply master volume to velocity
        adjusted_velocity = int(actual_velocity * self.master_volume)
        adjusted_velocity = max(0, min(127, adjusted_velocity))

        self.synth.noteon(instrument.midi_channel, actual_note, adjusted_velocity)

        active = ActiveNote(instrument.midi_channel, actual_note, duration_ms)
        self.active_notes.append(active)

    def stop_instrument(self, instrument_id: str) -> None:
        """
        Stop all notes currently playing on an instrument.

        :param instrument_id: The instrument ID to silence
        :type instrument_id: str
        """
        if not self.audio_initialized:
            return

        instrument = self._instruments.get(instrument_id)
        if instrument is None:
            return

        notes_to_remove = [n for n in self.active_notes
                          if n.channel == instrument.midi_channel]

        for note in notes_to_remove:
            self._stop_note(note)
            self.active_notes.remove(note)

    def stop_all_notes(self) -> None:
        """
        Stop all currently playing notes.
        """
        if not self.audio_initialized or self.synth is None:
            return

        for note in self.active_notes:
            self._stop_note(note)
        self.active_notes.clear()

    def _stop_note(self, active_note: ActiveNote) -> None:
        """
        Send note-off for an active note.

        :param active_note: The note to stop
        :type active_note: ActiveNote
        """
        if self.synth is not None:
            self.synth.noteoff(active_note.channel, active_note.note)

    def set_master_volume(self, volume: float) -> None:
        """
        Set the master volume level.

        :param volume: Volume level from 0.0 (silent) to 1.0 (full)
        :type volume: float
        """
        self.master_volume = max(0.0, min(1.0, volume))

    def get_master_volume(self) -> float:
        """
        Return the current master volume level.

        :returns: Volume level from 0.0 to 1.0
        :rtype: float
        """
        return self.master_volume

    def is_initialized(self) -> bool:
        """
        Check whether audio is ready for playback.

        :returns: True if initialized and ready
        :rtype: bool
        """
        return self.audio_initialized
