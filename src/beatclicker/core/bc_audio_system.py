"""
BeatClicker-specific audio system.

Extends the engine AudioSystem to register catalog instruments during
set_up(), keeping game.py free of audio initialization details.

Classes:
- BCAudioSystem: AudioSystem subclass that loads catalog instruments
"""

from typing import Dict

from beatclicker.core import config
from beatclicker.core.instrument import Instrument
from beatclicker.engine.systems.audio_system import AudioSystem


class BCAudioSystem(AudioSystem):
    """
    AudioSystem pre-configured for BeatClicker.

    Loads the soundfont from config and registers all catalog instruments
    during set_up(), so the engine lifecycle handles all initialization.

    :ivar _catalog: Instrument catalog to register on set_up
    :vartype _catalog: Dict[str, Instrument]
    """

    def __init__(self, catalog: Dict[str, Instrument]) -> None:
        """
        Initialize with the instrument catalog.

        :param catalog: Instrument definitions to register with the synthesizer
        :type catalog: Dict[str, Instrument]
        """
        super().__init__(soundfont_path=config.SOUNDFONT_PATH)
        self._catalog = catalog

    def set_up(self) -> None:
        """
        Initialize FluidSynth and register all catalog instruments.
        """
        super().set_up()
        for instrument in self._catalog.values():
            self.register_instrument(instrument.midi)
