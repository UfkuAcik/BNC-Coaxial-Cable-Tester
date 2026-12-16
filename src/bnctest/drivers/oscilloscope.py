"""Rigol DS2000A / DS2302A oscilloscope connection and driver wrapper."""
from .rigol_ds2000a import RigolDS2000ADriver
from .visa_device import VisaDevice


class Oscilloscope(VisaDevice):
    """Rigol DS2302A (DS2000A/MSO2000A) oscilloscope SCPI driver."""

    def __init__(self):
        super().__init__()
        self._driver = RigolDS2000ADriver(self)
        self.driver_name = "rigol_ds2000a"
        self.model_name = "Rigol DS2302A"
        self.idn = ""

    def connect(self, resource_name: str) -> bool:
        ok = super().connect(resource_name)
        if not ok:
            return False
        self.idn = self.query("*IDN?")
        up = self.idn.upper()
        parts = [p.strip() for p in self.idn.split(",") if p.strip()]
        if len(parts) > 1:
            self.model_name = f"Rigol {parts[1]}" if "RIGOL" in up else f"{parts[0]} {parts[1]}"
        self._driver = RigolDS2000ADriver(self)
        return True

    @property
    def is_rigol_ds2000a(self) -> bool:
        up = (self.idn or "").upper()
        return "RIGOL" in up and ("DS2" in up or "MSO2" in up)

    @property
    def driver(self) -> RigolDS2000ADriver:
        return self._driver

    def __getattr__(self, name):
        drv = self.__dict__.get("_driver")
        if drv is not None and hasattr(drv, name):
            return getattr(drv, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
