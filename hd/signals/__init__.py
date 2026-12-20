"""Signal families by cost tier. Each module exposes RISK_SIGN (name -> +1/-1)
so any raw feature can be oriented as a risk with one multiplication."""
from . import tier0, tier1, tier2  # noqa: F401
