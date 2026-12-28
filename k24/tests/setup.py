"""Generate an auxiliary local fixture for quantized constructor probes."""
from pathlib import Path
src=Path('focused.py').read_text()
dst=src.replace('    ll_bf16_available: bool = True,','    ll_bf16_available: bool = True, **extra,').replace('        force_fp32_compute=force_fp32_compute,','        force_fp32_compute=force_fp32_compute, **extra,')
Path('quant_fixture.py').write_text(dst)
