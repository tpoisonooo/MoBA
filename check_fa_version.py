#!/usr/bin/env python3
import flash_attn
from importlib.metadata import version

fa4_ver = version("flash-attn-4")

print(f"flash_attn (FA2) version: {flash_attn.__version__}")
print(f"flash_attn_4 (FA4) version: {fa4_ver}")
