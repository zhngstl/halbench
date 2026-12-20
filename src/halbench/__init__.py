"""HALBench: evaluating agents on a French live scholarly API (HAL).

Subpackages:
    core        HAL client, constants, request budget, panel I/O
    generation  question generators and reference-table builder
    panel       selection, natural rewriting, validation, manifests
    scoring     answer scoring and run comparison
    agent       agent tools, built-in tool loop, pi/MCP/Codex transports
    runners     evaluation runners (OpenAI-compatible, pi, Claude Code, Codex)
"""
__version__ = "1.0.0"
