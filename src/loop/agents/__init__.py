"""Agent implementations for the LOOP system.

Each agent has a single responsibility and a typed contract (see schemas.py).
Agents can be invoked individually or chained by the orchestrator.
The CrossStreamRouter is the L9 component that invokes other agents
based on findings, without human approval below configured risk thresholds.
"""
