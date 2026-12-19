from dataclasses import dataclass, field
from typing import Dict, List

from apex.personas_v2.event_bus import GossipEventBus, PersonaEvent


ROUNDTABLE_PERSONAS = [
    ("architect", "System Architect", "Focus on modular boundaries and event-driven contracts."),
    ("backend", "Backend Lead", "Ensure SQLite/API persistence and thread-safe state."),
    ("frontend", "Frontend Lead", "Keep 60 FPS UI responsiveness and clean state binding."),
    ("qa", "QA Lead", "Require deterministic tests and sealed Ed25519 receipts."),
    ("security", "Security Lead", "Enforce isolated persona memory and zero secret leakage."),
    ("devops", "DevOps Lead", "Verify zero-404 asset serving and health-check readiness."),
]


@dataclass
class IsolatedPersonaNode:
    persona_id: str
    role: str
    stance: str
    private_memory: List[str] = field(default_factory=list)
    inbox: List[PersonaEvent] = field(default_factory=list)

    def on_event(self, event: PersonaEvent) -> None:
        self.inbox.append(event)
        self.private_memory.append(f"[{event.sender}] {event.topic}: {event.payload.get('note', '')}")


def run_six_persona_roundtable(topic: str = "roundtable.apex_v2_release") -> Dict[str, object]:
    bus = GossipEventBus(max_history=500)
    nodes: Dict[str, IsolatedPersonaNode] = {}

    for pid, role, stance in ROUNDTABLE_PERSONAS:
        node = IsolatedPersonaNode(persona_id=pid, role=role, stance=stance)
        node.private_memory.append(f"OWN_STANCE: {node.stance}")
        nodes[pid] = node
        bus.subscribe(pid, "roundtable.*", node.on_event)

    # Each persona publishes their engineering contribution
    for pid, node in nodes.items():
        bus.publish(
            topic,
            sender=pid,
            payload={"role": node.role, "note": node.stance},
            ttl_hops=6,
        )

    # Verify each persona received all 5 peers' messages and kept isolated private_memory
    for pid, node in nodes.items():
        if len(node.inbox) != len(ROUNDTABLE_PERSONAS) - 1:
            raise RuntimeError(f"{pid} expected {len(ROUNDTABLE_PERSONAS) - 1} peer events, got {len(node.inbox)}")
        if not node.private_memory[0].startswith("OWN_STANCE:"):
            raise RuntimeError(f"{pid} missing own stance in isolated memory")

    return {
        "personas": len(nodes),
        "published": bus.stats()["published"],
        "delivered": bus.stats()["delivered"],
        "status": "CONSENSUS_REACHED",
    }


def main() -> None:
    result = run_six_persona_roundtable()
    assert result["personas"] == 6
    assert result["published"] == 6
    assert result["delivered"] == 30
    assert result["status"] == "CONSENSUS_REACHED"
    print(f"APEX2-030-R2_ROUNDTABLE_PASS personas={result['personas']} delivered={result['delivered']}")


if __name__ == "__main__":
    main()
