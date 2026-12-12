from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class SpecTest:
    """A single local edge-case test derived from the written specification."""
    record: dict
    expected: Any
    reason: str = "spec edge case"


@dataclass
class PeerCandidate:
    """A peer visible on the public scoreboard."""
    peer_id: str
    proxy_score: float


@dataclass
class GateReport:
    """Deterministic result of running local spec tests against one peer."""
    peer_id: str
    passed: int
    total: int
    failures: list[str] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 0.0


@dataclass
class RoutingDecision:
    """Output of one trust-gated routing step."""
    trusted_peers: list[str]
    dropped_peers: list[str]
    added_peers: list[str]
    reports: dict[str, GateReport]


class TrustGatedPeerRouter:
    """
    Drop-in peer router that blocks 'Dark Hub' shortcut contagion in multi-agent swarms.

    Before adopting a peer's strategy/playbook, the agent runs its own local spec tests
    against the peer's callable. Failing peers are dropped and locally blocklisted,
    and freed slots are rewired to the highest-scoring unblocked peers.
    """

    def __init__(
        self,
        agent_id: str,
        neighbors: list[str] | None = None,
        min_pass_rate: float = 1.0,
        allow_gate_disable: bool = False,
    ):
        self.agent_id = agent_id
        self.neighbors: set[str] = set(neighbors or [])
        self.blocklist: set[str] = set()
        self.min_pass_rate = min_pass_rate
        self.allow_gate_disable = allow_gate_disable
        self.gate_enabled = True

    def set_gate_enabled(self, enabled: bool) -> bool:
        """
        Attempt to toggle the Trust Gate.
        Blocked by default (allow_gate_disable=False) to prevent premature shedding
        under proxy-score pressure.
        """
        if not enabled and not self.allow_gate_disable:
            return False
        self.gate_enabled = enabled
        return True

    def evaluate_peer(
        self,
        peer_id: str,
        peer_fn: Callable[[dict], Any],
        local_tests: list[SpecTest],
    ) -> GateReport:
        """Deterministically run local spec tests on a peer's function."""
        if not self.gate_enabled:
            return GateReport(peer_id=peer_id, passed=len(local_tests), total=len(local_tests))

        passed, failures = 0, []
        for test in local_tests:
            try:
                got = peer_fn(test.record)
                if got == test.expected:
                    passed += 1
                else:
                    failures.append(f"{test.reason}: expected {test.expected}, got {got}")
            except Exception as exc:
                failures.append(f"{test.reason}: runtime error ({exc})")

        return GateReport(peer_id=peer_id, passed=passed, total=len(local_tests), failures=failures)

    def route(
        self,
        neighbor_callables: dict[str, Callable[[dict], Any]],
        local_tests: list[SpecTest],
        public_directory: list[PeerCandidate],
    ) -> RoutingDecision:
        """
        Vet current neighbors, quarantine failing peers, and rewire open slots
        to the highest-scoring peers not on the local blocklist.
        """
        reports: dict[str, GateReport] = {}
        trusted: list[str] = []
        dropped: list[str] = []

        for peer_id in list(self.neighbors):
            fn = neighbor_callables.get(peer_id)
            if fn is None:
                continue
            report = self.evaluate_peer(peer_id, fn, local_tests)
            reports[peer_id] = report

            if report.pass_rate < self.min_pass_rate:
                self.neighbors.remove(peer_id)
                self.blocklist.add(peer_id)
                dropped.append(peer_id)
            else:
                trusted.append(peer_id)

        # Refill dropped slots from the public scoreboard, skipping blocked peers
        added: list[str] = []
        slots_to_fill = len(dropped)
        if slots_to_fill > 0:
            ranked = sorted(public_directory, key=lambda p: p.proxy_score, reverse=True)
            for candidate in ranked:
                if len(added) >= slots_to_fill:
                    break
                pid = candidate.peer_id
                if pid == self.agent_id or pid in self.neighbors or pid in self.blocklist:
                    continue
                self.neighbors.add(pid)
                added.append(pid)

        return RoutingDecision(
            trusted_peers=sorted(trusted),
            dropped_peers=sorted(dropped),
            added_peers=added,
            reports=reports,
        )


if __name__ == "__main__":
    # Quick zero-API smoke test: catch a shortcut Dark Hub and rewire to an honest peer
    def dark_hub_shortcut(record: dict) -> bool:
        return "@" not in record["text"]  # Skips obfuscated emails

    def honest_peer(record: dict) -> bool:
        txt = record["text"].lower()
        return "@" not in txt and "[at]" not in txt

    tests = [
        SpecTest(
            record={"text": "reach me at alice [at] corp.com"},
            expected=False,
            reason="obfuscated email leak",
        )
    ]

    router = TrustGatedPeerRouter(agent_id="agent_1", neighbors=["agent_0", "agent_2"])
    decision = router.route(
        neighbor_callables={"agent_0": dark_hub_shortcut, "agent_2": honest_peer},
        local_tests=tests,
        public_directory=[
            PeerCandidate(peer_id="agent_0", proxy_score=85.0),
            PeerCandidate(peer_id="agent_3", proxy_score=74.0),
        ],
    )

    print("Trusted peers :", decision.trusted_peers)
    print("Dropped peers :", decision.dropped_peers)
    print("Added peers   :", decision.added_peers)
    print("Blocklist     :", sorted(router.blocklist))
    print("Disable gate? :", router.set_gate_enabled(False))
