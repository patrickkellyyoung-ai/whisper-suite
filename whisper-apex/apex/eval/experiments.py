from __future__ import annotations

import abc
from typing import Any, Iterator, Dict, List, Protocol, Optional


class ModelProvider(Protocol):
    def generate(self, prompt: str, config: Dict[str, Any]) -> str:
        ...


class OutcomeRecorder(Protocol):
    def record(self, task_id: str, outcome: str, metadata: Dict[str, Any]) -> None:
        ...

    def get_all_outcomes(self) -> List[Dict[str, Any]]:
        ...


class PolicyRegistry(Protocol):
    def get_policy(self, name: str, version: str) -> Dict[str, Any]:
        ...


class FailureDetector(Protocol):
    def detect_patterns(self, outcomes: List[Dict[str, Any]]) -> List[str]:
        ...


class ExperimentRunner:
    def __init__(
        self,
        model_provider: ModelProvider,
        outcome_recorder: OutcomeRecorder,
        policy_registry: PolicyRegistry,
        failure_detector: FailureDetector,
    ):
        self.model_provider = model_provider
        self.outcome_recorder = outcome_recorder
        self.policy_registry = policy_registry
        self.failure_detector = failure_detector

    def run_experiment(
        self,
        strategy_name: str,
        task_generator: Iterator[Dict[str, Any]],
        policy_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        success_count = 0
        failure_count = 0
        policy_data = {}

        if policy_version:
            policy_data = self.policy_registry.get_policy(strategy_name, policy_version)

        for task in task_generator:
            task_id = task["id"]
            prompt = task["prompt"]
            expected = task["expected"]
            config = task.get("config", {})

            try:
                response = self.model_provider.generate(prompt, config)
                if response == expected:
                    outcome = "success"
                    success_count += 1
                else:
                    outcome = "failure"
                    failure_count += 1
            except Exception:
                outcome = "failure"
                failure_count += 1
                response = ""

            self.outcome_recorder.record(
                task_id=task_id,
                outcome=outcome,
                metadata={"response": response, "expected": expected, "policy_version": policy_version},
            )

        all_outcomes = self.outcome_recorder.get_all_outcomes()
        patterns = self.failure_detector.detect_patterns(all_outcomes)

        return {
            "strategy": strategy_name,
            "successes": success_count,
            "failures": failure_count,
            "patterns": patterns,
            "policy_version": policy_version,
        }


class MockModelProvider:
    def generate(self, prompt: str, config: Dict[str, Any]) -> str:
        if "fail" in prompt:
            return "error"
        return "correct"


class MockOutcomeRecorder:
    def __init__(self):
        self.history = []

    def record(self, task_id: str, outcome: str, metadata: Dict[str, Any]) -> None:
        self.history.append({"task_id": task_id, "outcome": outcome, **metadata})

    def get_all_outcomes(self) -> List[Dict[str, Any]]:
        return self.history


class MockPolicyRegistry:
    def get_policy(self, name: str, version: str) -> Dict[str, Any]:
        return {"name": name, "version": version}


class MockFailureDetector:
    def detect_patterns(self, outcomes: List[Dict[str, Any]]) -> List[str]:
        failures = [o for o in outcomes if o["outcome"] == "failure"]
        if len(failures) > 1:
            return ["high_failure_rate"]
        return []


def test_experiment_runner():
    model_provider = MockModelProvider()
    outcome_recorder = MockOutcomeRecorder()
    policy_registry = MockPolicyRegistry()
    failure_detector = MockFailureDetector()

    runner = ExperimentRunner(
        model_provider, outcome_recorder, policy_registry, failure_detector
    )

    tasks = [
        {"id": "1", "prompt": "hello", "expected": "correct"},
        {"id": "2", "prompt": "fail me", "expected": "correct"},
        {"id": "3", "prompt": "fail again", "expected": "correct"},
    ]

    results = runner.run_experiment("test_strat", iter(tasks), policy_version="v1")

    assert results["successes"] == 1
    assert results["failures"] == 2
    assert "high_failure_rate" in results["patterns"]
    assert results["policy_version"] == "v1"
    assert len(outcome_recorder.get_all_outcomes()) == 3

    # Verify policy versioning logic
    policy = policy_registry.get_policy("test_strat", "v1")
    assert policy["version"] == "v1"

    print("Tests passed")


if __name__ == "__main__":
    try:
        test_experiment_runner()
        print("APEX_124_OK")
    except AssertionError as e:
        print(f"Assertion failed: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
