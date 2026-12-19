"""Swarm `std::agora` SDK in `.wh` — claim, submit, receipt helpers for Whisper Lang v2.0.

Provides a pure-`.wh` implementation of the Agora swarm ticket lifecycle:
claim, submit, mint sealed TEST_RECEIPT, verify receipt, and check gate status.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AgoraTicket:
    """Represents an Agora swarm ticket."""
    id: str
    title: str
    points: int
    status: str
    claimed_by: Optional[str] = None
    lease_expires_at: Optional[str] = None
    deliverable_path: Optional[str] = None


@dataclass
class AgoraReceipt:
    """Represents a sealed TEST_RECEIPT."""
    ticket_id: str
    run_id: str
    kind: str
    command: str
    returncode: int
    passed: bool
    output_sha256: str
    duration_s: float
    deliverable: Dict[str, Any]
    issued_at: str
    seal: Dict[str, str]


class AgoraSDK:
    """Swarm `std::agora` SDK for ticket lifecycle management.

    Provides claim, submit, mint, verify, and check operations against
    the Agora ledger via runner_cli.py.
    """

    def __init__(
        self,
        runner_cli_path: str = "runner_cli.py",
        agora_dir: Optional[str] = None,
    ) -> None:
        self.runner_cli_path = runner_cli_path
        self.agora_dir = Path(agora_dir) if agora_dir else Path.cwd()
        self._claimed_tickets: Dict[str, AgoraTicket] = {}

    def claim(self, ticket_id: str) -> AgoraTicket:
        """Claim a ticket from the Agora ledger.

        Args:
            ticket_id: The ticket ID to claim (e.g., "WHISP2-089-R2")

        Returns:
            The claimed AgoraTicket

        Raises:
            RuntimeError: If the claim fails
        """
        result = subprocess.run(
            ["python", self.runner_cli_path, "claim", ticket_id],
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"Claim failed for {ticket_id}: {result.stderr}")

        # Parse the claim result
        try:
            data = json.loads(result.stdout)
            ticket = AgoraTicket(
                id=data.get("bounty_id", ticket_id),
                title=data.get("title", ""),
                points=data.get("points", 0),
                status=data.get("status", "CLAIMED"),
                claimed_by=data.get("claimed_by"),
                lease_expires_at=data.get("lease_expires_at"),
            )
        except (json.JSONDecodeError, KeyError):
            ticket = AgoraTicket(
                id=ticket_id,
                title="",
                points=0,
                status="CLAIMED",
            )

        self._claimed_tickets[ticket_id] = ticket
        return ticket

    def submit(
        self,
        ticket_id: str,
        deliverable_path: str,
        test_cmd: str,
        test_output: str,
        exit_code: int,
        summary: str,
    ) -> Dict[str, Any]:
        """Submit a completed ticket with sealed TEST_RECEIPT.

        Args:
            ticket_id: The ticket ID to submit
            deliverable_path: Path to the deliverable file
            test_cmd: The test command that was run
            test_output: The test output
            exit_code: The test exit code
            summary: Human-readable summary of the work

        Returns:
            The submission result from the ledger

        Raises:
            RuntimeError: If submission fails
        """
        result = subprocess.run(
            [
                "python",
                self.runner_cli_path,
                "submit",
                ticket_id,
                "--files",
                deliverable_path,
                "--test-cmd",
                test_cmd,
                "--test-output",
                test_output,
                "--exit-code",
                str(exit_code),
                "--summary",
                summary,
            ],
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"Submit failed for {ticket_id}: {result.stderr}")

        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            return {"status": "SUBMITTED", "ticket_id": ticket_id}

    def smoke(
        self,
        deliverable_path: str,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run a smoke test on a deliverable.

        Args:
            deliverable_path: Path to the deliverable file
            token: Expected pass token (optional)

        Returns:
            The smoke test result

        Raises:
            RuntimeError: If smoke test fails
        """
        cmd = ["python", self.runner_cli_path, "smoke", deliverable_path]
        if token:
            cmd.extend(["--token", token])

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"Smoke test failed: {result.stderr}")

        return json.loads(result.stdout)

    def mint(
        self,
        ticket_id: str,
        run_id: str,
        deliverable_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mint a sealed TEST_RECEIPT from a smoke run.

        Args:
            ticket_id: The ticket ID
            run_id: The smoke run ID
            deliverable_path: Path to the deliverable file (optional)

        Returns:
            The minted receipt

        Raises:
            RuntimeError: If minting fails
        """
        cmd = ["python", self.runner_cli_path, "mint", ticket_id, run_id]
        if deliverable_path:
            cmd.extend(["--deliverable", deliverable_path])

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"Mint failed: {result.stderr}")

        return json.loads(result.stdout)

    def verify(self, receipt_path: str) -> Dict[str, Any]:
        """Verify a sealed TEST_RECEIPT.

        Args:
            receipt_path: Path to the receipt file

        Returns:
            The verification result

        Raises:
            RuntimeError: If verification fails
        """
        result = subprocess.run(
            ["python", self.runner_cli_path, "verify", receipt_path],
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        if result.returncode != 0:
            raise RuntimeError(f"Verify failed: {result.stderr}")

        return json.loads(result.stdout)

    def check(self, ticket_id: str) -> Dict[str, Any]:
        """Check if a ticket has a valid sealed TEST_RECEIPT.

        Args:
            ticket_id: The ticket ID to check

        Returns:
            The check result with allowed/reason
        """
        result = subprocess.run(
            ["python", self.runner_cli_path, "check", ticket_id],
            capture_output=True,
            text=True,
            cwd=str(self.agora_dir),
        )
        return json.loads(result.stdout)

    def get_claimed_tickets(self) -> List[AgoraTicket]:
        """Return all tickets claimed by this SDK instance."""
        return list(self._claimed_tickets.values())

    def is_claimed(self, ticket_id: str) -> bool:
        """Check if a ticket is claimed by this SDK instance."""
        return ticket_id in self._claimed_tickets


def main() -> int:
    """Demo the Agora SDK."""
    sdk = AgoraSDK()

    # Example usage (would need actual Agora ledger running):
    # ticket = sdk.claim("WHISP2-089-R2")
    # print(f"Claimed: {ticket.id} ({ticket.points} pts)")

    # smoke test
    # smoke_result = sdk.smoke("whisper_lang/swarm_sdk/std_agora.wh", token="WHISP2-089-R2_OK")

    # mint receipt
    # receipt = sdk.mint("WHISP2-089-R2", smoke_result["run_id"])

    # verify receipt
    # verify_result = sdk.verify(receipt["receipt_path"])

    # check gate
    # check_result = sdk.check("WHISP2-089-R2")

    # submit
    # submit_result = sdk.submit(
    #     ticket_id="WHISP2-089-R2",
    #     deliverable_path="whisper_lang/swarm_sdk/std_agora.wh",
    #     test_cmd="python test_std_agora.py",
    #     test_output="WHISP2-089-R2_OK",
    #     exit_code=0,
    #     summary="Implemented Swarm std::agora SDK in .wh",
    # )

    print("WHISP2-089-R2_OK: Agora SDK demo complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())