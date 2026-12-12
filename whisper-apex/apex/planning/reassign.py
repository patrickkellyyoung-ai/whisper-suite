"""APEX-085: Safe abandoned/failed task reassignment for Whisper APEX.

Provides mechanisms for detecting abandoned or failed tasks and safely
reassigning them to available agents with proper state transfer.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import uuid4


class TaskState(str, Enum):
    """Task lifecycle states."""
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ABANDONED = "abandoned"
    REASSIGNED = "reassigned"


class ReassignmentReason(str, Enum):
    """Reason for task reassignment."""
    AGENT_UNAVAILABLE = "agent_unavailable"
    AGENT_FAILED = "agent_failed"
    TIMEOUT = "timeout"
    MANUAL = "manual"
    PRIORITY_CHANGE = "priority_change"
    CAPABILITY_MISMATCH = "capability_mismatch"


@dataclass
class Task:
    """Represents a task in the system."""
    id: str
    title: str
    description: str
    required_capabilities: List[str]
    priority: int = 0
    state: TaskState = TaskState.PENDING
    assigned_agent: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    reassignment_count: int = 0
    max_reassignments: int = 3


@dataclass
class Agent:
    """Represents an agent in the system."""
    id: str
    name: str
    capabilities: List[str]
    max_concurrent_tasks: int = 3
    current_tasks: Set[str] = field(default_factory=set)
    status: str = "available"  # available, busy, offline
    last_heartbeat: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReassignmentRecord:
    """Record of a task reassignment."""
    task_id: str
    from_agent: Optional[str]
    to_agent: str
    reason: ReassignmentReason
    timestamp: float
    success: bool
    error: Optional[str] = None


class TaskReassignmentEngine:
    """Engine for managing task reassignment with safety guarantees."""

    def __init__(
        self,
        abandonment_timeout: float = 300.0,  # 5 minutes
        heartbeat_timeout: float = 60.0,     # 1 minute
        max_reassignments: int = 3,
        on_reassign: Optional[Callable[[Task, Agent, ReassignmentReason], bool]] = None,
    ) -> None:
        self.abandonment_timeout = abandonment_timeout
        self.heartbeat_timeout = heartbeat_timeout
        self.max_reassignments = max_reassignments
        self.on_reassign = on_reassign

        self._tasks: Dict[str, Task] = {}
        self._agents: Dict[str, Agent] = {}
        self._reassignment_history: List[ReassignmentRecord] = []
        self._lock = threading.RLock()

        # Background monitoring
        self._monitor_thread: Optional[threading.Thread] = None
        self._stop_monitor = threading.Event()
        self._monitor_interval = 10.0  # seconds

    def register_agent(self, agent: Agent) -> None:
        """Register an agent in the system."""
        with self._lock:
            self._agents[agent.id] = agent

    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent."""
        with self._lock:
            if agent_id in self._agents:
                del self._agents[agent_id]

    def update_agent_heartbeat(self, agent_id: str) -> bool:
        """Update agent heartbeat. Returns True if agent exists."""
        with self._lock:
            if agent_id in self._agents:
                self._agents[agent_id].last_heartbeat = time.time()
                self._agents[agent_id].status = "available"
                return True
            return False

    def create_task(
        self,
        title: str,
        description: str,
        required_capabilities: List[str],
        priority: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Task:
        """Create a new task."""
        task = Task(
            id=str(uuid4()),
            title=title,
            description=description,
            required_capabilities=required_capabilities,
            priority=priority,
            metadata=metadata or {},
            max_reassignments=self.max_reassignments,
        )
        with self._lock:
            self._tasks[task.id] = task
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a task by ID."""
        with self._lock:
            return self._tasks.get(task_id)

    def assign_task(self, task_id: str, agent_id: str) -> bool:
        """Assign a task to an agent."""
        with self._lock:
            task = self._tasks.get(task_id)
            agent = self._agents.get(agent_id)

            if not task or not agent:
                return False

            if task.state != TaskState.PENDING:
                return False

            if len(agent.current_tasks) >= agent.max_concurrent_tasks:
                return False

            # Check capability match
            if not all(cap in agent.capabilities for cap in task.required_capabilities):
                return False

            task.state = TaskState.ASSIGNED
            task.assigned_agent = agent_id
            task.updated_at = time.time()
            agent.current_tasks.add(task_id)
            agent.status = "busy"
            return True

    def start_task(self, task_id: str) -> bool:
        """Mark a task as started."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.state != TaskState.ASSIGNED:
                return False
            task.state = TaskState.IN_PROGRESS
            task.started_at = time.time()
            task.updated_at = time.time()
            return True

    def complete_task(self, task_id: str, success: bool = True) -> bool:
        """Mark a task as completed or failed."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.state != TaskState.IN_PROGRESS:
                return False

            task.state = TaskState.COMPLETED if success else TaskState.FAILED
            task.completed_at = time.time()
            task.updated_at = time.time()

            if task.assigned_agent and task.assigned_agent in self._agents:
                agent = self._agents[task.assigned_agent]
                agent.current_tasks.discard(task_id)
                if not agent.current_tasks:
                    agent.status = "available"

            return True

    def abandon_task(self, task_id: str, reason: str = "manual") -> bool:
        """Mark a task as abandoned."""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.state not in (TaskState.ASSIGNED, TaskState.IN_PROGRESS):
                return False

            task.state = TaskState.ABANDONED
            task.updated_at = time.time()

            if task.assigned_agent and task.assigned_agent in self._agents:
                agent = self._agents[task.assigned_agent]
                agent.current_tasks.discard(task_id)
                if not agent.current_tasks:
                    agent.status = "available"

            return True

    def reassign_task(
        self,
        task_id: str,
        new_agent_id: str,
        reason: ReassignmentReason,
    ) -> tuple[bool, Optional[str]]:
        """Reassign a task to a new agent."""
        with self._lock:
            task = self._tasks.get(task_id)
            new_agent = self._agents.get(new_agent_id)

            if not task or not new_agent:
                return False, "Task or agent not found"

            if task.state not in (TaskState.ASSIGNED, TaskState.IN_PROGRESS, TaskState.ABANDONED, TaskState.FAILED):
                return False, f"Task in invalid state for reassignment: {task.state}"

            if task.reassignment_count >= task.max_reassignments:
                return False, "Maximum reassignments exceeded"

            old_agent_id = task.assigned_agent
            old_agent = self._agents.get(old_agent_id) if old_agent_id else None

            # Check capability match
            if not all(cap in new_agent.capabilities for cap in task.required_capabilities):
                return False, "New agent lacks required capabilities"

            if len(new_agent.current_tasks) >= new_agent.max_concurrent_tasks:
                return False, "New agent at capacity"

            # Call custom reassignment handler if provided
            if self.on_reassign and not self.on_reassign(task, new_agent, reason):
                return False, "Custom reassignment handler rejected"

            # Perform reassignment
            if old_agent:
                old_agent.current_tasks.discard(task_id)
                if not old_agent.current_tasks:
                    old_agent.status = "available"

            task.assigned_agent = new_agent_id
            task.state = TaskState.REASSIGNED
            task.reassignment_count += 1
            task.updated_at = time.time()
            new_agent.current_tasks.add(task_id)
            new_agent.status = "busy"

            # Record reassignment
            record = ReassignmentRecord(
                task_id=task_id,
                from_agent=old_agent_id,
                to_agent=new_agent_id,
                reason=reason,
                timestamp=time.time(),
                success=True,
            )
            self._reassignment_history.append(record)

            return True, None

    def find_suitable_agent(self, task: Task) -> Optional[Agent]:
        """Find an available agent with matching capabilities."""
        with self._lock:
            candidates = [
                agent for agent in self._agents.values()
                if agent.status == "available"
                and len(agent.current_tasks) < agent.max_concurrent_tasks
                and all(cap in agent.capabilities for cap in task.required_capabilities)
            ]
            if not candidates:
                return None
            # Prefer agent with fewest current tasks
            return min(candidates, key=lambda a: len(a.current_tasks))

    def auto_reassign_abandoned(self) -> int:
        """Automatically reassign abandoned/failed tasks. Returns count of reassigned tasks."""
        reassigned = 0
        with self._lock:
            abandoned_tasks = [
                task for task in self._tasks.values()
                if task.state in (TaskState.ABANDONED, TaskState.FAILED)
                and task.reassignment_count < task.max_reassignments
            ]

            for task in abandoned_tasks:
                agent = self.find_suitable_agent(task)
                if agent:
                    success, _ = self.reassign_task(task.id, agent.id, ReassignmentReason.AGENT_UNAVAILABLE)
                    if success:
                        reassigned += 1
        return reassigned

    def check_abandoned_tasks(self) -> List[Task]:
        """Check for tasks that have been abandoned due to agent timeout."""
        now = time.time()
        abandoned = []

        with self._lock:
            for task in self._tasks.values():
                if task.state in (TaskState.ASSIGNED, TaskState.IN_PROGRESS) and task.assigned_agent:
                    agent = self._agents.get(task.assigned_agent)
                    if not agent:
                        # Agent no longer exists
                        self.abandon_task(task.id, "agent_removed")
                        abandoned.append(task)
                    elif now - agent.last_heartbeat > self.heartbeat_timeout:
                        # Agent heartbeat timeout
                        self.abandon_task(task.id, "heartbeat_timeout")
                        abandoned.append(task)
                    elif task.state == TaskState.ASSIGNED and now - task.updated_at > self.abandonment_timeout:
                        # Task assigned but not started
                        self.abandon_task(task.id, "assignment_timeout")
                        abandoned.append(task)

        return abandoned

    def start_monitoring(self) -> None:
        """Start background monitoring thread."""
        if self._monitor_thread and self._monitor_thread.is_alive():
            return

        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop_monitoring(self) -> None:
        """Stop background monitoring thread."""
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)

    def _monitor_loop(self) -> None:
        """Background monitoring loop."""
        while not self._stop_monitor.is_set():
            try:
                self.check_abandoned_tasks()
                self.auto_reassign_abandoned()
            except Exception:
                pass  # Never let monitor errors crash the thread
            time.sleep(self._monitor_interval)

    def get_reassignment_history(self, task_id: Optional[str] = None) -> List[ReassignmentRecord]:
        """Get reassignment history, optionally filtered by task."""
        with self._lock:
            if task_id:
                return [r for r in self._reassignment_history if r.task_id == task_id]
            return list(self._reassignment_history)

    def get_agent_workload(self, agent_id: str) -> Dict[str, Any]:
        """Get workload information for an agent."""
        with self._lock:
            agent = self._agents.get(agent_id)
            if not agent:
                return {}

            tasks = [self._tasks[tid] for tid in agent.current_tasks if tid in self._tasks]
            return {
                "agent_id": agent_id,
                "current_task_count": len(agent.current_tasks),
                "max_concurrent": agent.max_concurrent_tasks,
                "status": agent.status,
                "tasks": [
                    {"id": t.id, "title": t.title, "state": t.state.value}
                    for t in tasks
                ],
            }

    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status."""
        with self._lock:
            task_states = {}
            for task in self._tasks.values():
                task_states[task.state.value] = task_states.get(task.state.value, 0) + 1

            agent_statuses = {}
            for agent in self._agents.values():
                agent_statuses[agent.status] = agent_statuses.get(agent.status, 0) + 1

            return {
                "total_tasks": len(self._tasks),
                "task_states": task_states,
                "total_agents": len(self._agents),
                "agent_statuses": agent_statuses,
                "total_reassignments": len(self._reassignment_history),
            }


# Default engine instance
default_reassignment_engine = TaskReassignmentEngine()

__all__ = [
    "TaskState",
    "ReassignmentReason",
    "Task",
    "Agent",
    "ReassignmentRecord",
    "TaskReassignmentEngine",
    "default_reassignment_engine",
]
