"""MCP server for mind management"""

import asyncio
import contextlib
import json
import os
import time
import uuid

from fastmcp import Context, FastMCP
from pydantic import ValidationError

from mind.cognitive_architecture.actions import ActionType
from mind.cognitive_architecture.memory.vector_db_memory import VectorDBMemory
from mind.cognitive_architecture.nodes.base import recording_round_trips
from mind.cognitive_architecture.observations import (
    ConversationObservation,
    MindEvent,
    MindEventType,
    Observation,
)
from mind.cognitive_architecture.state import Deliberation
from mind.constants import DEFAULT_MEMORY_STORAGE_PATH
from mind.logging_config import get_logger

from .mind import Mind
from .models import (
    ConsolidationResponse,
    DecisionTelemetry,
    MindConfig,
    MindInfoResponse,
    MindStateResponse,
)

logger = get_logger()


## Wire-contract version for decide_action. Bumped when the wire contract changes in a
## way a client must know about: a new response shape, a new accepted event type, or a
## changed payload shape. v4 accepts the `DEED_PERCEIVED` event, the message-level
## `in_reply_to`, and the notable-deed conduct shape. Emitted on BOTH branches so
## a client can distinguish "this server is older than telemetry" from "this
## server ran and reported nothing" -- two facts that would otherwise collapse
## into the same absent field.
PROTOCOL_VERSION = 4

# Whole-decision deadline. The per-call bound (LLM_REQUEST_TIMEOUT_SECONDS, 45 s)
# limits ONE provider round-trip, not the decision: a deep decision is two LLM
# nodes (memory_query, reflection) and a tactical one is reflection alone, each
# retrying parse/validation failures up to 3 attempts, so a stalled provider can legitimately hold a decision for
# 2 nodes x 3 attempts x 45 s = 270 s. The game gives up on a decision at 60 s
# (npc-simulation DEADLINE_SECONDS_DECIDE_ACTION), so without this the game's
# deadline always fires first and the server keeps paying for work nobody will
# read. Firing at 50 s makes THIS side the one that fails first, which is the only
# way the failure can come back carrying its cost (error telemetry). Must stay
# below the game's 60 s; tests/unit/test_server_bounds.py pins that.
DECISION_DEADLINE_SECONDS = 50.0


def _error_response(
    request_id: str,
    error_message: str,
    details: str = None,
    telemetry: dict | None = None,
) -> dict:
    """Helper to construct error response dict.

    ``telemetry`` is present only once the pipeline was entered, and is built
    from the round-trip ledger: it states what the failed attempt cost. Its
    ABSENCE means the request was rejected before any model ran. The client maps
    absent telemetry to "unknown", never to zero.
    """
    response = {
        "status": "error",
        "action": None,
        "error_message": error_message,
        "request_id": request_id,
        "protocol_version": PROTOCOL_VERSION,
    }
    if details:
        response["details"] = details
    if telemetry is not None:
        response["telemetry"] = telemetry
    return response


def _success_response(
    request_id: str, action: dict, telemetry: dict, query: dict | None = None
) -> dict:
    """Helper to construct success response dict"""
    response = {
        "status": "success",
        "action": action,
        "error_message": None,
        "request_id": request_id,
        "protocol_version": PROTOCOL_VERSION,
        "telemetry": telemetry,
    }
    if query is not None:
        response["query"] = query
    return response


# The payload field whose presence marks an INTERACTION_OBSERVATION as a
# CONVERSATION rather than some other interaction kind. Named here rather than
# written as a literal at the branch: if the wire field is ever renamed, the
# literal would match nothing, every malformed conversation would quietly take
# the debug branch, and the loud path below would be dead while still looking
# alive. `test_the_conversation_marker_field_still_exists_on_the_model` fails
# on a rename so the coupling cannot rot unnoticed.
CONVERSATION_MARKER_FIELD = "conversation_history"


def _extract_conversation_observations(
    events: list[MindEvent], entity_id: str
) -> list[ConversationObservation]:
    """Extract conversation observations from INTERACTION_OBSERVATION events.

    Args:
        events: List of MindEvent objects
        entity_id: Driven entity FK these events belong to. This is a per-NPC log line,
            so it carries entity_id (not the mind PK): the sim /logs forwarder
            regex-attributes the tag to the NPC's Events tab.

    Returns:
        List of ConversationObservation objects parsed from interaction observation events
    """
    conversations = []
    for event in events:
        if event.event_type == MindEventType.INTERACTION_OBSERVATION:
            if (
                not isinstance(event.payload, dict)
                or CONVERSATION_MARKER_FIELD not in event.payload
            ):
                logger.debug(f"[{entity_id}] Skipping non-conversation interaction observation")
                continue
            try:
                conv_obs = ConversationObservation.model_validate(event.payload)
                conversations.append(conv_obs)
            except ValidationError as e:
                logger.error(
                    f"[{entity_id}] MALFORMED conversation observation for interaction "
                    f"{event.payload.get('interaction_id')!r} - dropping the whole conversation "
                    f"from this cycle's perception. Validation error: {e}"
                )
                continue
    return conversations


def _cleanup_responded_bids(action, pending_bids: dict, request_id: str, entity_id: str) -> None:
    """Remove bids from pending list after responding to them.

    Args:
        action: The chosen action (Action model)
        pending_bids: Dict of pending incoming bids (modified in place)
        request_id: Server-routing correlation id (not NPC-attributed)
        entity_id: Driven entity FK the bids belong to. These are per-NPC log lines,
            so they carry entity_id (not the mind PK): the sim /logs forwarder
            regex-attributes the tag to the NPC's Events tab.
    """
    if not action:
        return

    if action.action == ActionType.RESPOND_TO_INTERACTION_BID:
        # Single bid response
        bid_id = action.parameters.get("bid_id")
        if bid_id and bid_id in pending_bids:
            pending_bids.pop(bid_id)
            logger.debug(
                f"[{request_id}] [{entity_id}] Removed bid {bid_id} from pending bids after response"
            )

    elif action.action == ActionType.BATCH_REJECT_INTERACTION_BIDS:
        # Batch bid rejection
        ids_param = action.parameters.get("ids")
        if not ids_param:
            return

        bid_ids_to_remove = []

        if ids_param == "*":
            # Reject all pending bids
            bid_ids_to_remove = list(pending_bids.keys())
        elif isinstance(ids_param, list):
            # Check if these are bid IDs or entity IDs
            for item in ids_param:
                if item in pending_bids:
                    # Direct bid ID
                    bid_ids_to_remove.append(item)
                else:
                    # Entity ID - find all bids from this entity
                    for bid_id, event in pending_bids.items():
                        if event.payload.get("bidder_id") == item:
                            bid_ids_to_remove.append(bid_id)

        # Remove the bids
        for bid_id in bid_ids_to_remove:
            pending_bids.pop(bid_id, None)

        logger.debug(
            f"[{request_id}] [{entity_id}] Batch rejected {len(bid_ids_to_remove)} bids: {bid_ids_to_remove}"
        )


class MCPServer:
    """MCP server for NPC minds"""

    def __init__(self, name="NPC Mind Server"):
        """Initialize the MCP server"""
        self.minds: dict[str, Mind] = {}  # Simple dict registry

        # mind_id (PK) -> the MindConfig that mind was CREATED with.
        #
        # Several MindConfig fields are client-settable per mind, so relink/forget
        # cannot default-construct a MindConfig(traits=[]) and expect it to describe
        # THIS mind (NPC-1023). Each defaulted field fails differently, and the
        # loudest is not the worst:
        #   - memory_storage_path decides WHERE the collection is looked for. Getting
        #     it wrong is at least self-announcing: relink reports "not_found".
        #   - embedding_model decides whether the vectors read back are comparable to
        #     the stored ones at all. Mind.reattach hands it to VectorDBMemory, which
        #     builds its own SentenceTransformer and embeds queries client-side, so a
        #     mind rehydrated under the default model queries a collection written by
        #     a different one. VectorDBMemory stamps each collection with the model that
        #     wrote it and re-embeds a collection another model wrote (or none did) when
        #     it is opened, so the width mismatch (InvalidDimension) and the silent
        #     same-width mismatch (meaningless nearest-neighbours) can no longer reach a
        #     query. The recorded model still matters: rehydrating under the wrong one
        #     is no longer a failure, it is a full re-embed of that mind's memories
        #     into the wrong model, which is consistent but is not what the client
        #     configured.
        #   - traits / personality_dimensions / llm_model decide who the rehydrated
        #     NPC actually is; defaulting them returns a personality-less stranger.
        #
        # This map deliberately OUTLIVES cleanup_mind: release retains the collection,
        # so the config must survive to make the later relink both addressable and
        # faithful. Only forget_mind drops the entry, because only forget destroys the
        # target.
        #
        # Growth: entries are added per created (or relinked) mind and removed only by
        # forget_mind, so the map grows monotonically in distinct client-supplied
        # mind_ids over the process lifetime. _config_to_record strips the seed payload,
        # which is what keeps an entry from pinning arbitrarily long prose - but an entry
        # is not small: traits and personality_dimensions are client-sized and retained.
        # See _config_to_record for the per-field accounting.
        #
        # Scope: process-local cache. Persisted to a JSON sidecar at create_mind so
        # fidelity survives a server restart (NPC-1032). _config_for loads the sidecar
        # into this map on first access after a restart. See _config_for.
        self.mind_configs: dict[str, MindConfig] = {}

        # Create MCP server
        self.mcp = FastMCP(name)

        self._register_tools_and_resources()

    @staticmethod
    def _safe_sidecar_name(mind_id: str) -> str:
        """Derive a filesystem-safe sidecar filename from a mind_id.

        Rejects ids containing path separators to prevent a client-supplied
        mind_id from writing or deleting outside storage_path.  The filename
        prefix ``mind_config_`` makes a bare ``..`` id harmless, so only
        separators need rejection.
        """
        if "/" in mind_id or "\\" in mind_id or os.sep in mind_id:
            raise ValueError(
                f"mind_id {mind_id!r} contains path separators; refusing sidecar operation"
            )
        return f"mind_config_{mind_id}.json"

    @staticmethod
    def _config_sidecar_path(storage_path: str, mind_id: str) -> str:
        """Path to the persisted MindConfig JSON sidecar for a mind."""
        return os.path.join(storage_path, MCPServer._safe_sidecar_name(mind_id))

    @staticmethod
    def _persist_config_for(mind_id: str, config: MindConfig) -> None:
        """Write a MindConfig to a JSON sidecar alongside its ChromaDB storage.

        The sidecar is what closes the fidelity gap across a server restart:
        without it, _config_for falls back to MindConfig(traits=[]) and the
        rehydrated mind is a personality-less stranger (NPC-1032).

        The write is atomic (write to .tmp then os.replace) so a crash
        mid-write cannot leave a truncated sidecar that _load_persisted_config
        would parse as corrupt defaults.
        """
        path = MCPServer._config_sidecar_path(config.memory_storage_path, mind_id)
        tmp_path = path + ".tmp"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(config.model_dump_json(indent=2))
            os.replace(tmp_path, path)
        except OSError:
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
            raise

    @staticmethod
    def _load_persisted_config(storage_path: str, mind_id: str) -> MindConfig | None:
        """Load a MindConfig from its JSON sidecar, or None if absent.

        Returns None (not raises) for malformed mind_ids, missing files, and
        corrupt sidecars so that relink/forget degrade to ``not_found`` rather
        than crashing on a client-supplied id.
        """
        try:
            path = MCPServer._config_sidecar_path(storage_path, mind_id)
        except ValueError:
            return None
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return MindConfig.model_validate_json(f.read())
        except (OSError, ValueError):
            logger.warning(
                f"Failed to load persisted config from {path!r}; ignoring",
                exc_info=True,
            )
            return None

    @staticmethod
    def _delete_persisted_config(storage_path: str, mind_id: str) -> None:
        """Remove the persisted MindConfig sidecar, if it exists."""
        try:
            path = MCPServer._config_sidecar_path(storage_path, mind_id)
        except ValueError:
            return
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    @staticmethod
    def _config_to_record(config: MindConfig) -> MindConfig:
        """Strip the seed payload from a config before recording it.

        The two stripped fields are dropped for different reasons, and only one of them
        is a no-op.

        initial_long_term_memories is genuinely ignored by Mind.reattach - re-seeding on
        every relink would duplicate the originals - so dropping it cannot change a
        rehydrated mind. It is also the field a client fills with arbitrarily long prose,
        so dropping it is what keeps each map entry practically bounded rather than
        pinning every NPC's seed text for the process lifetime, and makes "reattach never
        re-seeds" structural here instead of merely conventional.

        "Practically", not "entirely" - the stripping does not make an entry small. The
        client-sized fields are not just the two stripped here: traits and
        personality_dimensions are client-supplied collections too, and they are
        deliberately RETAINED, because a rehydrated mind must be the same character. An
        entry is therefore bounded by whatever personality the client sent, not by a
        constant. (initial_working_memory is unbounded in its own right whatever its
        declared fields, because WorkingMemory sets extra="allow".) remark_catalogue is
        RETAINED for the same reason as traits: a relinked mind must name remarks
        against the grammar it was created with, or its conversational turns would
        silently stop being validated (NPC-1916). It is world-sized, not
        client-prose-sized: one short row per wire remark. dimensions is RETAINED
        for the same reason (NPC-2312): a relinked mind must keep refusing a turn that
        omits its graded values, and keep showing band names on heard lines.

        initial_working_memory is different: Mind.reattach DOES read it (the
        `config.initial_working_memory or WorkingMemory()` line in mind.py), and there is
        no live mind in the branch that calls reattach to take it from. Dropping it is
        therefore a deliberate behavioral choice - a relinked mind starts from a blank
        WorkingMemory. Unlike traits or embedding_model, the creating snapshot is stale
        by relink time: the mind's working memory moved on while it was resident and was
        discarded at release, so replaying it would resurrect old state rather than
        restore fidelity. This also preserves the pre-NPC-1023 behavior exactly.
        """
        return config.model_copy(
            update={"initial_long_term_memories": [], "initial_working_memory": None}
        )

    def _config_for(self, mind_id: str, memory_storage_path: str | None = None) -> MindConfig:
        """Resolve the MindConfig to use for a non-resident mind.

        Precedence, strongest first:
          1. The config this server recorded for the mind (in-memory). It wins even
             when the caller also supplies a path: a disagreeing caller path is a
             client error, not a relocation instruction.
          1b. A persisted JSON sidecar written at create_mind time (NPC-1032). This
              closes the fidelity gap across a server restart: the sidecar carries
              the full creating config, so a restarted server recovers traits,
              personality_dimensions, llm_model, embedding_model, remark_catalogue,
              and dimensions — not just the storage path.
          2. A default config pointed at the caller-supplied memory_storage_path.
             The restart fallback when no sidecar exists (e.g. a mind created before
             NPC-1032). Closes addressability but not fidelity: traits,
             personality_dimensions, llm_model, embedding_model, remark_catalogue,
             and dimensions all reset to defaults, so a mind whose creating config
             set a non-default embedding_model is rehydrated with the wrong model
             querying its stored vectors (silent mismatch).
          3. A fully default config. A genuine gap, not a safe default.
        """
        recorded = self.mind_configs.get(mind_id)
        if recorded is not None:
            # Compare normalized, so "./db", "db" and "db/" - the same directory spelled
            # three ways - do not trip the warning. A diagnostic that cries wolf on a
            # caller who agrees with the record gets filtered out by that client before
            # the stale-path case it exists for ever arrives, which is worse than no
            # warning at all.
            #
            # normpath is purely textual, and deliberately so: it collapses "." and
            # redundant separators without touching the filesystem. It therefore does
            # NOT equate a symlink with its target, does NOT account for
            # case-insensitive filesystems, and does NOT equate a relative spelling with
            # an absolute one. Those still produce a false warning; realpath would fix
            # the first two at the cost of a filesystem call on every resolve, including
            # for paths that may not exist.
            if memory_storage_path and os.path.normpath(memory_storage_path) != os.path.normpath(
                recorded.memory_storage_path
            ):
                # Discarding the caller's path silently would let a destructive
                # forget_mind report success over a location the caller never named.
                # The record still wins - this is diagnosable, not negotiable.
                logger.warning(
                    f"Ignoring memory_storage_path={memory_storage_path!r} for {mind_id}: "
                    f"recorded config says {recorded.memory_storage_path!r}"
                )
            return recorded

        # Case 1b: try loading from the persisted sidecar (NPC-1032).
        probe_path = memory_storage_path or DEFAULT_MEMORY_STORAGE_PATH
        persisted = self._load_persisted_config(probe_path, mind_id)
        if persisted is not None:
            self.mind_configs[mind_id] = persisted
            return persisted

        return MindConfig(
            traits=[],
            memory_storage_path=memory_storage_path or DEFAULT_MEMORY_STORAGE_PATH,
        )

    def _register_tools_and_resources(self):
        """Register all tools and resources with MCP"""

        # === Tools ===

        @self.mcp.tool()
        async def create_mind(
            mind_id: str,
            entity_id: str,
            config: MindConfig,
            ctx: Context = None,
        ) -> MindInfoResponse:
            """Create a new NPC mind

            mind_id (PK) and entity_id (FK) are deliberately distinct first-class ids:
            the mind owns its memory under the PK; the FK names the simulation entity
            the mind drives and is what per-NPC logs attribute to.

            Args:
                mind_id: The mind's own identifier (PK). Keys self.minds and the
                    memory collection.
                entity_id: The simulation entity this mind drives (FK).
                config: Cognitive configuration - traits, LLM settings, memory
                    settings, personality dimensions, initial state.
            """
            self._safe_sidecar_name(mind_id)
            mind = Mind.from_config(mind_id, entity_id, config)
            # Remember how this mind was built - not just where it lives - so a later
            # relink/forget can address it and rehydrate it faithfully once it is no
            # longer resident (NPC-1023).
            recorded = self._config_to_record(config)
            # Persist before registering: if the write fails (read-only disk,
            # permissions) the caller gets an error rather than a half-registered
            # mind whose sidecar is missing.
            self._persist_config_for(mind_id, recorded)
            self.minds[mind_id] = mind
            self.mind_configs[mind_id] = recorded

            return MindInfoResponse(status="created", mind_id=mind_id, entity_id=entity_id)

        @self.mcp.tool()
        async def decide_action(
            mind_id: str,
            observation: dict,
            events: list = None,
            deliberation: Deliberation = "deep",
            ctx: Context = None,
        ) -> dict:
            """Process observation from simulation and decide on an action

            mind_id is the routing primary key: it selects which mind in self.minds
            handles this request and keys that mind's memory collection. It is distinct
            from the entity_id foreign key carried inside the observation, which names
            the simulation entity the mind drives. In correct operation the two agree
            (the routed mind drives that entity); a divergence is logged (both ids) and
            the request is rejected, since a decision on a misrouted observation would
            be garbage.

            Args:
                mind_id: Routing primary key (PK) selecting the mind; distinct from the
                    observation entity_id foreign key (FK).
                observation: Structured observation dict (will be validated to Observation
                    model); carries the entity_id FK the pipeline attributes work to.
                events: List of mind events
                deliberation: "deep" (default) makes two LLM calls (model-written memory
                    queries + full reflection). "tactical" synthesizes queries without an
                    LLM call and asks for a brief single-call reflection.

            Returns:
                dict with status, action, error_message, and request_id
            """
            request_id = str(uuid.uuid4())[:8]
            logger.debug(f"[{request_id}] decide_action called for mind_id={mind_id}")

            # Set once the pipeline is entered; None before, which is what keeps
            # pre-pipeline rejections telemetry-free.
            spend: dict | None = None
            deadline = None
            started = None
            known_mind = self.minds.get(mind_id)
            entity_for_logs = known_mind.entity_id if known_mind is not None else "unknown"

            def _spent() -> dict | None:
                """Telemetry for a failed attempt, from the round-trip ledger."""
                if spend is None:
                    return None
                return DecisionTelemetry.from_step_usage(
                    spend,
                    per_step_ms={},
                    server_ms=int((time.monotonic() - started) * 1000),
                    model=known_mind.billed_model if known_mind is not None else "",
                ).model_dump()

            try:
                if mind_id not in self.minds:
                    logger.warning(f"[{request_id}] Mind {mind_id} not found")
                    return _error_response(request_id, f"Mind {mind_id} not found")

                mind = self.minds[mind_id]

                # Validate observation
                try:
                    obs = Observation.model_validate(observation)
                except ValidationError as e:
                    logger.exception(f"[{request_id}] Observation validation failed for {mind_id}")
                    return _error_response(
                        request_id, f"Invalid observation format: {str(e)}", details=str(e)
                    )

                # Deserialize and validate events if provided
                mind_events = []
                if events is not None:
                    try:
                        mind_events = [MindEvent.model_validate(e) for e in events]
                    except ValidationError as e:
                        logger.exception(f"[{request_id}] Event validation failed for {mind_id}")
                        return _error_response(
                            request_id, f"Invalid event format: {str(e)}", details=str(e)
                        )

                # Defensive misrouting check: mind_id (PK) routes the request while the
                # observation carries its own entity_id (FK). In correct operation these
                # agree (the mind drives that entity); a divergence means the observation
                # was routed to the wrong mind. Fail loud at the boundary - log both ids
                # (so misrouting stays diagnosable) and reject, since a decision computed
                # on a misrouted observation would be garbage.
                if obs.entity_id != mind.entity_id:
                    logger.warning(
                        f"[{request_id}] entity_id mismatch for mind {mind_id}: "
                        f"observation entity_id={obs.entity_id} but mind entity_id={mind.entity_id} "
                        f"(misrouting — rejecting the request)"
                    )
                    return _error_response(
                        request_id,
                        f"entity_id mismatch: observation '{obs.entity_id}' "
                        f"but mind drives '{mind.entity_id}'",
                    )

                # Extract conversation observations from INTERACTION_OBSERVATION events.
                # Pass the entity FK so per-NPC log lines attribute to the NPC's Events tab.
                conversation_obs = _extract_conversation_observations(mind_events, mind.entity_id)
                mind.update_conversations(conversation_obs)
                mind.update_events(mind_events, obs.current_simulation_time)

                # Built on the Mind rather than inline, so an out-of-process
                # caller (the decision-cycle measurement harness) runs on the
                # same construction this tool does instead of a hand-copy that
                # drifts. Built BEFORE recording the new deliberation snapshot so
                # format_wakeup_delta_digest can compare against the previous
                # deliberation's timestamp and location (CE04).
                state = mind.build_pipeline_state(obs, deliberation)

                # Remember when "now" was (and where the NPC stood), so consolidation
                # can stamp written memories with real game time and the next wake-up
                # can compute the elapsed deliberation delta.
                mind.record_deliberation_snapshot(obs)

                # Run cognitive pipeline
                logger.debug(f"[{request_id}] Running cognitive pipeline for {mind_id}")
                deadline = asyncio.timeout(DECISION_DEADLINE_SECONDS)
                started = time.monotonic()
                with recording_round_trips() as spend:
                    async with deadline:
                        result = await mind.pipeline.process(state)

                mind.working_memory = result.working_memory
                mind.daily_memories.extend(result.daily_memories)
                mind.event_buffer = result.recent_events

                # Clean up any bids that were responded to. Pass the entity FK so the
                # per-NPC bid-cleanup log lines attribute to the NPC's Events tab.
                _cleanup_responded_bids(
                    result.chosen_action, mind.pending_incoming_bids, request_id, mind.entity_id
                )

                if result.chosen_action is None:
                    logger.warning(f"[{request_id}] Pipeline returned no action for {mind_id}")
                    return _error_response(
                        request_id,
                        "Pipeline did not select an action",
                        telemetry=DecisionTelemetry.from_pipeline_state(
                            result, mind.billed_model
                        ).model_dump(),
                    )

                logger.info(
                    f"[{request_id}] Successfully processed decision for {mind_id}: {result.chosen_action.action}"
                )
                telemetry = DecisionTelemetry.from_pipeline_state(result, mind.billed_model)
                # wire_payload, not model_dump: a MOVE_TO names a place, and an act
                # names a message or place, by this cycle's handle (p1, m3...);
                # this is the one point where a handle becomes the real id the
                # simulation expects (NPC-1643, NPC-2021).
                action_payload = result.chosen_action.wire_payload(result)
                # The goal-options selection contract is absent-not-null: an
                # off-menu answer omits these keys entirely, so the simulation's
                # apply lane can key on presence rather than null-checking.
                for key in ("selected_option_id", "selection_rationale"):
                    if action_payload.get(key) is None:
                        action_payload.pop(key, None)
                query_payload = (
                    result.query.model_dump(exclude_none=True) if result.query is not None else None
                )
                return _success_response(
                    request_id, action_payload, telemetry.model_dump(), query_payload
                )

            except ValidationError as e:
                logger.warning(
                    f"[{request_id}] Validation failed in decide_action for {mind_id}: {str(e)}"
                )
                return _error_response(
                    request_id, "Action validation failed", details=str(e), telemetry=_spent()
                )
            except TimeoutError as err:
                if deadline is not None and deadline.expired():
                    spent = _spent()
                    logger.warning(
                        f"[{request_id}] [{entity_for_logs}] Decision deadline of "
                        f"{DECISION_DEADLINE_SECONDS:g} s exceeded for {mind_id}; abandoning "
                        f"({spent['model_calls']} model calls, "
                        f"{spent['unreported_calls']} unreported, {spent['total_tokens']} tokens)"
                    )
                    return _error_response(
                        request_id,
                        f"Decision deadline of {DECISION_DEADLINE_SECONDS:g} s exceeded",
                        telemetry=spent,
                    )
                logger.warning(
                    f"[{request_id}] [{entity_for_logs}] Provider timeout in "
                    f"decide_action for {mind_id}: {err}"
                )
                return _error_response(
                    request_id, "Provider timeout", details=str(err), telemetry=_spent()
                )
            except asyncio.CancelledError:
                # The game abandoned the decision (notifications/cancelled). Log
                # what the cancelled thinking cost, then re-raise: swallowing a
                # cancel would wedge the SDK's cancel scope. No await in here --
                # a cancelled task must not suspend again. Nothing is applied to
                # the mind after a cancel (the post-pipeline mutations never ran).
                spent = _spent()
                if spent is not None:
                    elapsed_ms = spent["server_ms"]
                    logger.warning(
                        f"[{request_id}] [{entity_for_logs}] Decision cancelled by the client "
                        f"after {elapsed_ms} ms for {mind_id} "
                        f"({spent['model_calls']} model calls, "
                        f"{spent['unreported_calls']} unreported, {spent['total_tokens']} tokens)"
                    )
                raise
            except Exception:
                logger.exception(f"[{request_id}] Unexpected error in decide_action for {mind_id}")
                return _error_response(request_id, "Unexpected server error", telemetry=_spent())

        @self.mcp.tool()
        async def prewarm_mind(
            mind_id: str,
            ctx: Context = None,
        ) -> MindInfoResponse:
            """Get a mind's provider ready for a decision that is about to be asked for.

            Call it a few steps before arrival at whatever will need the decision. It makes
            no LLM call, changes nothing about the mind, and is safe to repeat or omit.

            Returns "prewarmed" when the next decision will find a started worker,
            "unsupported" when this provider has nothing to warm (or warming is turned
            off or failed), and "not_found" for an unknown mind.

            Args:
                mind_id: Mind about to decide
            """
            mind = self.minds.get(mind_id)
            if mind is None:
                return MindInfoResponse(status="not_found", mind_id=mind_id)
            warmed = await asyncio.to_thread(mind.pipeline.prewarm)
            return MindInfoResponse(
                status="prewarmed" if warmed else "unsupported",
                mind_id=mind_id,
                entity_id=mind.entity_id,
            )

        @self.mcp.tool()
        async def consolidate_memories(
            mind_id: str,
            ctx: Context = None,
        ) -> ConsolidationResponse:
            """Consolidate daily memories into long-term storage

            Args:
                mind_id: Mind to consolidate memories for
            """
            if mind_id not in self.minds:
                return ConsolidationResponse(status="error", consolidated_count=0)

            mind = self.minds[mind_id]

            if mind.last_simulation_time is None:
                logger.warning(
                    f"Consolidating mind {mind_id} before it has ever decided - no observed "
                    "simulation time is available, so these memories are written without a "
                    "timestamp and will abstain on recency rather than claim a false one."
                )

            count = await mind.consolidate()
            return ConsolidationResponse(status="success", consolidated_count=count)

        @self.mcp.tool()
        async def cleanup_mind(
            mind_id: str,
            ctx: Context = None,
        ) -> MindInfoResponse:
            """Release a mind from memory while RETAINING its persisted collection.

            This drops the in-memory Mind instance (frees its pipeline/working state)
            but deliberately does NOT delete the ChromaDB collection. The retained
            collection is what lets a later relink_mind re-attach via Mind.reattach
            and recover the mind's long-term memory. To actually erase memory, use
            forget_mind. The "released" status reflects this retain-on-release
            contract (the mind is released, its memory persists).

            Args:
                mind_id: Mind to release
            """
            # The mind is still registered here, so its entity_id (FK) is available;
            # surface it in the response so release is symmetric with create_mind.
            # (The Godot client ignores this optional field, so this is non-breaking.)
            entity_id = None
            if mind_id in self.minds:
                entity_id = self.minds[mind_id].entity_id
                del self.minds[mind_id]

            return MindInfoResponse(status="released", mind_id=mind_id, entity_id=entity_id)

        @self.mcp.tool()
        async def relink_mind(
            mind_id: str,
            entity_id: str,
            memory_storage_path: str | None = None,
            ctx: Context = None,
        ) -> MindInfoResponse:
            """Re-bind a mind to a (possibly new) driven entity, rehydrating if needed.

            Three paths:
            - Mind still resident in self.minds: rebind its entity_id (FK) in place
              and report "relinked". No collection work - the live mind already holds
              its memory.
            - Mind released but its collection retained (cleanup_mind kept it): if
              collection_exists, rehydrate via Mind.reattach (no re-seeding), register
              it under the PK, and report "relinked".
            - Neither resident nor a retained collection: report "not_found".

            Args:
                mind_id: The mind's own identifier (PK) - keys self.minds and the
                    retained collection.
                entity_id: The simulation entity this mind should now drive (FK).
                memory_storage_path: Where to look for the retained collection when
                    this server has no record of the mind - i.e. after a restart.
                    Optional, and ignored when a recorded config exists (that config
                    is ground truth); omitting it preserves the previous behavior of
                    probing the default path, so an older client stays compatible.
                    Supplying it restores addressability but not the rest of the
                    creating config - see _config_for.
            """
            # Resident: rebind the FK in place. mind_id (PK) is the stable identity;
            # the driven entity can change across relinks.
            if mind_id in self.minds:
                self.minds[mind_id].entity_id = entity_id
                return MindInfoResponse(status="relinked", mind_id=mind_id, entity_id=entity_id)

            # Not resident: rehydrate from a retained collection if one survives.
            # The config must be the one this mind was CREATED with, not a freshly
            # defaulted one (NPC-1023). It decides both where to probe and how to
            # rebuild the mind - most sharply embedding_model, which must match the
            # model that wrote the stored vectors. See self.mind_configs.
            config = self._config_for(mind_id, memory_storage_path)
            if VectorDBMemory.collection_exists(config.memory_storage_path, f"mind_{mind_id}"):
                mind = Mind.reattach(mind_id, entity_id, config)
                self.minds[mind_id] = mind
                self.mind_configs[mind_id] = self._config_to_record(config)
                return MindInfoResponse(status="relinked", mind_id=mind_id, entity_id=entity_id)

            return MindInfoResponse(status="not_found", mind_id=mind_id, entity_id=entity_id)

        @self.mcp.tool()
        async def forget_mind(
            mind_id: str,
            memory_storage_path: str | None = None,
            ctx: Context = None,
        ) -> MindInfoResponse:
            """Permanently erase a mind's memory and drop it from the registry.

            The destructive counterpart to cleanup_mind: it deletes the persisted
            ChromaDB collection outright (not VectorDBMemory.clear, which would
            recreate an empty collection), so collection_exists is False afterward
            and a subsequent relink_mind reports "not_found". Also drops the
            in-memory Mind if still resident.

            Returns "forgotten" only when something was actually erased - a resident
            mind, a retained collection, or both. When neither is found the status is
            "not_found", matching relink_mind. "forgotten" is a claim that memory was
            destroyed, so it must never be returned over a collection that survived:
            telling the caller a mind is gone when it is not is worse than an honest
            "not_found" (NPC-1023).

            Args:
                mind_id: Mind to forget
                memory_storage_path: Where to look for the collection when this server
                    has no record of the mind - i.e. after a restart. Optional and
                    ignored when a recorded config exists; omitting it preserves the
                    previous default-path behavior, so an older client stays
                    compatible. Without it, a restarted server cannot erase a mind
                    that lived on a custom path and reports "not_found" rather than
                    claiming a deletion it did not perform.
            """
            entity_id = None
            # Erase where this mind actually lives, not where the default config
            # points - see _config_for (NPC-1023).
            storage_path = self._config_for(mind_id, memory_storage_path).memory_storage_path
            collection_name = f"mind_{mind_id}"
            erased = False

            # Resolve the FK (if resident) and drop the in-memory instance. The live
            # store's client is reused for the delete when resident; otherwise open a
            # client just to delete the retained collection.
            if mind_id in self.minds:
                mind = self.minds[mind_id]
                entity_id = mind.entity_id
                # Delete-if-exists, matching the non-resident branch below. An
                # unguarded raise here would skip the registry drop on the next
                # line, leaving a mind resident that the caller was told to forget
                # - the collection being already gone is the desired end state, not
                # a failure. The store's collection is keyed by the same mind PK as
                # collection_name above (Mind.from_config / Mind.reattach).
                mind.memory_store.drop_collection()
                del self.minds[mind_id]
                # A resident mind is something to erase in its own right: dropping the
                # live instance is a real effect even if its collection was already
                # gone (the tolerates-an-already-deleted-collection path).
                erased = True
            elif VectorDBMemory.collection_exists(storage_path, collection_name):
                # Non-resident: delete via a bare client (no encoder load, no
                # get_or_create_collection that would recreate the collection first).
                VectorDBMemory.delete_collection(storage_path, collection_name)
                erased = True

            # Always clean up the recorded config and sidecar on forget, even
            # when the collection itself is already gone (the sidecar could be
            # orphaned if, e.g., Chroma storage was wiped externally).
            self.mind_configs.pop(mind_id, None)
            self._delete_persisted_config(storage_path, mind_id)

            if not erased:
                return MindInfoResponse(status="not_found", mind_id=mind_id, entity_id=entity_id)

            return MindInfoResponse(status="forgotten", mind_id=mind_id, entity_id=entity_id)

        # === Resources ===

        @self.mcp.resource("mind://{mind_id}/state")
        async def get_mind_state(mind_id: str) -> str:
            """Get the mind's complete mental state"""
            if mind_id not in self.minds:
                return json.dumps({"error": f"Mind {mind_id} not found"})

            mind = self.minds[mind_id]

            state_response = MindStateResponse(
                entity_id=mind.entity_id,
                traits=mind.traits,
                working_memory=mind.working_memory,
                daily_memories_count=len(mind.daily_memories),
                long_term_memory_count=mind.memory_store.collection.count(),
                active_conversations=list(mind.conversation_histories.keys()),
            )

            return state_response.model_dump_json(indent=2)

        @self.mcp.resource("mind://{mind_id}/working_memory")
        async def get_working_memory(mind_id: str) -> str:
            """Get mind's current working memory"""
            if mind_id not in self.minds:
                return json.dumps({"error": f"Mind {mind_id} not found"})

            mind = self.minds[mind_id]
            return mind.working_memory.model_dump_json(indent=2)

        @self.mcp.resource("mind://{mind_id}/daily_memories")
        async def get_daily_memories(mind_id: str) -> str:
            """Get mind's accumulated daily memories"""
            if mind_id not in self.minds:
                return json.dumps({"error": f"Mind {mind_id} not found"})

            mind = self.minds[mind_id]
            return json.dumps(
                [{"content": m.content, "importance": m.importance} for m in mind.daily_memories],
                indent=2,
            )
