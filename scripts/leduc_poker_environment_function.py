import os
import re
import random
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from threading import Lock, Semaphore

from trl.experimental.openenv import generate_rollout_completions


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GAME_TO_TASK_ID_RANGE = {
    "goofspiel": (0, 99999999),
    "liars_dice": (100000000, 199999999),
    "leduc_poker": (200000000, 299999999),
    "gin_rummy": (300000000, 399999999),
    "othello": (400000000, 499999999),
    "backgammon": (500000000, 599999999),
    "hex": (600000000, 699999999),
    "clobber": (700000000, 799999999),
}

SELECTED_GAME = "leduc_poker"
REQUEST_TIMEOUT_SECONDS = 2400
INIT_TIMEOUT_SECONDS = 300
MAX_EPISODE_TOKENS = 16384
MAX_PROMPT_LEN = 16384 - 512

MCTS_CONFIG = {
    "opponent": "mcts",
    "mcts_max_simulations": 50,
    "mcts_num_rollouts": 1,
}

# Reward shaping constants
INVALID_ACTION_PENALTY = 0.10
FOLD_STRONG_HAND_PENALTY = 0.08   # penalty for folding with K or paired hand
CALL_WEAK_HAND_BONUS = 0.03       # small bonus for calling with reasonable equity
RAISE_STRONG_HAND_BONUS = 0.05    # bonus for raising with K or pair
FOLD_BLUFF_CATCH_BONUS = 0.03     # bonus for folding J against heavy raise
SHAPING_REWARD_CLIP = 0.40
TERMINAL_REWARD_CLIP = 1.00

# Leduc card ranks (higher = stronger)
CARD_RANK = {"J": 1, "Q": 2, "K": 3}

REASONING_TAG_PAIRS = [
    ("think", "think"),
    ("thinking", "thinking"),
    ("reasoning", "reasoning"),
    ("thought", "thought"),
    ("reflection", "reflection"),
]

_ROLLOUT_STATE: dict = {}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _is_truthy_env(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))


def remove_reasoning_tags(text: str) -> str:
    cleaned = text
    for tag_name, close_name in REASONING_TAG_PAIRS:
        cleaned = re.sub(
            rf"<{tag_name}>.*?</{close_name}>",
            "",
            cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        close_tag = f"</{close_name}>"
        if close_tag in cleaned:
            cleaned = cleaned.split(close_tag)[-1]
        open_match = re.search(rf"<{tag_name}>", cleaned, flags=re.IGNORECASE)
        if open_match:
            cleaned = cleaned[: open_match.start()]
    cleaned = re.sub(r"\n\s*\n\s*\n", "\n\n", cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Observation / state parsing
# ---------------------------------------------------------------------------

def extract_and_format_observation(obs_text: str) -> str:
    return obs_text or ""


def _extract_legal_action_map(observation: str) -> dict[str, str]:
    if not observation:
        return {}
    match = re.search(
        r"Legal Actions:\s*\n(.*?)(?:\n\nYour choice|\nYour choice|\Z)",
        observation,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return {}

    block = match.group(1)
    mapping: dict[str, str] = {}
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "->" in line:
            left, right = line.split("->", 1)
            action_id = left.strip()
            label = right.strip()
        else:
            action_id = line.strip()
            label = action_id
        if re.fullmatch(r"-?\d+", action_id):
            mapping[action_id] = label
    return mapping


def _extract_poker_state(observation: str) -> dict:
    """Parse key Leduc Poker state features from observation text."""
    state: dict = {
        "private_card": None,
        "community_card": None,
        "has_pair": False,
        "private_rank": 0,
        "pot_size": 0,
        "round": 1,
        "facing_raise": False,
        "my_contribution": 0,
    }

    # Private card (e.g. "Your card: Kh" or "Private card: Ks")
    private_match = re.search(
        r"(?:Your card|Private card|Hole card|Hand)[:\s]+([JQK][shdc♠♥♦♣]?)",
        observation,
        flags=re.IGNORECASE,
    )
    if private_match:
        card_str = private_match.group(1).upper()
        state["private_card"] = card_str[0]
        state["private_rank"] = CARD_RANK.get(card_str[0], 0)

    # Community card (e.g. "Community card: Qd")
    community_match = re.search(
        r"(?:Community card|Board card|Flop)[:\s]+([JQK][shdc♠♥♦♣]?)",
        observation,
        flags=re.IGNORECASE,
    )
    if community_match:
        card_str = community_match.group(1).upper()
        state["community_card"] = card_str[0]
        state["round"] = 2
        # Check for pair
        if state["private_card"] and state["private_card"] == card_str[0]:
            state["has_pair"] = True

    # Pot size
    pot_match = re.search(r"[Pp]ot[:\s]+(\d+)", observation)
    if pot_match:
        state["pot_size"] = int(pot_match.group(1))

    # Detect if facing a raise (someone already bet/raised this round)
    # Look for bet size context or "call" in legal actions
    facing_raise = bool(
        re.search(r"(?:call|facing|to call|raise to)", observation, flags=re.IGNORECASE)
    )
    state["facing_raise"] = facing_raise

    return state


def _parse_action_id(
    completion_text: str,
    legal_action_map: dict[str, str],
) -> str:
    if not legal_action_map:
        return ""

    cleaned = remove_reasoning_tags(completion_text or "")
    if cleaned.endswith("</s>"):
        cleaned = cleaned[:-5]
    if "Action:" in cleaned:
        cleaned = cleaned.split("Action:")[-1].strip()

    # Direct numeric match
    for num in re.findall(r"-?\d+", cleaned):
        if num in legal_action_map:
            return num

    # Label match (fold/check/call/raise)
    normalized = cleaned.strip().lower()
    for action_id, label in legal_action_map.items():
        if normalized == label.strip().lower():
            return action_id

    # Keyword match for poker actions
    keyword_map = {
        "fold": ["fold"],
        "call": ["call", "check"],
        "raise": ["raise", "bet"],
    }
    for poker_action, keywords in keyword_map.items():
        if any(kw in normalized for kw in keywords):
            for action_id, label in legal_action_map.items():
                if poker_action in label.lower():
                    return action_id

    return ""


def _select_fallback_action(legal_action_map: dict[str, str], state: dict) -> str:
    """Fallback: prefer check/call over fold when equity is decent."""
    if not legal_action_map:
        return ""

    private_rank = state.get("private_rank", 0)
    has_pair = state.get("has_pair", False)

    # With strong hand, prefer raise/call over fold
    if has_pair or private_rank >= 3:
        for action_id, label in legal_action_map.items():
            if "raise" in label.lower() or "call" in label.lower():
                return action_id

    # With medium hand, prefer call/check over fold
    if private_rank >= 2:
        for action_id, label in legal_action_map.items():
            if "call" in label.lower() or "check" in label.lower():
                return action_id

    # Default: lowest action id (usually check/call/fold in that order)
    return sorted(legal_action_map.keys(), key=lambda x: int(x))[0]


def _compute_shaping_reward(
    state: dict,
    action_label: str,
    parse_failed: bool,
) -> float:
    """Compute intermediate reward shaping based on poker strategy heuristics."""
    if parse_failed:
        return -INVALID_ACTION_PENALTY

    reward = 0.0
    action_lower = action_label.strip().lower()
    private_rank = state.get("private_rank", 0)
    has_pair = state.get("has_pair", False)
    facing_raise = state.get("facing_raise", False)

    is_fold = "fold" in action_lower
    is_call = "call" in action_lower or "check" in action_lower
    is_raise = "raise" in action_lower or "bet" in action_lower

    # Strong hand = pair, or K (round 1), or community-matching card (round 2)
    strong_hand = has_pair or private_rank == 3
    weak_hand = private_rank == 1 and not has_pair

    if is_raise and strong_hand:
        reward += RAISE_STRONG_HAND_BONUS
    elif is_fold and strong_hand:
        reward -= FOLD_STRONG_HAND_PENALTY
    elif is_fold and weak_hand and facing_raise:
        reward += FOLD_BLUFF_CATCH_BONUS
    elif is_call and private_rank >= 2:
        reward += CALL_WEAK_HAND_BONUS

    return reward


def _extract_terminal_reward(step_block: dict, observation_text: str) -> float:
    info = step_block.get("info", {}) if isinstance(step_block, dict) else {}

    cumulative_reward = info.get("cumulative_reward")
    if isinstance(cumulative_reward, (int, float)):
        return _clamp(float(cumulative_reward), -TERMINAL_REWARD_CLIP, TERMINAL_REWARD_CLIP)

    your_return_match = re.search(r"Your Return:\s*([+-]?\d+(?:\.\d+)?)", observation_text or "")
    if your_return_match:
        return _clamp(float(your_return_match.group(1)), -TERMINAL_REWARD_CLIP, TERMINAL_REWARD_CLIP)

    normalized_match = re.search(r"Normalized Score:\s*([+-]?\d+(?:\.\d+)?)", observation_text or "")
    result_match = re.search(r"Result:\s*(WIN|LOSS|DRAW)", observation_text or "", flags=re.IGNORECASE)
    if normalized_match:
        normalized_value = float(normalized_match.group(1))
        if result_match:
            result = result_match.group(1).upper()
            if result == "LOSS":
                normalized_value = -abs(normalized_value) if normalized_value != 0 else -1.0
            elif result == "WIN":
                normalized_value = abs(normalized_value) if normalized_value != 0 else 1.0
            else:
                normalized_value = 0.0
        return _clamp(normalized_value, -TERMINAL_REWARD_CLIP, TERMINAL_REWARD_CLIP)

    step_reward = _safe_float(step_block.get("reward", 0.0), default=0.0)
    return _clamp(step_reward, -TERMINAL_REWARD_CLIP, TERMINAL_REWARD_CLIP)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Leduc Poker player.

GAME RULES:
- Leduc Poker uses a 6-card deck: Jack (J), Queen (Q), King (K), each in 2 suits.
- 2 players. Each player receives 1 private (hole) card.
- Round 1 (Pre-flop): Betting round with only private cards.
- Round 2 (Post-flop): A community card is revealed. Second betting round.
- Showdown: Higher card wins. A PAIR (private card matches community card) beats any non-pair.
  Among non-pairs: K > Q > J. Among pairs: pair of K > pair of Q > pair of J.

ACTIONS:
- fold: Surrender the pot (lose current bet).
- check/call: Match the current bet (or pass if no bet).
- raise: Increase the bet.

STRATEGY TIPS:
- With a K or a pair: consider raising aggressively to build the pot.
- With a J facing a raise: folding is often correct unless pot odds are very favorable.
- With a Q: play cautiously — call moderate bets, but avoid large re-raises without a pair.
- After the community card is revealed, re-evaluate: a pair dramatically improves your hand.
- Bluff sparingly — MCTS opponents adjust to exploit predictable patterns.

OUTPUT FORMAT:
Think briefly, then output ONLY the action ID number on its own line.
Example:
Thought:
I have a King which is the strongest card. I should raise.

Action:
2
"""


def _get_system_prompt() -> str:
    return SYSTEM_PROMPT.strip()


# ---------------------------------------------------------------------------
# Curriculum scheduler
# ---------------------------------------------------------------------------

class CurriculumScheduler:
    """Progressive turn-limit curriculum for Leduc Poker."""

    def __init__(
        self,
        initial_max_turn: int = 2,
        final_max_turn: int = 10,
        rollouts_per_stage: int = 1280,
        warmup_rollouts: int = 128,
    ):
        self.initial_max_turn = initial_max_turn
        self.final_max_turn = final_max_turn
        self.rollouts_per_stage = rollouts_per_stage
        self.warmup_rollouts = warmup_rollouts
        self.total_rollouts = 0

    def get_max_turn(self) -> int:
        if self.total_rollouts < self.warmup_rollouts:
            return self.initial_max_turn
        adjusted_rollouts = self.total_rollouts - self.warmup_rollouts
        stage = adjusted_rollouts // self.rollouts_per_stage
        return min(self.initial_max_turn + stage, self.final_max_turn)

    def step(self, num_rollouts: int = 1) -> None:
        self.total_rollouts += num_rollouts


# ---------------------------------------------------------------------------
# Episode trace logger
# ---------------------------------------------------------------------------

class EpisodeTraceLogger:
    """Thread-safe JSONL episode tracer."""

    def __init__(self, trace_dir: str, rank: int):
        self.trace_dir = trace_dir
        self.rank = rank
        self._lock = Lock()
        self.log_path = os.path.join(self.trace_dir, f"leduc_poker_episode_traces_rank{rank}.jsonl")
        self.max_text_chars = int(os.environ.get("EPISODE_TRACE_MAX_TEXT_CHARS", "4000"))
        self.sample_rate = float(os.environ.get("EPISODE_TRACE_SAMPLE_RATE", "1.0"))
        os.makedirs(self.trace_dir, exist_ok=True)
        print(f"[EPISODE_TRACE] Writing traces to {self.log_path}")

    def should_log(self) -> bool:
        if self.sample_rate >= 1.0:
            return True
        if self.sample_rate <= 0.0:
            return False
        return random.random() <= self.sample_rate

    def clip_text(self, text: str) -> str:
        if not text:
            return ""
        if len(text) <= self.max_text_chars:
            return text
        return text[: self.max_text_chars] + f"... [truncated {len(text) - self.max_text_chars} chars]"

    def log_episode(self, payload: dict) -> None:
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(__import__("json").dumps(payload, ensure_ascii=True) + "\n")


# ---------------------------------------------------------------------------
# Environment pool initialization
# ---------------------------------------------------------------------------

def _build_env_pool(server_urls: list[str]) -> list[dict[str, str]]:
    env_pool = []
    init_task_id = GAME_TO_TASK_ID_RANGE[SELECTED_GAME][0]

    for idx, base_url in enumerate(server_urls):
        try:
            print(f"[INIT] Initializing leduc_poker env on server {idx}: {base_url}")
            payload = {"task_id": init_task_id, "seed": 42, **MCTS_CONFIG}
            res = requests.post(f"{base_url}/reset", json=payload, timeout=INIT_TIMEOUT_SECONDS)
            res.raise_for_status()
            env_pool.append({"base_url": base_url})
            print(f"[INIT] Server {idx} ready")
        except Exception as e:
            raise RuntimeError(f"Failed to init server {base_url}: {e}") from e

    return env_pool


def _initialize_rollout_state(trainer) -> None:
    if _ROLLOUT_STATE.get("initialized", False):
        return

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
    server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
    if not server_urls:
        raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

    env_pool = _build_env_pool(server_urls)
    rollout_per_stage = int(getattr(trainer.args, "rollouts_per_stage", 1280))
    initial_max_turn = int(getattr(trainer.args, "initial_max_turn", 2))
    final_max_turn = int(os.environ.get("LEDUC_POKER_FINAL_MAX_TURN", "10"))

    _ROLLOUT_STATE["rank"] = rank
    _ROLLOUT_STATE["env_pool"] = env_pool
    _ROLLOUT_STATE["num_servers"] = len(env_pool)
    _ROLLOUT_STATE["thread_pool"] = ThreadPoolExecutor(max_workers=len(env_pool))
    _ROLLOUT_STATE["generation_semaphore"] = Semaphore(1)
    _ROLLOUT_STATE["curriculum"] = CurriculumScheduler(
        initial_max_turn=initial_max_turn,
        final_max_turn=final_max_turn,
        rollouts_per_stage=rollout_per_stage,
        warmup_rollouts=128,
    )
    _ROLLOUT_STATE["initialized"] = True

    trace_enabled = _is_truthy_env(os.environ.get("EPISODE_TRACE_ENABLED", "1"))
    trace_dir = os.environ.get("EPISODE_TRACE_DIR", "").strip()
    _ROLLOUT_STATE["trace_logger"] = None
    if trace_enabled and trace_dir:
        try:
            _ROLLOUT_STATE["trace_logger"] = EpisodeTraceLogger(trace_dir=trace_dir, rank=rank)
        except Exception as e:
            print(f"[EPISODE_TRACE] Failed to initialize logger: {e}")
    elif rank == 0:
        print("[EPISODE_TRACE] Disabled (set EPISODE_TRACE_ENABLED=1 and EPISODE_TRACE_DIR)")


# ---------------------------------------------------------------------------
# Low-level env helpers
# ---------------------------------------------------------------------------

def _reset_environment(env_endpoint: str, game_id: int, timeout: int) -> tuple[str, str]:
    payload = {"task_id": game_id, "seed": random.randint(0, 2**31 - 1), **MCTS_CONFIG}
    reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=timeout)
    reset_res.raise_for_status()
    reset_data = reset_res.json()
    result_block = reset_data["result"]
    episode_id = result_block.get("episode_id", "")
    raw_observation = result_block.get("observation", "")
    return episode_id, extract_and_format_observation(raw_observation)


def _step_environment(
    env_endpoint: str,
    episode_id: str,
    action_to_send: str,
    timeout: int,
) -> tuple[str, float, bool, dict]:
    step_payload = {"action": action_to_send, "episode_id": episode_id}
    step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=timeout)
    step_res.raise_for_status()
    step_data = step_res.json()
    step_block = step_data["result"]
    raw_observation = step_block.get("observation", "")
    formatted_observation = extract_and_format_observation(raw_observation)
    step_reward = _safe_float(step_block.get("reward", 0.0), default=0.0)
    done = bool(step_block.get("done", False))
    return formatted_observation, step_reward, done, step_block


def _full_prompt_fallback_result() -> dict:
    return {
        "prompt_ids": [1],
        "completion_ids": [1],
        "action_mask": [0],
        "logprobs": [1.0],
        "reward": 0.0,
        "final_score": 0.0,
    }


# ---------------------------------------------------------------------------
# Main rollout function
# ---------------------------------------------------------------------------

def rollout_full_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
) -> dict:
    """
    Full-episode rollout with action masking and curriculum scheduling for Leduc Poker.
    Mirrors the structure of liars_dice_environment_function.py.
    """
    _initialize_rollout_state(trainer)

    tokenizer = trainer.processing_class
    curriculum: CurriculumScheduler = _ROLLOUT_STATE["curriculum"]
    env_pool: list[dict] = _ROLLOUT_STATE["env_pool"]
    num_servers = _ROLLOUT_STATE["num_servers"]
    trace_logger: EpisodeTraceLogger | None = _ROLLOUT_STATE.get("trace_logger")
    timeout = REQUEST_TIMEOUT_SECONDS

    current_max_turn = curriculum.get_max_turn()
    task_start, task_end = GAME_TO_TASK_ID_RANGE[SELECTED_GAME]

    def run_single_prompt(index: int, prompt: str) -> tuple[int, dict | None]:
        server_entry = env_pool[index % num_servers]
        env_endpoint = server_entry["base_url"]
        game_id = random.randint(task_start, task_end)

        done = False
        turn_number = 0
        final_reward = 0.0
        invalid_count = 0
        accumulated_shaping_reward = 0.0
        step_records = []
        termination_reason = "unknown"

        episode_prompt_ids: list[int] = []
        episode_completion_ids: list[int] = []
        episode_logprobs: list[float] = []
        episode_action_mask: list[int] = []
        prev_full_ids: list[int] | None = None

        try:
            episode_id, formatted_observation = _reset_environment(
                env_endpoint=env_endpoint,
                game_id=game_id,
                timeout=timeout,
            )
        except Exception as e:
            print(f"[leduc_poker] Failed to reset env (game {game_id}): {e}")
            if trace_logger and trace_logger.should_log():
                trace_logger.log_episode({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "game_id": game_id,
                    "status": "reset_failed",
                    "error": str(e),
                })
            return index, None

        messages = [
            {"role": "system", "content": _get_system_prompt()},
            {"role": "user", "content": formatted_observation},
        ]

        while not done and turn_number < current_max_turn:
            observation_before_action = formatted_observation
            legal_action_map = _extract_legal_action_map(observation_before_action)
            state = _extract_poker_state(observation_before_action)

            if not legal_action_map:
                accumulated_shaping_reward -= INVALID_ACTION_PENALTY
                termination_reason = "no_legal_actions"
                break

            with _ROLLOUT_STATE["generation_semaphore"]:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()

            # Build cumulative action-masked sequence
            if len(prompt_ids) > MAX_PROMPT_LEN:
                print(f"[leduc_poker] Prompt exceeded {MAX_PROMPT_LEN} tokens ({len(prompt_ids)}) at turn {turn_number}")
                termination_reason = "max_prompt_len_exceeded"
                break

            if turn_number == 0:
                episode_prompt_ids = prompt_ids
                prev_full_ids = prompt_ids.copy()
            else:
                if prev_full_ids is None:
                    prev_full_ids = prompt_ids.copy()
                elif prompt_ids[: len(prev_full_ids)] == prev_full_ids:
                    delta_prompt_ids = prompt_ids[len(prev_full_ids):]
                    if delta_prompt_ids:
                        episode_completion_ids.extend(delta_prompt_ids)
                        episode_logprobs.extend([0.0] * len(delta_prompt_ids))
                        episode_action_mask.extend([0] * len(delta_prompt_ids))
                    prev_full_ids = prompt_ids.copy()
                else:
                    prev_full_ids = prompt_ids.copy()

            if completion_ids:
                episode_completion_ids.extend(completion_ids)
                episode_logprobs.extend(logprobs)
                episode_action_mask.extend([1] * len(completion_ids))
                if prev_full_ids is not None:
                    prev_full_ids = prev_full_ids + completion_ids

            messages.append({"role": "assistant", "content": completion_text})

            # Parse action
            action_to_send = _parse_action_id(completion_text, legal_action_map)
            parse_failed = not action_to_send
            if parse_failed or action_to_send not in legal_action_map:
                invalid_count += 1
                accumulated_shaping_reward -= INVALID_ACTION_PENALTY
                action_to_send = _select_fallback_action(legal_action_map, state)

            action_label = legal_action_map.get(action_to_send, "")

            # Reward shaping
            shaping = _compute_shaping_reward(
                state=state,
                action_label=action_label,
                parse_failed=parse_failed,
            )
            if not parse_failed:
                accumulated_shaping_reward += shaping

            # Step environment
            try:
                formatted_observation, step_reward, done, last_step_block = _step_environment(
                    env_endpoint=env_endpoint,
                    episode_id=episode_id,
                    action_to_send=action_to_send,
                    timeout=timeout,
                )
            except Exception as e:
                print(f"[leduc_poker] Step failed: {e}")
                formatted_observation = ""
                step_reward = -0.01
                done = False
                invalid_count += 1
                accumulated_shaping_reward -= INVALID_ACTION_PENALTY
                last_step_block = {}

            obs_lower = formatted_observation.lower()
            if "invalid" in obs_lower or "nothing happens" in obs_lower:
                invalid_count += 1
                accumulated_shaping_reward -= INVALID_ACTION_PENALTY

            if done:
                final_reward = _extract_terminal_reward(last_step_block, formatted_observation)
                termination_reason = "done"
            else:
                messages.append({"role": "user", "content": formatted_observation})

            step_records.append({
                "turn": turn_number,
                "assistant_text": trace_logger.clip_text(completion_text) if trace_logger else completion_text[:200],
                "parsed_action": action_to_send,
                "action_label": action_label,
                "shaping": float(shaping),
                "step_reward": float(step_reward),
                "done": bool(done),
                "parse_failed": bool(parse_failed),
            })

            turn_number += 1

        if not done:
            if termination_reason == "unknown":
                termination_reason = "max_turn_reached"
            final_reward = 0.0

        clipped_shaping = _clamp(accumulated_shaping_reward, -SHAPING_REWARD_CLIP, SHAPING_REWARD_CLIP)
        train_reward = final_reward + clipped_shaping

        print(
            f"[leduc_poker ID:{game_id} Done:{int(done)} T:{turn_number:2d} "
            f"Env:{final_reward:+.3f} Shape:{accumulated_shaping_reward:+.3f} "
            f"ClipShape:{clipped_shaping:+.3f} Inv:{invalid_count}]"
        )

        if trace_logger and trace_logger.should_log():
            trace_logger.log_episode({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "game_id": game_id,
                "environment": "leduc_poker",
                "status": "completed" if done else "truncated",
                "termination_reason": termination_reason,
                "turns": turn_number,
                "final_reward": float(final_reward),
                "raw_shaping_reward": float(accumulated_shaping_reward),
                "clipped_shaping_reward": float(clipped_shaping),
                "train_reward": float(train_reward),
                "invalid_count": invalid_count,
                "steps": step_records,
            })

        # Truncate oversized completion sequences
        if len(episode_completion_ids) > MAX_EPISODE_TOKENS:
            episode_completion_ids = episode_completion_ids[:MAX_EPISODE_TOKENS]
            episode_logprobs = episode_logprobs[:MAX_EPISODE_TOKENS]
            episode_action_mask = episode_action_mask[:MAX_EPISODE_TOKENS]

        return index, {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "action_mask": episode_action_mask,
            "logprobs": episode_logprobs,
            "reward": train_reward,
            "final_score": final_reward,
        }

    # Execute in parallel across env servers
    results = [None] * len(prompts)
    executor: ThreadPoolExecutor = _ROLLOUT_STATE["thread_pool"]

    futures = [
        executor.submit(run_single_prompt, i, p)
        for i, p in enumerate(prompts)
    ]
    for f in as_completed(futures):
        idx, res = f.result()
        results[idx] = res if res is not None else _full_prompt_fallback_result()

    curriculum.step(len(prompts))

    list_results = [r for r in results if r is not None]

    # Batch stats
    finished = sum(1 for r in list_results if r["final_score"] != 0.0)
    wins = sum(1 for r in list_results if r["final_score"] > 0.5)
    avg_return = sum(r["reward"] for r in list_results) / max(len(list_results), 1)
    print(
        f"[leduc_poker BATCH] Finished:{finished}/{len(list_results)} "
        f"Wins:{wins} AvgReturn:{avg_return:.3f} MaxTurn:{current_max_turn}"
    )

    return {
        "prompt_ids": [r["prompt_ids"] for r in list_results],
        "completion_ids": [r["completion_ids"] for r in list_results],
        "action_mask": [r["action_mask"] for r in list_results],
        "logprobs": [r["logprobs"] for r in list_results],
        "env_rewards": [r["reward"] for r in list_results],
    }


def rollout_reward_func(completions, **kwargs):
    rewards = kwargs.get("env_rewards") if kwargs else None
    return [float(r) for r in rewards] if rewards is not None else [0.0] * len(completions)
