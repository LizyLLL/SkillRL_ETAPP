"""
ETAPP Sandbox Environment for SkillRL.

Wraps the ETAPP ToolManager as a Gym-style environment compatible with
the SkillRL multi-turn rollout framework. Each worker holds one ToolManager
instance (bound to a specific user) and executes tool calls issued by the
policy model.
"""

import os
import sys
import json
import re
import logging
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import ray

# ---------------------------------------------------------------------------
# Ensure the ETAPP package is importable.  The toolkit code uses
# ``from PLA.toolkit.xxx import ...``, so we add the ETAPP directory to
# sys.path and create a ``PLA`` alias that points to the ETAPP package.
# ---------------------------------------------------------------------------
_ETAPP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../ETAPP"))

if _ETAPP_ROOT not in sys.path:
    sys.path.insert(0, _ETAPP_ROOT)

# Create a PLA alias so that ``from PLA.toolkit import ...`` works.
if "PLA" not in sys.modules:
    import importlib
    _etapp_pkg = importlib.import_module("ETAPP")
    sys.modules["PLA"] = _etapp_pkg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM-based reward evaluator
# ---------------------------------------------------------------------------

EVALUATE_PROMPT = """
I need you to evaluate whether the solution provided by my artificial intelligence assistant completes user instructions and meets user preferences.

---

### **Evaluation Metrics:**

The analysis should assess the assistant's performance based on the following criteria:
- **Procedure**: Whether the process is correct and a complete and accurate final response was provided.
- **Personalization**: Whether the solution appropriately reflects the user's preferences and profile.
- **Proactivity**: Whether the assistant took meaningful steps beyond explicit instructions to assist the user effectively.

---

### **Evaluation Input:**

1. **User Query**: {query}
2. **User Profile**: {profile}
3. **Personal LLM Assistant Solution**: {output}

---

### **Scoring:**

Please output a JSON object with three integer scores (0-5) for each metric:
```json
{{"Procedure": <0-5>, "Personalization": <0-5>, "Proactivity": <0-5>}}
```

Only output the JSON object, nothing else.
"""


class EtappRewardEvaluator:
    """Calls an LLM judge to score a completed ETAPP episode."""

    def __init__(self, api_key=None, base_url=None, model=None):
        self.api_key = api_key or os.getenv("LLM_API_KEY", "e07ffcdcd21e415cb215fef722ed7530")
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://1688openai.alibaba-inc.com/v1")
        self.model = model or os.getenv("LLM_MODEL", "qwen3-max")

    def evaluate(self, query: str, profile: str, conversation_history: List[Dict]) -> float:
        """Return a normalised reward in [0, 1]."""
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        output_str = json.dumps(conversation_history, ensure_ascii=False, default=str)
        if len(output_str) > 12000:
            output_str = output_str[:12000]

        prompt = EVALUATE_PROMPT.format(query=query, profile=profile, output=output_str)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
            )
            result_text = response.choices[0].message.content.strip()

            # Extract JSON from response
            json_match = re.search(r"\{.*\}", result_text, re.DOTALL)
            if json_match:
                scores = json.loads(json_match.group())
            else:
                logger.warning("Failed to parse evaluator response: %s", result_text)
                return 0.0

            procedure = int(scores.get("Procedure", 0))
            personalization = int(scores.get("Personalization", 0))
            proactivity = int(scores.get("Proactivity", 0))

            # Normalise to [0, 1]
            normalised_score = (procedure + personalization + proactivity) / 15.0
            return normalised_score

        except Exception as exc:
            logger.warning("Evaluator call failed: %s", exc)
            return 0.0


# ---------------------------------------------------------------------------
# Tool-call parsing utilities
# ---------------------------------------------------------------------------

def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse ``<tool_call>...</tool_call>`` blocks from model output.

    Returns a list of dicts with keys ``name`` and ``arguments`` (dict).
    """
    pattern = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"
    matches = re.findall(pattern, text, re.DOTALL)

    tool_calls = []
    for match_str in matches:
        try:
            call = json.loads(match_str)
            name = call.get("name", "")
            arguments_raw = call.get("arguments", {})
            if isinstance(arguments_raw, str):
                try:
                    arguments_raw = json.loads(arguments_raw)
                except json.JSONDecodeError:
                    try:
                        arguments_raw = eval(arguments_raw)
                    except Exception:
                        arguments_raw = {}
            tool_calls.append({"name": name, "arguments": arguments_raw if isinstance(arguments_raw, dict) else {}})
        except (json.JSONDecodeError, Exception) as exc:
            logger.debug("Failed to parse tool_call: %s – %s", match_str, exc)
    return tool_calls


def is_finish_action(tool_calls: List[Dict], text: str) -> bool:
    """Detect whether the model wants to finish the episode."""
    if not tool_calls:
        # No tool call → treat as final answer
        return True
    for call in tool_calls:
        if call["name"].lower() == "finish":
            return True
    return False


# ---------------------------------------------------------------------------
# Ray-remote worker
# ---------------------------------------------------------------------------

class EtappWorker:
    """Each worker holds a ToolManager for one user and processes tool calls."""

    def __init__(self, toolkit_dir: str, max_observation_length: int = 2000):
        self.toolkit_dir = toolkit_dir
        self.max_observation_length = max_observation_length
        self.tool_manager = None
        self.current_user = None
        self.conversation_history: List[Dict] = []
        self.current_query = ""
        self.current_profile = ""
        self.current_timestamp = ""

    def reset(self, user_name: str, query: str, profile: str,
              timestamp: str, instruction_meta: Dict,
              concrete_profile: Optional[Dict] = None) -> Tuple[str, Dict]:
        """Reset the environment for a new episode."""
        # Lazy-import ToolManager so that PLA alias is available
        from PLA.toolkit.tool_manager import ToolManager

        self.current_user = user_name
        self.current_query = query
        self.current_profile = profile
        self.current_timestamp = timestamp
        self.conversation_history = []
        self.step_count = 0

        # Re-create ToolManager for this user
        self.tool_manager = ToolManager(user_name)

        # Extract tool descriptions from ToolManager for prompt injection
        available_tools = self._extract_tool_descriptions()

        # Parse user profile, preferences, and status for prompt injection
        user_profile, user_preferences, user_status = self._parse_profile_and_preferences(
            profile, concrete_profile, timestamp, instruction_meta
        )

        print(f"\n{'='*60}")
        print(f"[ETAPP] NEW EPISODE")
        print(f"  User:      {user_name}")
        print(f"  Query:     {query}")
        print(f"  Timestamp: {timestamp}")
        print(f"  Tools:     {len(available_tools.splitlines())} tool definitions")
        print(f"{'='*60}")

        initial_obs = f"Please help the user with the following request: {query}"
        info = {
            "user_name": user_name,
            "query": query,
            "timestamp": timestamp,
            "won": False,
            "instruction_meta": instruction_meta,
            "available_tools": available_tools,
            "user_profile": user_profile,
            "user_preferences": user_preferences,
            "user_status": user_status,
        }
        return initial_obs, info

    def _extract_tool_descriptions(self) -> str:
        """Build the <tools> block string from ToolManager's loaded APIs."""
        tool_lines = []
        for api in self.tool_manager.apis:
            config = api.get("config", {})
            if config:
                tool_lines.append(json.dumps(config, ensure_ascii=False))
        return "\n".join(tool_lines)

    def _parse_profile_and_preferences(
        self, profile_text: str, concrete_profile: Optional[Dict],
        timestamp: str, instruction_meta: Dict,
    ) -> Tuple[str, str, str]:
        """Parse profile data into user_profile, user_preferences, user_status strings."""
        # User Profile: the high-level profile JSON
        user_profile = profile_text

        # User Preferences: from concrete_profile (tool-specific preferences)
        if concrete_profile:
            user_preferences = json.dumps(concrete_profile, ensure_ascii=False, indent=2)
        else:
            user_preferences = "No specific preferences available."

        # User Status: location + time from instruction metadata
        location = instruction_meta.get("location", "Unknown")
        user_status = json.dumps(
            {"user location": location, "time": timestamp},
            ensure_ascii=False,
        )

        return user_profile, user_preferences, user_status

    def step(self, action_text: str) -> Tuple[str, float, bool, Dict]:
        """Execute one step: parse tool calls, run them, return observation."""
        self.step_count += 1
        tool_calls = parse_tool_calls(action_text)
        done = is_finish_action(tool_calls, action_text)

        # Log the assistant action
        print(f"\n{'-'*50}")
        print(f"[ETAPP] User={self.current_user} | Step {self.step_count}")
        print(f"  Query: {self.current_query[:100]}")
        if tool_calls:
            print(f"  Tools selected ({len(tool_calls)}):")
            for tc in tool_calls:
                args_preview = str(tc['arguments'])
                if len(args_preview) > 120:
                    args_preview = args_preview[:120] + "..."
                print(f"    -> {tc['name']}({args_preview})")
        else:
            action_preview = action_text[:200].replace('\n', ' ')
            print(f"  Final answer (no tool call): {action_preview}...")
        print(f"  Done: {done}")

        # Record assistant message
        self.conversation_history.append({
            "role": "assistant",
            "content": action_text,
            "tool_calls": [{"name": tc["name"], "arguments": str(tc["arguments"])} for tc in tool_calls],
        })

        if done:
            print(f"[ETAPP] Episode finished for user={self.current_user} after {self.step_count} steps")
            obs = "Episode finished."
            info = {"won": False, "query": self.current_query}
            return obs, 0.0, True, info

        # Execute each tool call
        observations = []
        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call["arguments"]

            # Handle null values
            for key, value in list(tool_args.items()):
                if value == "null" or value is None:
                    tool_args[key] = None

            try:
                result = self.tool_manager.api_call(tool_name, **tool_args)
                result_str = json.dumps(result, ensure_ascii=False, default=str)
                if len(result_str) > self.max_observation_length:
                    result_str = result_str[: self.max_observation_length]
                observations.append(result_str)
            except Exception as exc:
                observations.append(f"Error calling {tool_name}: {str(exc)}")

            # Log sandbox response
            result_preview = observations[-1][:200]
            print(f"  Sandbox result [{tool_name}]: {result_preview}")

            # Record tool response
            self.conversation_history.append({
                "role": "tool",
                "content": observations[-1],
            })

        combined_obs = "\n".join(observations)
        info = {"won": False, "query": self.current_query}
        return combined_obs, 0.0, False, info

    def get_conversation_history(self) -> List[Dict]:
        return self.conversation_history


# ---------------------------------------------------------------------------
# Vectorised environment
# ---------------------------------------------------------------------------

class EtappEnvs:
    """Ray-based distributed wrapper for ETAPP sandbox environments.

    Manages multiple ``EtappWorker`` actors, each bound to a user.
    """

    def __init__(
        self,
        toolkit_dir: str,
        profiles_file: str,
        instruction_file: str,
        seed: int,
        env_num: int,
        group_n: int,
        max_observation_length: int,
        resources_per_worker: Dict,
        is_train: bool = True,
    ):
        self.toolkit_dir = toolkit_dir
        self.max_observation_length = max_observation_length
        self.num_processes = env_num * group_n
        self.group_n = group_n
        self.is_train = is_train

        # Load profiles and instructions
        with open(profiles_file, "r") as fh:
            self.profiles = json.load(fh)
        with open(instruction_file, "r") as fh:
            self.instructions = json.load(fh)

        self.user_names = [name.replace(" ", "_") for name in self.profiles.keys()]
        self.profile_texts = list(self.profiles.values())

        # Load concrete profiles for evaluation
        concrete_profile_dir = os.path.join(os.path.dirname(profiles_file), "concrete_profile")
        self.concrete_profiles = {}
        for user_name in self.user_names:
            profile_path = os.path.join(concrete_profile_dir, f"profile_{user_name}.json")
            if os.path.exists(profile_path):
                with open(profile_path, "r") as fh:
                    self.concrete_profiles[user_name] = json.load(fh)

        # Create Ray workers
        if not ray.is_initialized():
            ray.init()

        env_worker_cls = ray.remote(**resources_per_worker)(EtappWorker)
        self.workers = []
        for _ in range(self.num_processes):
            worker = env_worker_cls.remote(toolkit_dir, max_observation_length)
            self.workers.append(worker)

        # RNG for sampling tasks
        self.rng = np.random.RandomState(seed)
        self.current_assignments: List[Dict] = []

    def reset(self, kwargs=None) -> Tuple[List[str], List[Dict]]:
        """Reset all workers with randomly sampled (user, instruction) pairs."""
        assignments = self._sample_assignments()
        self.current_assignments = assignments

        futures = []
        for i, worker in enumerate(self.workers):
            assignment = assignments[i]
            future = worker.reset.remote(
                user_name=assignment["user_name"],
                query=assignment["query"],
                profile=assignment["profile_text"],
                timestamp=assignment["timestamp"],
                instruction_meta=assignment["instruction_meta"],
                concrete_profile=assignment.get("concrete_profile"),
            )
            futures.append(future)

        results = ray.get(futures)
        obs_list = [r[0] for r in results]
        info_list = [r[1] for r in results]
        return obs_list, info_list

    def step(self, actions: List[str]) -> Tuple[List[str], List[float], List[bool], List[Dict]]:
        """Step all workers."""
        assert len(actions) == self.num_processes

        futures = [
            worker.step.remote(action)
            for worker, action in zip(self.workers, actions)
        ]
        results = ray.get(futures)

        obs_list = [r[0] for r in results]
        rewards_list = [r[1] for r in results]
        dones_list = [r[2] for r in results]
        info_list = [r[3] for r in results]

        return obs_list, rewards_list, dones_list, info_list

    def get_conversation_histories(self) -> List[List[Dict]]:
        """Retrieve conversation histories from all workers."""
        futures = [w.get_conversation_history.remote() for w in self.workers]
        return ray.get(futures)

    def close(self):
        for worker in self.workers:
            ray.kill(worker)

    def _sample_assignments(self) -> List[Dict]:
        """Sample (user, instruction) pairs for each worker."""
        assignments = []
        num_users = len(self.user_names)
        num_instructions = len(self.instructions)

        for _ in range(self.num_processes):
            user_idx = self.rng.randint(0, num_users)
            instr_idx = self.rng.randint(0, num_instructions)

            user_name = self.user_names[user_idx]
            profile_key = list(self.profiles.keys())[user_idx]
            profile_text = json.dumps(self.profiles[profile_key], ensure_ascii=False)
            instruction = self.instructions[instr_idx]

            # Include concrete profile (tool-specific preferences) if available
            concrete_profile = self.concrete_profiles.get(user_name)

            assignments.append({
                "user_name": user_name,
                "user_idx": user_idx,
                "instr_idx": instr_idx,
                "query": instruction["query"],
                "timestamp": instruction.get("timestamp", "2024-09-06 07:00:00"),
                "profile_text": profile_text,
                "instruction_meta": instruction,
                "concrete_profile": concrete_profile,
            })
        return assignments


# ---------------------------------------------------------------------------
# Projection function
# ---------------------------------------------------------------------------

def etapp_projection(text_actions: List[str]) -> Tuple[List[str], List[bool]]:
    """Identity projection – actions are raw text from the model.

    Returns (actions, validity_flags).  All actions are considered valid
    because the environment handles parsing internally.
    """
    valids = [True] * len(text_actions)
    return text_actions, valids


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_etapp_envs(
    toolkit_dir: str,
    profiles_file: str,
    instruction_file: str,
    seed: int,
    env_num: int,
    group_n: int,
    max_observation_length: int = 2000,
    resources_per_worker: Dict = None,
    is_train: bool = True,
) -> EtappEnvs:
    if resources_per_worker is None:
        resources_per_worker = {"num_cpus": 0.1}
    return EtappEnvs(
        toolkit_dir=toolkit_dir,
        profiles_file=profiles_file,
        instruction_file=instruction_file,
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        max_observation_length=max_observation_length,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
    )
