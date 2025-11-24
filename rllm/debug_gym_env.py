"""Debug-Gym environment backend for RLLM.

This module provides an adapter layer between RLLM's BaseEnv interface and 
debug-gym's SWEBenchEnv, enabling RLLM to use debug-gym environments for 
reinforcement learning on software engineering tasks.

## Action Formats

The environment accepts actions in TWO formats:

1. **ToolCall objects** (PREFERRED - Native debug-gym function calling)
   - When using LLM function calling APIs (OpenAI, Anthropic, etc.)
   - More efficient, no parsing overhead
   - Example: ToolCall(id="1", name="rewrite", arguments={"path": "file.py", ...})

2. **XML strings** (BACKWARD COMPATIBILITY - Legacy RLLM format)
   - When using text-based prompts with XML formatting
   - Converted to ToolCall internally
   - Example: "<function=rewrite><parameter=path>file.py</parameter>...</function>"

The XMLActionConverter is provided for backward compatibility but should not be
the primary path when using debug-gym's native function calling capabilities.
"""
import json
import re
from typing import Any, Dict, Union, Optional, TYPE_CHECKING
import logging

import numpy as np
from datasets import Dataset, load_dataset

try:
    from debug_gym.gym.envs.swe_bench import SWEBenchEnv
    from debug_gym.gym.envs.swe_smith import SWESmithEnv
    from debug_gym.gym.envs.env import EnvInfo
    from debug_gym.gym.tools.tool import ToolCall
    from debug_gym.gym.terminals.kubernetes import KubernetesTerminal
    from debug_gym.gym.tools.toolbox import Toolbox
except ImportError:
    SWEBenchEnv = None
    SWESmithEnv = None
    EnvInfo = None
    ToolCall = None
    KubernetesTerminal = None
    Toolbox = None

if TYPE_CHECKING:
    from debug_gym.gym.envs.env import EnvInfo as DebugGymEnvInfo
    from debug_gym.gym.tools.tool import ToolCall as DebugGymToolCall
else:
    DebugGymEnvInfo = Any
    DebugGymToolCall = Any

from rllm.env import BaseEnv
logger = logging.getLogger(__name__)



class XMLActionConverter:
    """Converts between R2E-Gym XML action format and debug-gym ToolCall format."""
    
    @staticmethod
    def xml_to_tool_call(action_str: str):
        """Convert XML action string to ToolCall.
        
        Example XML format:
            <function=str_replace_editor>
            <parameter=command>view</parameter>
            <parameter=path>/testbed/setup.py</parameter>
            </function>
        
        Args:
            action_str: XML-formatted action string
            
        Returns:
            ToolCall dataclass instance
        """
        logger.warning(f"[DEBUG] xml_to_tool_call received action_str: {repr(action_str)[:200]}")
        
        if not action_str or not action_str.strip():
            logger.warning("[DEBUG] Empty or whitespace-only action_str, returning empty ToolCall")
            return ToolCall(id="0", name="", arguments={})
        
        # Extract function name
        function_match = re.search(r'<function=([^>]+)>', action_str)
        if not function_match:
            logger.warning(f"[DEBUG] No function match found in action_str: {repr(action_str)[:200]}")
            return ToolCall(id="0", name="", arguments={})
        
        function_name = function_match.group(1)
        logger.warning(f"[DEBUG] Extracted function_name: {function_name}")
        
        # Extract parameters
        arguments = {}
        param_pattern = r'<parameter=([^>]+)>([^<]*(?:<(?!parameter=)[^<]*)*)</parameter>'
        for match in re.finditer(param_pattern, action_str, re.DOTALL):
            param_name = match.group(1)
            param_value = match.group(2).strip()
            arguments[param_name] = param_value
        
        logger.warning(f"[DEBUG] Extracted arguments: {arguments}")
        
        return ToolCall(
            id="0",  # debug-gym doesn't require unique IDs
            name=function_name,
            arguments=arguments
        )
    
    @staticmethod
    def tool_call_to_xml(tool_call) -> str:
        """Convert ToolCall to XML action string.
        
        Args:
            tool_call: ToolCall dataclass instance
            
        Returns:
            XML-formatted action string
        """
        if not tool_call.name:
            return ""
        
        lines = [f"<function={tool_call.name}>"]
        for key, value in tool_call.arguments.items():
            lines.append(f"<parameter={key}>{value}</parameter>")
        lines.append("</function>")
        
        return "\n".join(lines)


class DebugGymSWEEnv(BaseEnv):
    """Debug-Gym Software Engineering Environment adapter for RLLM.
    
    This class wraps debug-gym's SWEBenchEnv to provide a compatible interface
    with RLLM's BaseEnv. It handles conversion between action formats and 
    observation structures.
    """
    
    def __init__(
        self,
        entry: Optional[dict] = None,
        dataset: Optional[Dataset] = None,
        idx: Optional[int] = None,
        step_timeout: int = 90,
        reward_timeout: int = 300,
        backend: str = "kubernetes",
        delete_image: bool = False,
        verbose: bool = False,
        dataset_id: str = "SWE-bench/SWE-bench_Verified",
        dataset_revision: str = "99450355ca8c611021187a57ffac304b66666738",
        split: str = "test",
        scaffold: str = "debug-gym",
    ):
        """Initialize the Debug-Gym environment.
        
        Args:
            entry: Dataset entry containing task information. If provided, 
                   dataset and idx are ignored.
            dataset: Dataset containing the tasks. If None, loads default dataset.
            idx: Index of the task to use. If None, selects a random task.
            step_timeout: Timeout for each step in seconds.
            reward_timeout: Timeout for reward computation in seconds.
            backend: Terminal backend ('kubernetes' or 'docker').
            delete_image: Whether to delete the Docker image after closing.
            verbose: Whether to enable verbose logging.
            dataset_id: HuggingFace dataset ID for SWE-bench.
            dataset_revision: Git revision of the dataset.
            split: Dataset split ('test', 'train', etc.).
            scaffold: Tool scaffold to use:
                     - 'debug-gym': Native debug-gym tools (rewrite, pdb, eval, bash, etc.)
                     - 'r2egym': R2E-Gym compatible tools (file_editor, search, execute_bash, finish)
                     - 'sweagent': SWE-agent compatible tools (str_replace_editor, execute_bash, submit)
        """
        if SWEBenchEnv is None:
            raise ImportError(
                "debug-gym is not installed. Please install it with: "
                "pip install debug-gym"
            )
        
        self.entry = entry
        self.dataset = dataset
        self.idx = idx
        self.step_timeout = step_timeout
        self.reward_timeout = reward_timeout
        self.backend = backend
        self.delete_image = delete_image
        self.verbose = verbose
        self.dataset_id = dataset_id
        self.dataset_revision = dataset_revision
        self.split = split
        self.scaffold = scaffold
        self.total_steps = 0
        self.env = None
        self.converter = XMLActionConverter()
        
        # Validate scaffold
        valid_scaffolds = ["debug-gym", "r2egym", "sweagent"]
        if scaffold not in valid_scaffolds:
            raise ValueError(
                f"Invalid scaffold: {scaffold}. Must be one of {valid_scaffolds}"
            )
        
        # Initialize dataset if not using a specific entry
        if entry is None:
            if dataset is None:
                # Don't auto-load the dataset here - let the environment do it
                # This avoids loading the dataset twice
                pass
            
            if idx is None:
                idx = np.random.randint(0, len(dataset)) if dataset is not None else 0
            
            if dataset is not None:
                assert 0 <= idx < len(dataset), "Selected index out of range"
                self.idx = idx
                self.entry = dataset[idx]
            else:
                # Will load from dataset_id during reset()
                self.idx = idx
                self.entry = entry if entry is not None else {}
    
    def reset(self) -> tuple[str, dict]:
        """Reset the environment to initial state.
        
        Returns:
            Tuple containing task instruction and additional info.
        """
        # Create debug-gym environment if not exists
        if self.env is None:
            terminal = None
            if self.backend == "kubernetes":
                terminal = KubernetesTerminal()
            
            # Determine which environment class to use
            # For d4_sep21, use SWESmithEnv which supports custom datasets
            env_class = SWESmithEnv
            
            self.env = env_class(
                dataset_id=self.dataset_id,
                dataset_revision=self.dataset_revision,
                split=self.split,
                terminal=terminal,
                verbose=self.verbose,
            )
            
            # Load the specific problem from the dataset
            instance_id = self.entry.get("instance_id")
            if instance_id:
                # Try to load this specific problem
                try:
                    dataset_dict = self.env.load_dataset(problems=[instance_id])
                    task_name = instance_id
                except Exception as e:
                    # If loading fails, try loading all and selecting
                    print(f"Failed to load {instance_id} directly: {e}")
                    print(f"Attempting to load full dataset...")
                    try:
                        dataset_dict = self.env.load_dataset()
                        
                        # Try to find a matching task or use first available
                        if instance_id in dataset_dict:
                            task_name = instance_id
                        else:
                            # Use the first available task as fallback
                            task_name = list(dataset_dict.keys())[0]
                            print(f"Warning: Task {instance_id} not found, using {task_name} instead")
                    except Exception as e2:
                        print(f"Failed to load dataset: {e2}")
                        # Environment setup failed, clean up
                        self.env.close()
                        self.env = None
                        raise RuntimeError(f"Failed to load dataset: {e2}") from e2
            else:
                # No instance_id provided, load all and use first
                try:
                    dataset_dict = self.env.load_dataset()
                    task_name = list(dataset_dict.keys())[0]
                except Exception as e:
                    print(f"Failed to load dataset: {e}")
                    self.env.close()
                    self.env = None
                    raise RuntimeError(f"Failed to load dataset: {e}") from e
        
            # Reset with task name
            try:
                env_info = self.env.reset(options={"task_name": task_name})
            except Exception as e:
                print(f"Failed to reset environment with task {task_name}: {e}")
                self.env.close()
                self.env = None
                raise RuntimeError(f"Failed to reset environment: {e}") from e
            
            # Add tools based on scaffold
            if self.scaffold == "debug-gym":
                # Use debug-gym's native toolbox
                try:
                    # Toolbox keeps a registry of tool names -> classes
                    tool_names = list(getattr(Toolbox, "_tool_registry", {}).keys())
                    for tool_name in tool_names:
                        tool = Toolbox.get_tool(tool_name)
                        self.env.add_tool(tool)
                except Exception as exc:
                    self.env.close()
                    self.env = None
                    raise RuntimeError(f"Failed to register toolbox tools: {exc}") from exc
            elif self.scaffold == "r2egym":
                # R2E-Gym tools are added by SWEBenchEnv via setup_terminal
                # We would need to add R2E-Gym style tools here
                # For now, this relies on the environment's default tools
                pass
            elif self.scaffold == "sweagent":
                # SWE-agent tools
                pass
        else:
            # Reset existing environment
            task_name = self.entry.get("instance_id")
            if task_name:
                env_info = self.env.reset(options={"task_name": task_name})
            else:
                env_info = self.env.reset()
        
        self.total_steps = 0
        
        # Convert EnvInfo to instruction string
        instruction = self._extract_instruction(env_info)
        
        return instruction, {}
    
    def _extract_instruction(self, env_info) -> str:
        """Extract instruction text from EnvInfo."""
        if hasattr(env_info, "instructions"):
            instructions = env_info.instructions
            if isinstance(instructions, str):
                return instructions
            if isinstance(instructions, dict):
                # For SWE-bench, instructions is the problem_statement
                return instructions.get("problem_statement", str(instructions))
            if instructions is not None:
                try:
                    return str(instructions)
                except TypeError:
                    return repr(instructions)
        
        # Fallback to step observation
        if hasattr(env_info, "step_observation"):
            return str(env_info.step_observation)
        
        return str(env_info)
    
    def step(self, action: Union[str, Any]) -> tuple[str, float, bool, bool, dict]:
        """Take a step in the environment.
        
        Args:
            action: Either:
                - ToolCall object (preferred, when using function calling)
                - XML string (backward compatibility with RLLM's XML format)
            
        Returns:
            Tuple of (observation, reward, done, truncated, info)
        """
        # Check if environment is initialized
        if self.env is None:
            raise RuntimeError(
                "Environment not initialized. Call reset() before step(). "
                "This usually means reset() failed - check logs for errors."
            )
        
        # DEBUG: Log the raw action
        logger.warning(f"[DEBUG] Received action type: {type(action)}")
        logger.warning(f"[DEBUG] Action repr: {repr(action)[:500]}")
        
        # Handle both ToolCall objects and XML strings
        if isinstance(action, str):
            # Legacy XML format - convert to ToolCall for debug-gym
            logger.warning(f"[DEBUG] Converting XML action to ToolCall: {action[:200]}")
            tool_call = self.converter.xml_to_tool_call(action)
            logger.warning(f"[DEBUG] Converted ToolCall - name: '{tool_call.name}', args: {tool_call.arguments}")
            action_content = action
        elif ToolCall is not None and isinstance(action, ToolCall):
            # Native function calling - use ToolCall directly!
            tool_call = action
            action_content = self.converter.tool_call_to_xml(action)
        else:
            # Assume it's a ToolCall-like object (duck typing)
            tool_call = action
            action_content = str(action)
        
        # Execute step in debug-gym (always uses ToolCall)
        env_info = self.env.step(
            action_tool_call=tool_call,
            action_content=action_content,
            action_reasoning=None
        )
        
        self.total_steps += 1
        
        # Convert EnvInfo to observation string
        observation = self._format_observation(env_info)
        
        # Extract reward and done flags
        reward = 0.0
        done = env_info.terminated if hasattr(env_info, "terminated") else False
        truncated = False
        
        # Build info dict
        info = {
            "score": env_info.score if hasattr(env_info, "score") else 0,
            "max_score": env_info.max_score if hasattr(env_info, "max_score") else 1,
            "resolved": env_info.resolved if hasattr(env_info, "resolved") else False,
            "truncated": truncated,
        }

        return observation, reward, done, info
    
    def _format_observation(self, env_info) -> str:
        """Format EnvInfo into observation string.
        
        Combines step observation, eval observation, and other relevant info.
        """
        def _safe_str(value: Any) -> str:
            if value is None:
                return ""
            try:
                text = str(value)
            except TypeError:
                # Observation.__str__ may return None if observation content missing
                text = repr(value)
            return text

        parts = []
        
        # Add step observation
        if hasattr(env_info, "step_observation") and env_info.step_observation:
            parts.append(_safe_str(env_info.step_observation))
        
        # Add eval observation if available
        if hasattr(env_info, "eval_observation") and env_info.eval_observation:
            parts.append(f"\n=== Evaluation Output ===\n{_safe_str(env_info.eval_observation)}")
        
        # Add directory tree if available
        if hasattr(env_info, "dir_tree") and env_info.dir_tree:
            parts.append(f"\n=== Directory Structure ===\n{env_info.dir_tree}")
        
        return "\n".join(parts) if parts else ""
    
    def compute_final_reward(self) -> float:
        """Compute final reward based on task resolution.
        
        Returns:
            Final reward score
        """
        if self.env is None:
            return 0.0
        
        # Run evaluation if not already done
        if hasattr(self.env, "last_eval") and self.env.last_eval is None:
            self.env.eval()
        
        # Get score from environment
        if hasattr(self.env, "score") and hasattr(self.env, "max_score"):
            if self.env.max_score > 0:
                return float(self.env.score) / float(self.env.max_score)
        
        return 0.0
    
    def close(self) -> None:
        """Close the environment and clean up resources."""
        if self.env is not None:
            self.env.close()
            self.env = None
    
    @staticmethod
    def from_dict(extra_info: Union[dict, str]) -> "DebugGymSWEEnv":
        """Create an environment instance from JSON configuration.
        
        Args:
            extra_info: Dictionary containing configuration parameters.
                       Should include task entry data and optionally env config
                       like dataset_id, backend, scaffold, etc.
            
        Returns:
            Initialized DebugGymSWEEnv instance
        """
        if isinstance(extra_info, str):
            extra_info = json.loads(extra_info)
        
        # Extract environment configuration
        # These might be passed via env.env_args in the training config
        dataset_id = extra_info.pop("dataset_id", "SWE-bench/SWE-bench_Verified")
        dataset_revision = extra_info.pop("dataset_revision", "99450355ca8c611021187a57ffac304b66666738")
        split = extra_info.pop("split", "test")
        backend = extra_info.pop("backend", "docker")
        scaffold = extra_info.pop("scaffold", "debug-gym")
        verbose = extra_info.pop("verbose", False)
        
        logger.debug(f"Creating DebugGymSWEEnv with dataset_id={dataset_id}, "
                     f"dataset_revision={dataset_revision}, split={split}, "
                     f"backend={backend}, scaffold={scaffold}, verbose={verbose}")

        # The remaining dict is the task entry
        return DebugGymSWEEnv(
            entry=extra_info,
            dataset_id=dataset_id,
            dataset_revision=dataset_revision,
            split=split,
            backend=backend,
            scaffold=scaffold,
            verbose=verbose,
        )
    
    @staticmethod
    def is_multithread_safe() -> bool:
        """Check if environment is safe for multithreaded access.
        
        Returns:
            True - each debug-gym environment instance manages its own isolated
            Docker/K8s container, making it safe for concurrent use across threads.
            Similar to SWEEnv which uses the same backend architecture.
        """
        return True
